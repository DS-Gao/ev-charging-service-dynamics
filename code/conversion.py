"""Public conversion hazard and Kaplan--Meier analysis (Figure 8).

The entry point rebuilds the conversion risk set from ``data/city_attributes.csv``
and uses only the public quarterly panel plus public centroids for checks and
neighbour counts.  It does not read saved coefficient tables as model inputs.
The default command fits discrete-time complementary-log-log hazards with
province-clustered covariance, writes aggregate formal outputs and draws
Figure 8.  ``--figures-only`` redraws from the saved aggregate figure data.

The KM panel uses facility-entry and first-activity dates. A
city whose first activity precedes its facility entry is excluded from the
conversion risk set.  Censoring is administrative at 2023-12-31.  No weekly
operator records are distributed or required by this entry point.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import linalg, stats

from common import render_tables

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None


HERE = Path(__file__).resolve()
REPOSITORY_ROOT = HERE.parents[1]
DATA = REPOSITORY_ROOT / "data"
OUTPUT = REPOSITORY_ROOT / "output" / "conversion"
FIGURE_DIR = DATA / "figures" / "fig08"
END = pd.Timestamp("2023-12-31")
CATEGORIES = ("k0", "k1", "k2", "k3", "k4_7", "k8plus")


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n", float_format="%.15g")


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _parse_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce")


def build_registry(
    attrs: pd.DataFrame,
    event_column: str = "conversion_date",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct the facilities registry and an event-specific risk set.

    The main event is the first recorded activity week. The alternative event
    is the first positive week in the earliest calendar
    quarter with at least four positive weeks.  Facility cities remain in the
    registry even when a pre-entry event removes them from the focal risk set,
    because they still define the neighbour pool.
    """

    required = [
        "city_key", "city", "province", "entry_date", "conversion_date", event_column,
        "has_facilities", "has_activity", "batch_entry", "north", "central", "nev_pilot",
        "population_2020", "gdp_pc_2019", "entry_facilities", "centroid_lon",
        "centroid_lat", "censor_date",
    ]
    missing = [column for column in required if column not in attrs.columns]
    if missing:
        raise KeyError(f"city_attributes.csv missing required fields: {missing}")
    registry = attrs.copy()
    for column in dict.fromkeys(("entry_date", "conversion_date", event_column, "censor_date")):
        registry[column] = _parse_date(registry[column])
    for column in (
        "has_facilities", "has_activity", "batch_entry", "north", "central", "nev_pilot",
        "entry_facilities", "population_2020", "gdp_pc_2019", "centroid_lon", "centroid_lat",
    ):
        registry[column] = _num(registry[column])
    registry = registry.loc[registry.has_facilities.eq(1) & registry.entry_date.notna()].copy()
    if registry.city_key.duplicated().any() or len(registry) != 293:
        raise ValueError("facility registry must contain 293 unique cities")

    registry["event_date"] = registry[event_column]
    registry["event_observed"] = registry.event_date.notna() & registry.event_date.le(END)
    registry["pre_entry_event"] = registry.event_observed & registry.event_date.lt(registry.entry_date)
    registry["ordinary"] = (1 - registry.batch_entry.fillna(0)).astype(int)
    registry["entry_year_cat"] = np.where(
        registry.entry_date.dt.year.le(2019),
        "le2019",
        registry.entry_date.dt.year.astype(str),
    )
    registry["follow_weeks"] = ((registry.censor_date - registry.entry_date).dt.days // 7 + 1).astype(int)
    registry["lag_weeks"] = np.where(
        registry.event_observed,
        ((registry.event_date - registry.entry_date).dt.days // 7).astype(float),
        np.nan,
    )
    registry["duration_weeks"] = np.where(
        registry.event_observed,
        registry.lag_weeks + 1,
        registry.follow_weeks,
    )
    registry["has_location"] = registry[["centroid_lon", "centroid_lat"]].notna().all(axis=1)
    registry["ln_pop"] = np.log(registry.population_2020.where(registry.population_2020.gt(0)))
    registry["ln_gdp_pc"] = np.log(registry.gdp_pc_2019.where(registry.gdp_pc_2019.gt(0)))
    registry["ln_entry_facilities"] = np.log(registry.entry_facilities.where(registry.entry_facilities.gt(0)))
    registry["has_core_covariates"] = registry.has_location & registry[["north", "central", "nev_pilot"]].notna().all(axis=1)
    registry["has_demographic_covariates"] = registry.has_core_covariates & registry[["ln_pop", "ln_gdp_pc"]].notna().all(axis=1)
    registry["has_entry_scale_covariates"] = registry.has_demographic_covariates & registry.ln_entry_facilities.notna()

    risk = registry.loc[~registry.pre_entry_event].copy()
    if len(risk) != 292 or risk.city_key.duplicated().any():
        raise ValueError("risk set must contain 292 cities after pre-entry exclusion")
    risk["event_observed"] = risk["event_observed"].astype(int)
    return (
        registry.sort_values("city_key", kind="stable").reset_index(drop=True),
        risk.sort_values("city_key", kind="stable").reset_index(drop=True),
    )


def _haversine(lon1: float, lat1: float, lon2: np.ndarray, lat2: np.ndarray) -> np.ndarray:
    radius = 6371.0088
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * radius * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def attach_neighbour_counts(
    risk: pd.DataFrame,
    registry: pd.DataFrame,
    first_activity_dates: pd.Series,
    radius_km: float = 200.0,
) -> pd.DataFrame:
    """Count first-activity neighbours at each 13-week interval cutoff.

    The neighbour covariate always uses first activity and all facility cities.
    It does not switch to the four-active-weeks event date in the sensitivity
    model.
    """

    located = registry.loc[registry.has_location].copy().reset_index(drop=True)
    coords = located[["centroid_lon", "centroid_lat"]].to_numpy(float)
    index_by_city = {str(row.city_key): i for i, row in located.iterrows()}
    neighbour_map: dict[str, list[str]] = {}
    for city_key, i in index_by_city.items():
        dist = _haversine(coords[i, 0], coords[i, 1], coords[:, 0], coords[:, 1])
        neighbour_map[city_key] = [
            str(located.iloc[j].city_key)
            for j in np.flatnonzero((dist <= radius_km) & (dist > 0))
        ]
    first_activity_dates = pd.to_datetime(first_activity_dates, errors="coerce")
    first_activity_dates.index = first_activity_dates.index.astype(str)
    rows: list[dict[str, object]] = []
    for i, row in risk.iterrows():
        duration = int(row.duration_weeks)
        for k in range((duration - 1) // 13 + 1):
            available_weeks = min(13, int(row.follow_weeks) - 13 * k)
            cutoff = row.entry_date + pd.Timedelta(weeks=13 * k - 1)
            neighbours = neighbour_map.get(str(row.city_key), [])
            count = np.nan
            if bool(row.has_location):
                count = float(
                    sum(
                        key in first_activity_dates.index
                        and pd.notna(first_activity_dates.loc[key])
                        and first_activity_dates.loc[key] <= cutoff
                        for key in neighbours
                    )
                )
            rows.append({
                "city_key": row.city_key,
                "city": row.city,
                "province": row.province,
                "k": k,
                "kc": f"k{k}" if k < 4 else ("k4_7" if k < 8 else "k8plus"),
                "event": int(bool(row.event_observed) and k == (duration - 1) // 13),
                "available_weeks": available_weeks,
                "offset": math.log(max(available_weeks, 1) / 13),
                "cutoff_date": cutoff.date().isoformat(),
                "start": 13 * k,
                "stop": min(13 * (k + 1), duration if bool(row.event_observed) else int(row.follow_weeks) - 1),
                "entry_date": row.entry_date.date().isoformat(),
                "event_date": row.event_date.date().isoformat() if pd.notna(row.event_date) else "",
                "batch_entry": int(row.batch_entry),
                "ordinary": int(row.ordinary),
                "entry_year_cat": row.entry_year_cat,
                "north": row.north,
                "central": row.central,
                "nev_pilot": row.nev_pilot,
                "ln_pop": row.ln_pop,
                "ln_gdp_pc": row.ln_gdp_pc,
                "ln_entry_facilities": row.ln_entry_facilities,
                "neighbour_converted": count,
                "entry_facilities": row.entry_facilities,
                "has_location": bool(row.has_location),
                "has_core_covariates": bool(row.has_core_covariates),
                "has_demographic_covariates": bool(row.has_demographic_covariates),
                "has_entry_scale_covariates": bool(row.has_entry_scale_covariates),
            })
    return pd.DataFrame(rows)


def km_curve(frame: pd.DataFrame, min_risk: int = 5) -> pd.DataFrame:
    """Kaplan--Meier share converted, stopped below the risk floor."""

    survival = 1.0
    out = [(0.0, 0.0)]
    for t in np.sort(frame.t.unique()):
        at_risk = int((frame.t >= t).sum())
        if at_risk < min_risk:
            break
        events = int(((frame.t == t) & frame.event.eq(1)).sum())
        if events:
            survival *= 1 - events / at_risk
        out.append((float(t), float(1 - survival)))
    return pd.DataFrame(out, columns=["t_weeks", "conv"]).drop_duplicates("t_weeks", keep="last")


def build_km_data(risk: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for panel, group, subset in (
        ("a", "Ordinary entry", risk.loc[risk.ordinary.eq(1)]),
        ("a", "Batch entry", risk.loc[risk.ordinary.eq(0)]),
        ("b", "South", risk.loc[(risk.ordinary.eq(1)) & risk.north.eq(0)]),
        ("b", "North", risk.loc[(risk.ordinary.eq(1)) & risk.north.eq(1)]),
    ):
        data = subset.copy()
        data["event"] = data.event_observed.astype(int)
        data["t"] = np.where(data.event.eq(1), data.lag_weeks, data.follow_weeks)
        curve = km_curve(data)
        curve["panel"] = panel
        curve["group"] = group
        curve["events"] = int(data.event_observed.sum())
        curve["cities"] = int(len(data))
        curve["years"] = curve.t_weeks / 52.18
        curve["conv_pct"] = curve.conv * 100
        rows.append(curve)
    return pd.concat(rows, ignore_index=True)[["panel", "group", "events", "cities", "t_weeks", "years", "conv_pct"]]


def _independent(x: np.ndarray, names: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    q, r, piv = linalg.qr(x, mode="economic", pivoting=True)
    diag = np.abs(np.diag(r)) if r.size else np.array([])
    tol = 1e-10 * max(x.shape) * (diag.max() if diag.size else 1.0)
    rank = int((diag > tol).sum())
    keep = sorted(int(i) for i in piv[:rank])
    return x[:, keep], [str(names[i]) for i in keep]


def _hazard_design(
    frame: pd.DataFrame,
    include_gdp: bool,
    include_batch: bool,
    include_entry_scale: bool = False,
) -> tuple[np.ndarray, list[str]]:
    blocks = [np.ones((len(frame), 1))]
    names = ["(Intercept)"]
    duration_levels = [x for x in CATEGORIES if x in set(frame.kc)]
    for level in duration_levels[1:]:
        blocks.append((frame.kc == level).to_numpy(float)[:, None])
        names.append(f"duration{level}")
    for level in ("2020", "2021", "2022", "2023"):
        blocks.append((frame.entry_year_cat == level).to_numpy(float)[:, None])
        names.append(f"entry_year_cat{level}")
    for col in ("north", "central", "nev_pilot"):
        blocks.append(_num(frame[col]).to_numpy(float)[:, None])
        names.append(col)
    if include_gdp:
        for col in ("ln_pop", "ln_gdp_pc"):
            blocks.append(_num(frame[col]).to_numpy(float)[:, None])
            names.append(col)
    blocks.append(_num(frame["neighbour_converted"]).to_numpy(float)[:, None])
    names.append("neighbour_converted")
    if include_batch:
        blocks.append(_num(frame["batch_entry"]).to_numpy(float)[:, None])
        names.append("batch_entry")
    if include_entry_scale:
        blocks.append(_num(frame["ln_entry_facilities"]).to_numpy(float)[:, None])
        names.append("ln_entry_facilities")
    return _independent(np.hstack(blocks), names)


def fit_cloglog(
    frame: pd.DataFrame,
    *,
    include_gdp: bool,
    include_batch: bool,
    include_entry_scale: bool = False,
) -> dict[str, object]:
    x, names = _hazard_design(frame, include_gdp, include_batch, include_entry_scale)
    y = frame.event.to_numpy(float)
    offset = frame.offset.to_numpy(float)
    beta = np.zeros(x.shape[1], dtype=float)
    converged = False

    def values(b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        eta = np.clip(offset + x @ b, -35, 5)
        rate = np.exp(eta)
        p = -np.expm1(-rate)
        p = np.clip(p, 1e-12, 1 - 1e-12)
        dp = np.exp(np.clip(eta - rate, -35, 10))
        return eta, p, dp

    def loglik(b: np.ndarray) -> float:
        eta, p, _ = values(b)
        return float(np.sum(y * np.log(p) + (1 - y) * np.log1p(-p)))

    for _ in range(300):
        eta, p, dp = values(beta)
        score_eta = (y - p) * dp / (p * (1 - p))
        weights = np.clip(dp * dp / (p * (1 - p)), 1e-10, 1e10)
        h = (x.T * weights) @ x
        step_rhs = x.T @ score_eta
        step = np.linalg.lstsq(h, step_rhs, rcond=1e-12)[0]
        old = loglik(beta)
        length = 1.0
        while length > 1e-8 and loglik(beta + length * step) < old - 1e-10:
            length *= 0.5
        beta = beta + length * step
        if np.max(np.abs(length * step)) < 1e-9:
            converged = True
            break
    eta, p, dp = values(beta)
    weights = np.clip(dp * dp / (p * (1 - p)), 1e-10, 1e10)
    bread = np.linalg.pinv((x.T * weights) @ x, rcond=1e-12)
    score_rows = x * (((y - p) * dp / (p * (1 - p)))[:, None])
    groups = frame.province.astype(str).to_numpy()
    meat = np.zeros((x.shape[1], x.shape[1]), dtype=float)
    for key in np.unique(groups):
        score = score_rows[groups == key].sum(axis=0)
        meat += np.outer(score, score)
    g = int(pd.Series(groups).nunique())
    correction = g / (g - 1) if g > 1 else 1.0
    covariance = bread @ meat @ bread * correction
    return {
        "status": "estimated" if converged else "not_converged",
        "reason": "" if converged else "IRLS did not converge",
        "beta": beta,
        "cov": covariance,
        "names": names,
        "rows": int(len(frame)),
        "cities": int(frame.city_key.nunique()),
        "events": int(frame.event.sum()),
        "clusters": g,
        "rank": int(x.shape[1]),
    }


def _hazard_rows(fit: Mapping[str, object], sample: str, version: str) -> pd.DataFrame:
    beta = np.asarray(fit["beta"])
    covariance = np.asarray(fit["cov"])
    names = list(fit["names"])
    rows = []
    for i, term in enumerate(names):
        se = float(np.sqrt(max(covariance[i, i], 0.0)))
        b = float(beta[i])
        lo, hi = b - 1.96 * se, b + 1.96 * se
        rows.append({"row_type": "coefficient", "sample": sample, "version": version, "term": term, "beta": b, "se": se, "ci_low": lo, "ci_high": hi, "exp_beta": math.exp(np.clip(b, -50, 50)), "exp_ci_low": math.exp(np.clip(lo, -50, 50)), "exp_ci_high": math.exp(np.clip(hi, -50, 50)), "p_value": 2 * stats.norm.sf(abs(b / se)) if se > 0 else np.nan, "rows": fit["rows"], "cities": fit["cities"], "events": fit["events"], "clusters": fit["clusters"], "status": fit["status"], "reason": fit["reason"]})
    return pd.DataFrame(rows)


def _fit_cloglog_version(
    risk: pd.DataFrame,
    person: pd.DataFrame,
    *,
    version: str,
    include_gdp: bool,
    include_entry_scale: bool = False,
) -> pd.DataFrame:
    """Fit one complementary-log-log version for full and ordinary entrants."""

    rows = []
    completeness = "has_demographic_covariates" if include_gdp else "has_core_covariates"
    for sample in ("full", "ordinary"):
        selector = risk[completeness].astype(bool)
        if include_entry_scale:
            selector &= risk.has_entry_scale_covariates.astype(bool)
        if sample == "ordinary":
            selector &= risk.ordinary.eq(1)
        keys = set(risk.loc[selector, "city_key"].astype(str))
        data = person.loc[
            person.city_key.astype(str).isin(keys) & person.neighbour_converted.notna()
        ].copy()
        if data.empty:
            raise ValueError(f"{version}/{sample} has no complete person-period rows")
        fit = fit_cloglog(
            data,
            include_gdp=include_gdp,
            include_batch=(sample == "full"),
            include_entry_scale=include_entry_scale,
        )
        rows.append(_hazard_rows(fit, sample, version))
    return pd.concat(rows, ignore_index=True)


def fit_hazard_models(
    main_risk: pd.DataFrame,
    main_person: pd.DataFrame,
    robust_risk: pd.DataFrame,
    robust_person: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    """Fit the primary and sensitivity complementary-log-log specifications."""

    estimates = {
        "main": _fit_cloglog_version(
            main_risk,
            main_person,
            version="main",
            include_gdp=True,
        ),
        "fallback": _fit_cloglog_version(
            main_risk,
            main_person,
            version="without_population_and_gdp",
            include_gdp=False,
        ),
        "four_active_weeks": _fit_cloglog_version(
            robust_risk,
            robust_person,
            version="four_active_weeks",
            include_gdp=True,
        ),
        "entry_scale": _fit_cloglog_version(
            main_risk,
            main_person,
            version="entry_facilities_added",
            include_gdp=True,
            include_entry_scale=True,
        ),
    }
    north = estimates["main"].loc[
        estimates["main"]["sample"].eq("full") & estimates["main"]["term"].eq("north")
    ].iloc[0]
    inclusion = pd.DataFrame([{
        "rule": "full_main_north_CI_excludes_zero",
        "beta": north.beta,
        "ci_low": north.ci_low,
        "ci_high": north.ci_high,
        "passes": bool(north.ci_low > 0 or north.ci_high < 0),
        "status": north.status,
    }])
    ledger = main_risk.copy()
    ledger["event_definition"] = "first_recorded_activity"
    return estimates, ledger, inclusion


def build_figure_hr(estimates: pd.DataFrame) -> pd.DataFrame:
    terms = [("batch_entry", "Batch entry"), ("entry_year_cat2020", "Entry 2020"), ("entry_year_cat2021", "Entry 2021"), ("entry_year_cat2022", "Entry 2022"), ("entry_year_cat2023", "Entry 2023"), ("north", "North"), ("central", "Central city"), ("ln_pop", "ln population"), ("ln_gdp_pc", "ln GDP per capita"), ("nev_pilot", "NEV pilot city"), ("neighbour_converted", "Converted neighbours")]
    rows = estimates.loc[estimates.version.eq("main") & estimates.term.isin([x[0] for x in terms]), ["sample", "term", "exp_beta", "exp_ci_low", "exp_ci_high", "cities", "events"]].copy()
    labels = dict(terms)
    orders = {term: i for i, (term, _) in enumerate(terms)}
    rows["label"] = rows.term.map(labels)
    rows["order"] = rows.term.map(orders)
    return rows.sort_values(["order", "sample"], kind="stable").reset_index(drop=True)


COX_R_SOURCE = r"""
suppressPackageStartupMessages(library(survival))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) stop("Expected input, estimates and PH output paths.", call. = FALSE)
input_path <- args[1L]
estimate_path <- args[2L]
ph_path <- args[3L]
dat <- utils::read.csv(input_path, check.names = FALSE, stringsAsFactors = FALSE, na.strings = c("", "NA", "NaN"))
dat$entry_year_cat <- factor(as.character(dat$entry_year_cat), levels = c("le2019", "2020", "2021", "2022", "2023"))
as_binary <- function(x) as.integer(tolower(trimws(as.character(x))) %in% c("1", "true", "t", "yes", "y"))
dat$has_demographic_covariates <- as_binary(dat$has_demographic_covariates)
dat$ordinary <- as_binary(dat$ordinary)
dat$batch_entry <- as_binary(dat$batch_entry)
dat$event <- as_binary(dat$event)

fit_one <- function(sample) {
  d <- dat[dat$has_demographic_covariates == 1L & !is.na(dat$neighbour_converted) & dat$stop > dat$start, , drop = FALSE]
  if (identical(sample, "ordinary")) d <- d[d$ordinary == 1L, , drop = FALSE]
  include_batch <- identical(sample, "full")
  vars <- c("start", "stop", "event", "north", "central", "ln_pop", "ln_gdp_pc",
    "nev_pilot", "entry_year_cat", "neighbour_converted", "province",
    if (include_batch) "batch_entry")
  d <- d[stats::complete.cases(d[, vars, drop = FALSE]), , drop = FALSE]
  formula_text <- paste0(
    "Surv(start, stop, event) ~ north + central + ln_pop + ln_gdp_pc + nev_pilot + ",
    "entry_year_cat + neighbour_converted",
    if (include_batch) " + batch_entry" else "",
    " + cluster(province)"
  )
  base <- data.frame(
    sample = sample, model = "Cox_Efron_counting_process", formula = formula_text,
    ties = "efron", time_scale = "weeks", rows = nrow(d),
    cities = length(unique(d$city_key)), events = sum(d$event),
    clusters = length(unique(d$province)), stringsAsFactors = FALSE
  )
  if (!nrow(d)) {
    est <- cbind(base, data.frame(term = NA_character_, beta = NA_real_, exp_beta = NA_real_,
      se = NA_real_, ci_low = NA_real_, ci_high = NA_real_, exp_ci_low = NA_real_,
      exp_ci_high = NA_real_, p_value = NA_real_, status = "not_estimable",
      reason = "no complete Cox rows", stringsAsFactors = FALSE))
    ph <- cbind(base, data.frame(test = NA_character_, chisq = NA_real_, df = NA_real_,
      p_value = NA_real_, status = "not_estimable", reason = "no complete Cox rows",
      stringsAsFactors = FALSE))
    return(list(est = est, ph = ph))
  }
  fit <- tryCatch(
    survival::coxph(
      stats::as.formula(formula_text, env = asNamespace("survival")),
      data = d, ties = "efron", robust = TRUE, x = TRUE, y = TRUE, model = TRUE,
      singular.ok = TRUE
    ),
    error = function(e) e
  )
  if (inherits(fit, "error")) {
    reason <- paste0("coxph error: ", conditionMessage(fit))
    est <- cbind(base, data.frame(term = NA_character_, beta = NA_real_, exp_beta = NA_real_,
      se = NA_real_, ci_low = NA_real_, ci_high = NA_real_, exp_ci_low = NA_real_,
      exp_ci_high = NA_real_, p_value = NA_real_, status = "error", reason = reason,
      stringsAsFactors = FALSE))
    ph <- cbind(base, data.frame(test = NA_character_, chisq = NA_real_, df = NA_real_,
      p_value = NA_real_, status = "error", reason = reason, stringsAsFactors = FALSE))
    return(list(est = est, ph = ph))
  }
  coefficient <- stats::coef(fit)
  robust_se <- sqrt(pmax(0, diag(fit$var)))
  low <- coefficient - stats::qnorm(0.975) * robust_se
  high <- coefficient + stats::qnorm(0.975) * robust_se
  est <- data.frame(
    term = names(coefficient), beta = as.numeric(coefficient),
    exp_beta = exp(as.numeric(coefficient)), se = as.numeric(robust_se),
    ci_low = as.numeric(low), ci_high = as.numeric(high),
    exp_ci_low = exp(as.numeric(low)), exp_ci_high = exp(as.numeric(high)),
    p_value = 2 * stats::pnorm(-abs(as.numeric(coefficient / robust_se))),
    status = if (isFALSE(fit$converged)) "not_converged" else "estimated",
    reason = if (isFALSE(fit$converged)) "coxph returned converged=FALSE" else "",
    stringsAsFactors = FALSE
  )
  est <- cbind(base[rep(1L, nrow(est)), , drop = FALSE], est)
  ph_fit <- tryCatch(survival::cox.zph(fit, transform = "km", terms = FALSE, global = TRUE), error = function(e) e)
  if (inherits(ph_fit, "error")) {
    ph <- cbind(base, data.frame(test = NA_character_, chisq = NA_real_, df = NA_real_,
      p_value = NA_real_, status = "error",
      reason = paste0("cox.zph error: ", conditionMessage(ph_fit)), stringsAsFactors = FALSE))
  } else {
    table <- as.data.frame(ph_fit$table, stringsAsFactors = FALSE)
    table$test <- rownames(table)
    rownames(table) <- NULL
    ph <- data.frame(test = table$test, chisq = as.numeric(table$chisq),
      df = as.numeric(table$df), p_value = as.numeric(table$p),
      status = "estimated", reason = "", stringsAsFactors = FALSE)
    ph <- cbind(base[rep(1L, nrow(ph)), , drop = FALSE], ph)
  }
  list(est = est, ph = ph)
}
fits <- lapply(c("full", "ordinary"), fit_one)
utils::write.csv(do.call(rbind, lapply(fits, function(x) x$est)), estimate_path, row.names = FALSE, na = "")
utils::write.csv(do.call(rbind, lapply(fits, function(x) x$ph)), ph_path, row.names = FALSE, na = "")
"""


def fit_cox_efron(person: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit the weekly Cox comparison through R survival on PATH."""

    rscript = shutil.which("Rscript")
    if rscript is None:
        raise RuntimeError("Cox estimation requires Rscript on PATH and the survival package.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    intervals = person.loc[
        person.stop.gt(person.start),
        [
            "city_key", "province", "start", "stop", "event", "north", "central",
            "ln_pop", "ln_gdp_pc", "nev_pilot", "entry_year_cat", "batch_entry",
            "ordinary", "has_demographic_covariates", "neighbour_converted",
        ],
    ].copy()
    if (person.stop.le(person.start) & person.event.eq(1)).any():
        raise ValueError("Cox intervals cannot contain zero-length event rows")
    interval_path = OUTPUT / "conversion_cox_intervals.csv"
    estimate_path = OUTPUT / "conversion_cox_estimates.csv"
    ph_path = OUTPUT / "conversion_cox_ph_tests.csv"
    write_csv(intervals, interval_path)
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".R", prefix="conversion_cox_", dir=OUTPUT, encoding="utf-8", delete=False
    ) as handle:
        handle.write(COX_R_SOURCE)
        script_path = Path(handle.name)
    try:
        run = subprocess.run(
            [rscript, "--vanilla", str(script_path), str(interval_path), str(estimate_path), str(ph_path)],
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if run.returncode:
            detail = "\n".join(part for part in (run.stdout.strip(), run.stderr.strip()) if part)
            raise RuntimeError(f"Cox Efron estimation failed with exit {run.returncode}: {detail}")
    finally:
        script_path.unlink(missing_ok=True)
    return read_csv(estimate_path), read_csv(ph_path)


def render_figure(km: pd.DataFrame, hr: pd.DataFrame) -> Path:
    if plt is None:
        raise RuntimeError("matplotlib is required to render Figure 8")
    fig = plt.figure(figsize=(7.2, 3.1))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.3], wspace=0.6)
    colors = {"Ordinary entry": "#2a78d6", "Batch entry": "#eb6834", "South": "#2a78d6", "North": "#1baf7a"}
    offsets = {"South": -6, "North": 0, "Ordinary entry": 0, "Batch entry": 0}
    for k, (panel, title, subtitle) in enumerate((("a", "Entry type", "292 cities"), ("b", "Region, ordinary entrants", "150 cities"))):
        ax = fig.add_subplot(gs[k])
        for group, curve in km.loc[km.panel.eq(panel)].groupby("group", sort=False):
            ax.step(curve.years, curve.conv_pct, where="post", color=colors[group], lw=1.4)
            last = curve.iloc[-1]
            ax.text(last.years + 0.1, last.conv_pct + offsets[group], f"{group}\n{int(last.events)} of {int(last.cities)}", color=colors[group], va="center", fontsize=8)
        ax.set_xlim(0, 6)
        ax.set_ylim(0, 100)
        ax.set_xticks(range(0, 7, 2))
        ax.set_xlabel("Years since facility entry")
        ax.set_title(f"{panel}  {title}\n{subtitle}", loc="left", fontsize=9)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        if k == 0:
            ax.set_ylabel("Cities with recorded activity (%)")
        else:
            ax.set_yticklabels([])
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax = fig.add_subplot(gs[2])
    order = hr.drop_duplicates("term").sort_values("order")
    for i, (_, term) in enumerate(order.iterrows()):
        for sample, color, off in (("full", "#333333", -0.17), ("ordinary", "#2a78d6", 0.17)):
            row = hr.loc[(hr["sample"] == sample) & hr.term.eq(term.term)]
            if row.empty:
                continue
            row = row.iloc[0]
            ax.plot([row.exp_ci_low, row.exp_ci_high], [-i + off] * 2, color=color, lw=1.0)
            ax.plot(row.exp_beta, -i + off, "o", color=color, ms=3.4)
    ax.set_xscale("log")
    ax.set_xticks([0.05, 0.1, 0.25, 0.5, 1, 2, 4])
    ax.set_xticklabels(["0.05", "0.1", "0.25", "0.5", "1", "2", "4"])
    ax.axvline(1, color="#9a9a9a", lw=0.8, ls="--")
    ax.set_yticks([-i for i in range(len(order))])
    ax.set_yticklabels(order.label)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-len(order) + 0.4, 1.9)
    ax.set_xlim(0.02, 6)
    ax.set_xlabel("Hazard ratio of first activity (95% CI)")
    ax.set_title("c  Hazard ratios\nDiscrete-time model", loc="left", fontsize=9)
    ax.spines["left"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    path = OUTPUT.parent / "fig08.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def render_html(title: str, image_name: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "<!doctype html><html lang='en'><meta charset='utf-8'>"
        f"<title>{title}</title><h1>{title}</h1>"
        f"<p><img src='{image_name}' alt='{title}'></p>"
        "<p>Aggregate KM data: <a href='../data/figures/fig08/km.csv'>km.csv</a>. "
        "Aggregate hazard ratios: <a href='../data/figures/fig08/hr.csv'>hr.csv</a>.</p>"
        "</html>",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="redraw Figure 8 and render S24-S26 from public aggregate data",
    )
    args = parser.parse_args(argv)
    if args.figures_only:
        km = read_csv(FIGURE_DIR / "km.csv")
        hr = read_csv(FIGURE_DIR / "hr.csv")
        path = render_figure(km, hr)
        render_html("Figure 8 — Facility entry to recorded activity", "fig08.png", OUTPUT.parent / "fig08.html")
        render_tables("tableS24", "tableS25", "tableS26")
        print(json.dumps({"mode": "figures-only", "figure": str(path.relative_to(REPOSITORY_ROOT))}, ensure_ascii=False))
        return

    attrs_path = DATA / "city_attributes.csv"
    if not attrs_path.is_file():
        raise FileNotFoundError("data/city_attributes.csv is a required public input")
    attrs = read_csv(attrs_path)
    registry, risk = build_registry(attrs, "conversion_date")
    robust_registry, robust_risk = build_registry(attrs, "four_active_weeks_date")
    first_activity_dates = registry.set_index("city_key")["event_date"]
    person = attach_neighbour_counts(risk, registry, first_activity_dates)
    robust_person = attach_neighbour_counts(robust_risk, registry, first_activity_dates)
    estimates, ledger, inclusion = fit_hazard_models(risk, person, robust_risk, robust_person)
    km = build_km_data(risk)
    hr = build_figure_hr(estimates["main"])
    cox_estimates, cox_ph = fit_cox_efron(person)
    write_csv(estimates["main"], OUTPUT / "conversion_cloglog_estimates.csv")
    write_csv(estimates["fallback"], OUTPUT / "conversion_without_demographics.csv")
    write_csv(estimates["four_active_weeks"], OUTPUT / "conversion_four_active_weeks.csv")
    write_csv(estimates["entry_scale"], OUTPUT / "conversion_entry_facilities.csv")
    write_csv(cox_estimates, OUTPUT / "conversion_cox_estimates.csv")
    write_csv(cox_ph, OUTPUT / "conversion_cox_ph_tests.csv")
    write_csv(inclusion, OUTPUT / "conversion_inclusion_rules.csv")
    write_csv(ledger.drop(columns=["event_date", "pre_entry_event"], errors="ignore"), OUTPUT / "conversion_sample_ledger.csv")
    write_csv(person, OUTPUT / "conversion_person_period.csv")
    write_csv(robust_person, OUTPUT / "conversion_four_active_weeks_person_period.csv")
    write_csv(km, OUTPUT / "conversion_km_data.csv")
    write_csv(hr, OUTPUT / "conversion_figure_hr_data.csv")
    grouped = []
    for axis, col, levels in (("entry_type", "ordinary", [(0, "batch_entry"), (1, "ordinary_entry")]), ("region", "north", [(0, "south"), (1, "north")])):
        for value, label in levels:
            sub = risk.loc[risk[col].eq(value)]
            grouped.append({"group_axis": axis, "group": label, "n_cities": len(sub), "n_converted": int(sub.event_observed.sum()), "conversion_rate": float(sub.event_observed.mean()), "n_post_entry_events": int(sub.event_observed.sum())})
    write_csv(pd.DataFrame(grouped), OUTPUT / "conversion_counts.csv")
    path = render_figure(km, hr)
    render_html("Figure 8 — Facility entry to recorded activity", "fig08.png", OUTPUT.parent / "fig08.html")
    render_tables("tableS24", "tableS25", "tableS26")
    print(json.dumps({"status": "complete", "risk_cities": len(risk), "person_period_rows": len(person), "main_estimate_rows": len(estimates["main"]), "cox_estimate_rows": len(cox_estimates), "figure": str(path.relative_to(REPOSITORY_ROOT))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
