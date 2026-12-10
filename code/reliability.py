"""Estimate city-level charging elasticities and reliability from supplied data.

Quarterly fixed effects enter each city's PPML. Fay–Herriot shrinkage uses
HC1 sampling variances, with a calendar-year block bootstrap for sensitivity.
The rolling analysis uses 8-, 12- and 16-quarter windows. A post hoc
sensitivity, specified after the full-period bootstrap results, multiplies HC1
variances by 3.268 squared.
Use --figures-only to draw Figure 10 from the supplied numerical tables.
"""
from __future__ import annotations

import argparse
import math
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq, minimize_scalar
from scipy.special import logsumexp

from common import DATA, OUTPUT, finish_figure, render_tables
from _models import fe_design, fit_ppml, read_csv


PANEL = DATA / "quarterly_panel.csv"
FIG_DATA = DATA / "figures" / "fig10"
TABLE = DATA / "tables" / "tableS27.csv"
LENGTHS = (8, 12, 16)
HALVES = (
    ("first", "2019Q1", "2021Q2"),
    ("second", "2021Q3", "2023Q4"),
)
BOOTSTRAP_ATTEMPTS = 999
BOOTSTRAP_SEED = 20261203
POST_HOC_BOOTSTRAP_SE_MULTIPLIER = 3.268

def _attach_regions(frame: pd.DataFrame) -> pd.DataFrame:
    """Join the city classifications used in the shrinkage model."""
    regions = read_csv(DATA / "city_attributes.csv")[["city_key", "north", "central"]]
    return frame.merge(regions, on="city_key", how="left", validate="many_to_one")


def load_panel() -> pd.DataFrame:
    """Read only the published fields needed by the reliability analysis."""

    if not PANEL.is_file():
        raise FileNotFoundError(PANEL)
    frame = read_csv(PANEL)
    required = [
        "city_key", "city", "province", "admin_code", "quarter", "quarter_period_ordinal",
        "year", "quarter_num", "Q", "E", "W", "N",
    ]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise KeyError(f"quarterly_panel.csv missing required published fields: {missing}")
    frame = frame[required].copy()
    frame.insert(0, "_panel_row", np.arange(len(frame), dtype=int))
    frame["city_key"] = frame["city_key"].astype(str)
    frame["city"] = frame["city"].astype(str)
    frame["province"] = frame["province"].astype(str)
    for col in ["quarter_period_ordinal", "year", "quarter_num", "Q", "E", "W", "N", "admin_code"]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if frame.duplicated(["city_key", "quarter"]).any():
        raise ValueError("quarterly_panel.csv contains duplicate city-quarter keys")
    frame = frame.sort_values(["city_key", "quarter_period_ordinal", "_panel_row"], kind="stable").reset_index(drop=True)
    if frame["city_key"].nunique() != 334 or frame["quarter"].nunique() != 32:
        raise ValueError("reliability analysis expects the 334-city by 32-quarter published skeleton")
    return _attach_regions(frame)


def _candidate_support(panel: pd.DataFrame) -> pd.DataFrame:
    """Build the static quarterly PPML support and remove degenerate FE groups."""

    frame = panel.copy()
    for lag in (1, 2, 3):
        lag_frame = frame[["city_key", "quarter_period_ordinal", "N"]].copy()
        lag_frame["quarter_period_ordinal"] = lag_frame["quarter_period_ordinal"] + lag
        lag_frame = lag_frame.rename(columns={"N": f"N_lag{lag}"})
        frame = frame.merge(
            lag_frame,
            on=["city_key", "quarter_period_ordinal"],
            how="left",
            validate="one_to_one",
        )
    numeric = ["Q", "E", "W", "N", "N_lag1", "N_lag2", "N_lag3"]
    ok = np.ones(len(frame), dtype=bool)
    ok &= np.isfinite(frame["Q"].to_numpy(float)) & (frame["Q"].to_numpy(float) >= 0)
    ok &= np.isfinite(frame["E"].to_numpy(float)) & (frame["E"].to_numpy(float) > 0)
    ok &= np.isfinite(frame["W"].to_numpy(float)) & (frame["W"].to_numpy(float) > 0)
    for col in numeric[3:]:
        values = frame[col].to_numpy(float)
        ok &= np.isfinite(values) & (values > 0)
    cand = frame.loc[ok].copy()
    if cand.empty:
        raise ValueError("No quarterly PPML candidate rows")
    q_sum = cand.groupby("city_key")["Q"].transform("sum")
    q_n = cand.groupby("city_key")["Q"].transform("size")
    work = cand.loc[(q_sum > 0) & (q_n > 1)].copy()

    # This pre-specified support rule removes all-zero or singleton
    # city/quarter FE groups until stable.
    while True:
        city = work.groupby("city_key")["Q"].agg(["size", "sum"])
        quarter = work.groupby("quarter_period_ordinal")["Q"].agg(["size", "sum"])
        bad_city = set(city.index[(city["sum"] == 0) | (city["size"] == 1)])
        bad_quarter = set(quarter.index[(quarter["sum"] == 0) | (quarter["size"] == 1)])
        if not bad_city and not bad_quarter:
            break
        keep = ~work["city_key"].isin(bad_city) & ~work["quarter_period_ordinal"].isin(bad_quarter)
        if bool(keep.all()):
            break
        work = work.loc[keep].copy()
    work["x0"] = np.log(work["N"].to_numpy(float))
    return work.sort_values(["city_key", "quarter_period_ordinal", "_panel_row"], kind="stable").reset_index(drop=True)


def estimate_quarter_effects(panel: pd.DataFrame) -> dict[int, float]:
    """Fit the static city and calendar-quarter PPML and return tau-hat."""

    support = _candidate_support(panel)
    X, names, _ = fe_design(support, ["x0"], ["city_key", "quarter_period_ordinal"])
    fit = fit_ppml(
        support["Q"].to_numpy(float),
        X,
        names,
        np.log(support["W"].to_numpy(float)),
        support["city_key"],
        model_id="reliability_static_quarterly_PPML",
    )
    if fit.get("status") != "estimated" or not fit.get("converged", False):
        raise RuntimeError("Quarterly static PPML did not converge")
    levels = sorted(support["quarter_period_ordinal"].astype(int).unique())
    if len(levels) != 28:
        raise ValueError(f"reliability static fit expected 28 quarter effects, found {len(levels)}")
    first = levels[0]
    tau: dict[int, float] = {first: 0.0}
    beta = dict(zip(fit["names"], np.asarray(fit["beta"], dtype=float)))
    for level in levels[1:]:
        name = f"quarter_period_ordinal_FE_{level}"
        if name not in beta:
            raise KeyError(f"Missing fitted quarter effect {name}")
        tau[level] = float(beta[name])
    return tau


def prepare_reliability_panel(panel: pd.DataFrame, tau: Mapping[int, float]) -> pd.DataFrame:
    """Apply the reliability analysis observation and activity rules for 2017Q1--2023Q4."""

    q = panel.loc[panel["year"].between(2017, 2023)].copy()
    q["obs"] = (q["E"] > 0) & (q["W"] > 0)
    obs_n = q.loc[q["obs"], "N"].to_numpy(float)
    if not (np.isfinite(obs_n).all() and (obs_n > 0).all()):
        raise ValueError("Observable reliability-analysis rows contain non-positive or missing N")
    q["pos"] = q["obs"] & (q["Q"] > 0)
    q["lnN"] = np.log(q["N"].where(q["obs"]))
    q["tau_hat"] = q["quarter_period_ordinal"].map(tau)
    if q["tau_hat"].isna().any():
        raise ValueError("reliability panel has a quarter without a fitted tau-hat")
    q["offset"] = np.log(q["W"].where(q["obs"])) + q["tau_hat"]
    return q.sort_values(["city_key", "quarter_period_ordinal", "_panel_row"], kind="stable").reset_index(drop=True)


def _city_failure(reason: str, n: int = 0) -> dict[str, Any]:
    return {"status": "failed", "converged": False, "reason": reason, "n": int(n), "beta": np.nan, "variance": np.nan, "se_hc1": np.nan}


def fit_city(q: Iterable[float], x: Iterable[float], offset: Iterable[float]) -> dict[str, Any]:
    """Profile the intercept and estimate one city slope with HC1 variance."""

    try:
        q_arr = np.asarray(q, dtype=float).reshape(-1)
        x_arr = np.asarray(x, dtype=float).reshape(-1)
        off_arr = np.asarray(offset, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return _city_failure("invalid_input")
    n = int(q_arr.size)
    if x_arr.size != n or off_arr.size != n:
        return _city_failure("invalid_input", n)
    if n <= 2 or not np.isfinite(q_arr).all() or not np.isfinite(x_arr).all() or not np.isfinite(off_arr).all():
        return _city_failure("nonfinite_input" if n > 2 else "n_too_small", n)
    if (q_arr < 0).any() or not (q_arr > 0).any():
        return _city_failure("negative_or_all_zero_response", n)
    x_loc = float(np.median(x_arr))
    x_scale = float(max(np.max(np.abs(x_arr - x_loc)), np.finfo(float).eps))
    x_scaled = (x_arr - x_loc) / x_scale
    x_min, x_max = float(x_scaled.min()), float(x_scaled.max())
    if not np.isfinite(x_max - x_min) or x_max <= x_min:
        return _city_failure("rankfailure_x_no_variation", n)
    q_scale = float(np.max(q_arr[q_arr > 0]))
    q_work = q_arr / q_scale
    q_total = float(q_work.sum())
    target = float(np.dot(q_work, x_scaled) / q_total)
    tol = 1e-12 * max(1.0, x_max - x_min)
    positive_x = x_scaled[q_arr > 0]
    if np.all(positive_x >= x_max - tol) or target >= x_max - tol:
        return _city_failure("separation_high", n)
    if np.all(positive_x <= x_min + tol) or target <= x_min + tol:
        return _city_failure("separation_low", n)

    def score(beta_scaled: float) -> float:
        z = off_arr + beta_scaled * x_scaled
        return float(np.dot(np.exp(z - logsumexp(z)), x_scaled) - target)

    f0 = score(0.0)
    if abs(f0) <= 1e-14 * max(1.0, x_max - x_min):
        root = 0.0
    else:
        lo = hi = 0.0
        flo = fhi = f0
        step = 1.0
        bracketed = False
        for _ in range(120):
            if flo <= 0.0 <= fhi:
                bracketed = True
                break
            if flo > 0.0:
                lo = -step
                flo = score(lo)
            if fhi < 0.0:
                hi = step
                fhi = score(hi)
            if not np.isfinite(flo) or not np.isfinite(fhi):
                break
            step *= 2.0
        if not bracketed and flo <= 0.0 <= fhi:
            bracketed = True
        if not bracketed:
            return _city_failure("root_not_bracketed", n)
        try:
            root = float(brentq(score, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=250))
        except (ValueError, RuntimeError, FloatingPointError):
            return _city_failure("nonconverged_root", n)

    eta = off_arr + root * x_scaled
    mu = np.exp(np.log(q_total) + eta - logsumexp(eta))
    design = np.column_stack((np.ones(n), x_scaled))
    residual = q_work - mu
    bread = design.T @ (mu[:, None] * design)
    meat = design.T @ ((residual * residual)[:, None] * design)
    try:
        bread_inv = np.linalg.inv(bread)
    except np.linalg.LinAlgError:
        return _city_failure("rankfailure_bread", n)
    cov_work = (n / (n - 2.0)) * (bread_inv @ meat @ bread_inv)
    transform = np.array([[1.0, -x_loc / x_scale], [0.0, 1.0 / x_scale]], dtype=float)
    cov = transform @ cov_work @ transform.T
    beta = float(root / x_scale)
    variance = float(max(0.0, cov[1, 1]))
    return {
        "status": "ok",
        "converged": True,
        "reason": "",
        "n": n,
        "beta": beta,
        "variance": variance,
        "se_hc1": float(np.sqrt(variance)),
    }


def _fh_components(A: float, y: np.ndarray, d: np.ndarray, X: np.ndarray) -> dict[str, Any]:
    v = A + d
    wi = 1.0 / v
    xtwx = (X.T * wi) @ X
    sign, logdet = np.linalg.slogdet(xtwx)
    if sign <= 0 or not np.isfinite(logdet):
        raise np.linalg.LinAlgError("X'V^-1X is not positive definite")
    Q = np.linalg.solve(xtwx, np.eye(X.shape[1]))
    Q = 0.5 * (Q + Q.T)
    beta = np.linalg.solve(xtwx, (X.T * wi) @ y)
    fitted = X @ beta
    resid = y - fitted
    quad = float(np.dot(wi * resid, resid))
    objective = 0.5 * (float(np.sum(np.log(v))) + float(logdet) + quad + (len(y) - X.shape[1]) * np.log(2.0 * np.pi))
    return {"v": v, "wi": wi, "Q": Q, "beta": beta, "fitted": fitted, "resid": resid, "objective": objective}


def fit_fh(y: Iterable[float], d: Iterable[float], X: np.ndarray) -> dict[str, Any]:
    """Constrained REML Fay--Herriot fit with Prasad--Rao MSE."""

    y = np.asarray(y, dtype=float)
    d = np.asarray(d, dtype=float)
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    if n <= p or d.shape != (n,) or not np.isfinite(y).all() or not np.isfinite(d).all() or not np.isfinite(X).all() or (d <= 0).any():
        raise ValueError("invalid Fay--Herriot inputs")
    if np.linalg.matrix_rank(X) < p:
        raise ValueError("rank-deficient Fay--Herriot design")
    scale = max(float(np.var(y, ddof=1)), float(np.median(d)), float(np.max(d)), np.finfo(float).tiny)
    upper = max(100.0 * scale, 1.0)

    def objective(a: float) -> float:
        try:
            value = float(_fh_components(float(a), y, d, X)["objective"])
            return value if np.isfinite(value) else np.inf
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            return np.inf

    best = None
    for _ in range(9):
        f0, fu = objective(0.0), objective(upper)
        opt = minimize_scalar(objective, bounds=(0.0, upper), method="bounded", options={"xatol": max(1e-12 * upper, 1e-14), "maxiter": 1000})
        grid = np.r_[0.0, np.geomspace(max(scale * 1e-10, np.finfo(float).tiny), upper, 96)]
        vals = np.asarray([objective(float(a)) for a in grid])
        candidates = [(0.0, f0), (float(opt.x), float(opt.fun))]
        j = int(np.nanargmin(vals))
        if 0 < j < len(grid) - 1 and np.isfinite(vals[j]):
            local = minimize_scalar(objective, bounds=(float(grid[j - 1]), float(grid[j + 1])), method="bounded", options={"xatol": max(1e-12 * max(float(grid[j + 1]), 1.0), 1e-14), "maxiter": 1000})
            candidates.append((float(local.x), float(local.fun)))
        finite = [c for c in candidates if np.isfinite(c[1])]
        if not finite or (float(opt.x) >= 0.95 * upper and fu <= float(opt.fun) + 1e-8 * (1.0 + abs(float(opt.fun)))):
            upper *= 100.0
            continue
        best = min(finite, key=lambda c: c[1])
        if best[0] >= 0.95 * upper:
            upper *= 100.0
            continue
        break
    if best is None:
        raise RuntimeError("Fay--Herriot REML profile has no finite candidate")
    A, objective_hat = best
    objective_zero = objective(0.0)
    boundary = objective_zero <= objective_hat + 1e-10 * (1.0 + abs(objective_zero))
    if boundary:
        A = 0.0
    comp = _fh_components(A, y, d, X)
    wi, Q = comp["wi"], comp["Q"]
    B = d * wi
    var_A = 2.0 / float(np.sum(wi**2))
    g1 = d * (1.0 - B)
    leverage = np.einsum("ij,jk,ik->i", X, Q, X)
    g2 = (B**2) * leverage
    g3 = (B**2) * var_A * wi
    mse = g1 + g2 + 2.0 * g3
    eblup = comp["fitted"] + (A * wi) * comp["resid"]
    return {"A": float(A), "eblup": eblup, "mse": mse, "boundary": bool(boundary), "beta": comp["beta"]}


def _classify(value: float, mse: float) -> str:
    if not np.isfinite(value) or not np.isfinite(mse) or mse < 0:
        return "not_estimable"
    delta = 1.645 * math.sqrt(mse)
    if value + delta < 1:
        return "below_1"
    if value - delta > 1:
        return "above_1"
    return "compatible_with_1"


def _fh_records(records: pd.DataFrame, model: str, variance_col: str = "variance") -> dict[str, Any]:
    if records.empty:
        return {"status": "not_estimable", "reason": "no_city_estimates", "lambda": np.nan, "sigma_u2": np.nan, "median_variance": np.nan, "boundary": False}
    records = records.loc[np.isfinite(records["beta"]) & np.isfinite(records[variance_col]) & (records[variance_col] > 0)].copy()
    if len(records) < 10:
        return {"status": "not_estimable", "reason": "fewer_than_10_cities", "lambda": np.nan, "sigma_u2": np.nan, "median_variance": np.nan, "boundary": False}
    if model == "intercept_only":
        X = np.ones((len(records), 1), dtype=float)
    else:
        X = np.column_stack((np.ones(len(records)), records["north"].to_numpy(float), records["central"].to_numpy(float)))
    fit = fit_fh(records["beta"].to_numpy(float), records[variance_col].to_numpy(float), X)
    med = float(records[variance_col].median())
    denom = fit["A"] + med
    if denom <= 0 or not np.isfinite(denom):
        return {"status": "not_estimable", "reason": "non_positive_lambda_denominator", "lambda": np.nan, "sigma_u2": fit["A"], "median_variance": med, "boundary": fit["boundary"]}
    return {"status": "estimable", "reason": "", "lambda": float(fit["A"] / denom), "sigma_u2": fit["A"], "median_variance": med, "boundary": fit["boundary"]}


def full_period(panel: pd.DataFrame, bootstrap_attempts: int, seed: int, tau: Mapping[int, float] | None = None) -> tuple[pd.DataFrame, float]:
    """Estimate full-period I2, FH I3, and the bootstrap classification flag."""

    if tau is None:
        tau = estimate_quarter_effects(panel)
    q = prepare_reliability_panel(panel, tau)
    pos = q.loc[q["pos"]].groupby("city_key")["lnN"].agg(n_positive="size", span=lambda x: x.max() - x.min())
    cities = sorted(pos.index[(pos["n_positive"] >= 8) & (pos["span"] >= 0.3)])
    if len(cities) != 70:
        raise ValueError(f"reliability full-period qualification expected 70 cities, found {len(cities)}")
    groups = {city: q.loc[q["city_key"].eq(city) & q["obs"]].sort_values("quarter_period_ordinal") for city in cities}
    rows = []
    fits: dict[str, dict[str, Any]] = {}
    for city in cities:
        g = groups[city]
        fit = fit_city(g["Q"], g["lnN"], g["offset"])
        if fit["status"] != "ok":
            raise RuntimeError(f"Full-period city fit failed for {city}: {fit['reason']}")
        fits[city] = fit
        first = g.iloc[0]
        rows.append({"city_key": city, "city": str(first["city"]), "north": int(first["north"]), "central": int(first["central"]), "I2": fit["beta"], "I2_se_HC1": fit["se_hc1"], "I2_variance": fit["variance"], "n_quarters": len(g), "n_positive": int((g["Q"] > 0).sum()), "n_zero": int((g["Q"] == 0).sum())})
    base = pd.DataFrame(rows).sort_values("city_key").reset_index(drop=True)
    fh_raw = fit_fh(base["I2"].to_numpy(), base["I2_variance"].to_numpy(),
                    np.column_stack((np.ones(len(base)), base.north, base.central)))
    base["I3"] = fh_raw["eblup"]
    base["MSE_PR"] = fh_raw["mse"]
    base["ci90_low"] = base["I3"] - 1.645 * np.sqrt(base["MSE_PR"])
    base["ci90_high"] = base["I3"] + 1.645 * np.sqrt(base["MSE_PR"])
    base["classification"] = [_classify(v, m) for v, m in zip(base.I3, base.MSE_PR)]

    rng = np.random.default_rng(seed)
    boot_rows = []
    for city in cities:
        g = groups[city]
        years = np.sort(g["year"].astype(int).unique())
        year_idx = {year: np.flatnonzero(g["year"].to_numpy(int) == year) for year in years}
        betas = []
        for _ in range(int(bootstrap_attempts)):
            selected = rng.choice(years, size=len(years), replace=True)
            idx = np.concatenate([year_idx[y] for y in selected])
            draw = fit_city(g["Q"].to_numpy(float)[idx], g["lnN"].to_numpy(float)[idx], g["offset"].to_numpy(float)[idx])
            if draw["status"] == "ok":
                betas.append(float(draw["beta"]))
        se = float(np.std(np.asarray(betas), ddof=1)) if len(betas) >= 2 else np.nan
        boot_rows.append({"city_key": city, "bootstrap_se": se, "successful": len(betas)})
    boot = pd.DataFrame(boot_rows)
    ratios = boot.merge(base[["city_key", "I2_se_HC1"]], on="city_key")
    ratio = float(np.median((ratios["bootstrap_se"] / ratios["I2_se_HC1"]).replace([np.inf, -np.inf], np.nan).dropna()))
    if not np.isfinite(ratio):
        raise RuntimeError("Bootstrap produced no finite HC1 ratios")
    # Refit the FH model with the bootstrap variances only to obtain the
    # open-circle marker used by Figure 10a. This post hoc display sensitivity
    # was specified after the full-period bootstrap results and does not
    # replace the main HC1/FH classification.
    boot["bootstrap_variance"] = boot["bootstrap_se"] ** 2
    boot_records = base[["city_key", "I2", "north", "central"]].merge(boot, on="city_key", validate="one_to_one")
    valid_boot = boot_records.loc[np.isfinite(boot_records["bootstrap_variance"]) & (boot_records["bootstrap_variance"] > 0)].copy()
    if len(valid_boot) >= 10:
        boot_fit = fit_fh(
            valid_boot["I2"].to_numpy(float),
            valid_boot["bootstrap_variance"].to_numpy(float),
            np.column_stack((np.ones(len(valid_boot)), valid_boot.north, valid_boot.central)),
        )
        valid_boot["I3_bootstrap"] = boot_fit["eblup"]
        valid_boot["MSE_bootstrap"] = boot_fit["mse"]
        valid_boot["classification_bootstrap"] = [_classify(v, m) for v, m in zip(valid_boot.I3_bootstrap, valid_boot.MSE_bootstrap)]
        changed_map = valid_boot.set_index("city_key")["classification_bootstrap"]
        alternate = base["city_key"].map(changed_map)
        base["classification_changed"] = alternate.notna() & alternate.ne(base["classification"])
    else:
        # This branch is useful for a deliberately tiny smoke test.  The
        # The supplied 999-draw analysis has all 70 finite city bootstrap variances.
        base["classification_changed"] = False
    sensitivity = base.set_index("city_key")[["I2", "I2_variance", "north", "central"]].copy()
    affected = []
    for city, observations in groups.items():
        first_active = observations.loc[observations["Q"] > 0, "quarter_period_ordinal"].min()
        keep = observations["quarter_period_ordinal"] >= first_active
        if keep.all():
            continue
        affected.append(city)
        after_entry = observations.loc[keep]
        estimate = fit_city(after_entry["Q"], after_entry["lnN"], after_entry["offset"])
        if estimate["status"] != "ok":
            raise RuntimeError(f"Post-entry fit failed for {city}: {estimate['reason']}")
        sensitivity.loc[city, ["I2", "I2_variance"]] = [estimate["beta"], estimate["variance"]]
    shrunk = fit_fh(sensitivity["I2"].to_numpy(), sensitivity["I2_variance"].to_numpy(),
                    np.column_stack((np.ones(len(sensitivity)), sensitivity.north, sensitivity.central)))
    sensitivity["I3"] = shrunk["eblup"]
    sensitivity["classification"] = [_classify(value, mse) for value, mse in zip(shrunk["eblup"], shrunk["mse"])]
    OUTPUT.mkdir(exist_ok=True)
    sensitivity.loc[affected, ["I2", "I3", "classification"]].to_csv(OUTPUT / "elasticity_after_first_activity.csv")
    failed_draws = len(cities) * bootstrap_attempts - int(boot["successful"].sum())
    print(f"Calendar-year bootstrap: {failed_draws} failed draws in {len(cities) * bootstrap_attempts} attempts.")
    return base, ratio


def _window_qualify(frame: pd.DataFrame, length: int) -> bool:
    if len(frame) != length or not bool(frame["obs"].all()):
        return False
    pos = frame.loc[frame["pos"], "lnN"]
    return len(pos) >= 8 and np.isfinite(pos.max() - pos.min()) and float(pos.max() - pos.min()) >= 0.3


def rolling_reliability(q: pd.DataFrame, se_multiplier: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Estimate all rolling FH specifications and return Figure 10 summaries."""

    ords = sorted(q["quarter_period_ordinal"].astype(int).unique())
    if ords != list(range(ords[0], ords[-1] + 1)):
        raise ValueError("reliability rolling quarters are not consecutive")
    groups = {city: g.sort_values("quarter_period_ordinal") for city, g in q.groupby("city_key", sort=True)}
    by_window: dict[tuple[int, int], set[str]] = {}
    by_length: dict[int, set[str]] = {}
    for L in LENGTHS:
        all_cities: set[str] = set()
        for start in range(ords[0], ords[-1] - L + 2):
            eligible = set()
            for city, g in groups.items():
                w = g.loc[g["quarter_period_ordinal"].between(start, start + L - 1)]
                if _window_qualify(w, L):
                    eligible.add(city)
            by_window[(L, start)] = eligible
            all_cities |= eligible
        by_length[L] = all_cities
    reference16 = by_length[16]
    common = by_length[8] & by_length[12] & by_length[16]
    rows = []
    scaled_rows = []
    for L in LENGTHS:
        starts = sorted(start for length, start in by_window if length == L)
        for start in starts:
            eligible = by_window[(L, start)]
            fits = {}
            for city in sorted(eligible):
                w = groups[city].loc[groups[city]["quarter_period_ordinal"].between(start, start + L - 1)]
                fit = fit_city(w.loc[w["obs"], "Q"], w.loc[w["obs"], "lnN"], w.loc[w["obs"], "offset"])
                if fit["status"] == "ok":
                    fits[city] = fit
            subsets = {"main": eligible, "reference16": eligible & reference16, "common": eligible & common}
            for set_name, cities in subsets.items():
                good = sorted(city for city in cities if city in fits)
                records = pd.DataFrame(
                    [
                        {"city_key": city, "beta": fits[city]["beta"], "variance": fits[city]["variance"], "north": int(groups[city]["north"].iloc[0]), "central": int(groups[city]["central"].iloc[0])}
                        for city in good
                    ]
                )
                for model in ("intercept_only", "north_central"):
                    fit = _fh_records(records, model)
                    rows.append({"L": L, "start": start, "city_set": set_name, "model": model, **fit})
            # Post hoc sensitivity, specified after the full-period bootstrap
            # results: multiply every city HC1 variance by the squared
            # full-period bootstrap/HC1 SE ratio, then refit FH.
            good = sorted(city for city in eligible if city in fits)
            records = pd.DataFrame(
                [{"city_key": city, "beta": fits[city]["beta"], "variance": fits[city]["variance"] * se_multiplier**2, "north": int(groups[city]["north"].iloc[0]), "central": int(groups[city]["central"].iloc[0])} for city in good]
            )
            sf = _fh_records(records, "intercept_only")
            scaled_rows.append({"L": L, "start": start, **sf})
    row_df = pd.DataFrame(rows)
    scaled_df = pd.DataFrame(scaled_rows)
    lam_rows = []
    for L in LENGTHS:
        main = row_df.loc[(row_df.L == L) & (row_df.city_set == "main") & (row_df.model == "intercept_only") & (row_df.status == "estimable"), "lambda"]
        scaled = scaled_df.loc[(scaled_df.L == L) & (scaled_df.status == "estimable"), "lambda"]
        lam_rows.extend(
            [
                {"L": L, "variant": "HC1", "median": float(main.median()), "min": float(main.min()), "max": float(main.max())},
                {"L": L, "variant": "scaled", "median": float(scaled.median()), "min": float(scaled.min()), "max": float(scaled.max())},
            ]
        )
    return pd.DataFrame(lam_rows), row_df, scaled_df


def retest(q: pd.DataFrame) -> pd.DataFrame:
    fits: dict[str, dict[str, float]] = {}
    eligible: dict[str, set[str]] = {}
    for name, first, last in HALVES:
        h = q.loc[q["quarter"].between(first, last)]
        eligible[name] = set()
        fits[name] = {}
        for city, frame in h.groupby("city_key", sort=True):
            pos = frame.loc[frame["pos"], "lnN"]
            span = float(pos.max() - pos.min()) if len(pos) else np.nan
            if len(pos) < 8 or not np.isfinite(span) or span < 0.3:
                continue
            eligible[name].add(str(city))
            f = frame.loc[frame["obs"]]
            fit = fit_city(f["Q"], f["lnN"], f["offset"])
            if fit["status"] == "ok":
                fits[name][str(city)] = float(fit["beta"])
    both = sorted(eligible["first"] & eligible["second"])
    rows = [{"first": fits["first"][city], "second": fits["second"][city], "label": {"宁波": "Ningbo", "深圳": "Shenzhen", "西安": "Xi'an", "无锡": "Wuxi"}.get(city, "")} for city in both if city in fits["first"] and city in fits["second"]]
    return pd.DataFrame(rows)


def _read_figure_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cities = read_csv(FIG_DATA / "cities.csv")
    lam = read_csv(FIG_DATA / "lambda.csv")
    pairs = read_csv(FIG_DATA / "retest.csv")
    required = {"rank", "city_key", "I3", "ci90_low", "ci90_high", "classification", "classification_changed"}
    if not required.issubset(cities.columns) or len(cities) != 70:
        raise ValueError("data/figures/fig10/cities.csv must contain the 70 final city indicators")
    return cities, lam, pairs


def draw_figure(cities: pd.DataFrame, lam: pd.DataFrame, pairs: pd.DataFrame):
    """Draw the three reliability Figure 10 panels with the shared output helper."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, GREY, DARK = "#2a78d6", "#eb6834", "#9a9a9a", "#333333"
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "FreeSerif", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "legend.frameon": False,
            "savefig.dpi": 400,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
        }
    )
    ccol = {"below_1": BLUE, "compatible_with_1": GREY, "above_1": ORANGE}
    clab = {"below_1": "Below 1", "compatible_with_1": "Compatible with 1", "above_1": "Above 1"}
    pairs = pairs.fillna("")
    fig = plt.figure(figsize=(7.2, 4.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.62, wspace=0.32)
    ax = fig.add_subplot(gs[0, :])
    for _, row in cities.iterrows():
        color = ccol[str(row.classification)]
        ax.plot([row["rank"], row["rank"]], [row.ci90_low, row.ci90_high], color=color, lw=0.9)
        changed = bool(row.classification_changed)
        ax.plot(row["rank"], row.I3, "o", ms=3.6, color=color, mfc="white" if changed else color, mew=1.0)
    ax.axhline(1, color="#555555", lw=0.8, ls="--")
    ax.set_xlim(-0.5, len(cities) + 1.5)
    ax.set_xticks([1, 20, 40, 60, 70])
    ax.set_xlabel("City rank by shrunken elasticity")
    ax.set_ylabel("Shrunken elasticity (90% interval)")
    counts = cities.classification.value_counts()
    handles = [plt.Line2D([], [], color=ccol[k], marker="o", ms=3.6, lw=0.9, label=f"{clab[k]} ({int(counts.get(k, 0))})") for k in ("below_1", "compatible_with_1", "above_1")]
    handles.append(plt.Line2D([], [], color="#555555", marker="o", ms=3.6, mfc="white", lw=0, label=f"Class changes with bootstrap errors ({int(cities.classification_changed.sum())})"))
    ax.legend(handles=handles, loc="upper left", fontsize=8, ncol=2, handlelength=1.2, columnspacing=1.0)
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title("a  Shrunken city elasticities\n70 cities, 2017–2023, conventional (HC1) errors", loc="left", fontsize=9, pad=6)

    axb = fig.add_subplot(gs[1, 0])
    for variant, color, off, label, y in (("HC1", BLUE, -0.25, "Conventional\n(HC1) errors", 0.80), ("scaled", ORANGE, 0.25, "Errors scaled by\nbootstrap ratio", 0.40)):
        v = lam.loc[lam.variant.eq(variant)]
        axb.vlines(v.L + off, v["min"], v["max"], color=color, lw=1.0, alpha=0.6)
        axb.plot(v.L + off, v["median"], "o-", color=color, ms=4, lw=1.4)
        axb.text(13.0, y, label, color=color, fontsize=8, va="center", ha="left")
    axb.axhline(0.7, color="#555555", lw=0.8, ls="--")
    axb.text(8.7, 0.715, "standard 0.7", fontsize=8, color="#555555", va="bottom")
    axb.set_xticks([8, 12, 16]); axb.set_xlim(7, 17); axb.set_ylim(0, 1.03)
    axb.set_xlabel("Window length (quarters)"); axb.set_ylabel("Median reliability across starts")
    axb.yaxis.grid(True, color="#e6e6e6", lw=0.6); axb.set_axisbelow(True)
    axb.set_title("b  Reliability by window length\nMedian and range over start quarters", loc="left", fontsize=9, pad=6)

    axc = fig.add_subplot(gs[1, 1])
    axc.plot([-0.6, 2.2], [-0.6, 2.2], color=GREY, lw=0.7, ls=":", zorder=1)
    axc.scatter(pairs["first"], pairs["second"], s=14, color=DARK, zorder=3)
    offsets = {"Ningbo": (-4, 6, "right"), "Shenzhen": (-3, -9, "left"), "Xi'an": (5, 3, "left"), "Wuxi": (5, -6, "left")}
    for _, row in pairs.loc[pairs.label.isin(offsets)].iterrows():
        dx, dy, ha = offsets[row.label]
        axc.annotate(row.label, (row["first"], row["second"]), xytext=(dx, dy), textcoords="offset points", fontsize=8, ha=ha)
    rho = pairs[["first", "second"]].rank().corr().iloc[0, 1]
    axc.text(0.97, 0.95, f"Spearman ρ = {rho:.2f}".replace("-", "−"), transform=axc.transAxes, ha="right", va="top", fontsize=8)
    axc.set_xlim(-0.8, 6.3); axc.set_ylim(-0.6, 2.2)
    axc.set_xlabel("City elasticity, 2019Q1–2021Q2"); axc.set_ylabel("City elasticity, 2021Q3–2023Q4")
    axc.set_title("c  Two periods\n23 cities eligible in both", loc="left", fontsize=9, pad=6)
    return finish_figure(fig, "fig10")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures-only", action="store_true", help="read final figure data, skip all estimation")
    parser.add_argument("--bootstrap-attempts", type=int, default=BOOTSTRAP_ATTEMPTS, help="calendar-year bootstrap draws per city (default: 999)")
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args(argv)
    if args.bootstrap_attempts < 2:
        raise ValueError("--bootstrap-attempts must be at least 2")

    if args.figures_only:
        cities, lam, pairs = _read_figure_data()
        ratio = "precomputed figure source"
    else:
        panel = load_panel()
        tau = estimate_quarter_effects(panel)
        base, ratio = full_period(panel, args.bootstrap_attempts, args.seed, tau=tau)
        q = prepare_reliability_panel(panel, tau)
        # The post hoc sensitivity, specified after the full-period bootstrap
        # results, uses the published 3.268 multiplier. The exact machine
        # bootstrap median is retained only as a diagnostic printout and is
        # not silently substituted into Figure 10.
        lam, windows, scaled = rolling_reliability(q, POST_HOC_BOOTSTRAP_SE_MULTIPLIER)
        estimates = windows[windows["status"].eq("estimable")]
        summary = estimates.groupby(["L", "city_set", "model"])["lambda"].agg(["median", "min", "max"])
        scaled_summary = scaled[scaled["status"].eq("estimable")].groupby("L")["lambda"].agg(["median", "min", "max"])
        scaled_summary = scaled_summary.assign(city_set="main", model="scaled").reset_index().set_index(["L", "city_set", "model"])
        pd.concat([summary, scaled_summary]).sort_index().to_csv(OUTPUT / "window_reliability.csv")
        main = summary.xs(("main", "intercept_only"), level=("city_set", "model"))
        qualifying = main.loc[main["median"] >= 0.7].index
        print("Shortest window reaching 0.7 (quarters):", min(qualifying) if len(qualifying) else "none")
        pairs = retest(q)
        cities = base[["city_key", "city", "I3", "ci90_low", "ci90_high", "classification", "classification_changed"]].sort_values("I3").reset_index(drop=True)
        cities.insert(0, "rank", np.arange(1, len(cities) + 1))
        # Keep the main fit and bootstrap marker in memory.  No city-quarter
        # or bootstrap output is written by this entry point.
    render_tables("tableS27")
    figure_path = draw_figure(cities, lam, pairs)
    print({"figure": str(figure_path.relative_to(OUTPUT.parent)).replace("\\", "/"), "table": "output/tableS27.html", "mode": "figures-only" if args.figures_only else "estimated", "bootstrap_se_multiplier_actual": ratio, "post_hoc_bootstrap_multiplier_used": POST_HOC_BOOTSTRAP_SE_MULTIPLIER, "multiplier_provenance": "specified after the full-period bootstrap results"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
