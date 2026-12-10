"""Estimate annual city-type PPML models and draw Figure 7.

The default command reads the annual panel and city attributes, writes results
to output/city_types, and produces Figure 7 and Tables S20–S23.
Use --figures-only to draw Figure 7 from the supplied figure data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import linalg, stats

from common import render_tables

try:
    from ._models import fit_ppml as _public_fit_ppml
except ImportError:  # Run as a script from the repository.
    from _models import fit_ppml as _public_fit_ppml

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - plotting is optional for table-only use
    plt = None


HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "output"
RESULTS = OUTPUT / "city_types"
FIGURE_DIR = DATA / "figures" / "fig07"

SCENARIOS = ("original", "A", "B", "R05", "R10")
WEATHER = (
    "weather_hdd18_degree_days",
    "weather_cdd24_degree_days",
    "weather_precipitation_sum_mm",
    "weather_wind_speed_mean_ms",
    "weather_relative_humidity_mean_pct",
)
GROUPS = {
    "G1": ("central", "other"),
    "G2": ("north", "south"),
    "G3": ("low", "middle", "high"),
}
GROUP_LEVELS = {
    **GROUPS,
    # G3 and the population sensitivity grouping share the published cut points.
    # Validate both labels on the reference sample before fitting the models.
    "population_tercile": ("low", "middle", "high"),
    "gdp_pc_tercile": ("low", "middle", "high"),
    "entry_cohort": ("early", "late"),
    "initial_scale": ("low", "middle", "high"),
}
PRIMARY_GROUPS = ("G1", "G2", "G3")
PAIR_CONTRASTS = {
    "G1": ("central", "other"),
    "G2": ("north", "south"),
    "G3": ("high", "low"),
    "population_tercile": ("high", "low"),
    "gdp_pc_tercile": ("high", "low"),
}
M2_GROUPS = ("G1", "G2", "G3", "entry_cohort", "initial_scale")
M2_REFERENCE = {
    "G1": "other",
    "G2": "south",
    "G3": "low",
    "entry_cohort": "early",
    "initial_scale": "low",
}
PUBLISHED_CUTS = {
    "population_2020": (3963333.3333333335, 7406666.666666665),
    "gdp_pc_2019": (55940.33333333333, 92558.0),
}


def read_csv(path: Path) -> pd.DataFrame:
    """Read a UTF-8 public CSV with a stable low-memory setting."""

    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)


def _num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _category(values: pd.Series) -> pd.Series:
    """Normalize public categorical fields without converting missing to text."""

    out = values.astype("string").str.strip()
    return out.mask(out.isin(["", "nan", "None", "<NA>"]))


def _write_output_csv(frame: pd.DataFrame, name: str) -> Path:
    target = RESULTS / name
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=False, encoding="utf-8-sig", lineterminator="\n", float_format="%.15g")
    return target


def _json_safe(value: Any) -> Any:
    """Convert NumPy/Pandas scalar values before writing a runtime manifest."""

    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is pd.NA:
        return None
    return value


def _write_output_json(value: Mapping[str, Any], name: str) -> Path:
    target = RESULTS / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(_json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return target


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_annual_panel() -> pd.DataFrame:
    """Read and validate the one public annual-panel input."""

    path = DATA / "annual_panel.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = read_csv(path)
    required = {"city_key", "city", "province", "year", "Q", "E", "W", *WEATHER}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise KeyError(f"annual_panel.csv missing required columns: {missing}")
    if raw.duplicated(["city_key", "year"]).any():
        raise ValueError("annual_panel.csv must be unique on city_key-year")
    return raw.sort_values(["city_key", "year"], kind="stable").reset_index(drop=True)


def load_city_attributes() -> pd.DataFrame:
    """Read the city attributes without rebuilding or overwriting them."""

    path = DATA / "city_attributes.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    attrs = read_csv(path)
    required = {
        "city_key",
        "city",
        "province",
        "G1",
        "G2",
        "G3",
        "population_2020",
        "population_tercile",
        "gdp_pc_2019",
        "gdp_pc_tercile",
        "entry_year",
    }
    missing = sorted(required - set(attrs.columns))
    if missing:
        raise KeyError(f"city_attributes.csv missing required columns: {missing}")
    if attrs["city_key"].isna().any() or attrs.duplicated("city_key").any():
        raise ValueError("city_attributes.csv must contain one nonmissing row per city_key")
    attrs = attrs.copy()
    for column in ("G1", "G2", "G3", "population_tercile", "gdp_pc_tercile"):
        attrs[column] = _category(attrs[column])
    for column in ("population_2020", "gdp_pc_2019", "entry_year"):
        attrs[column] = _num(attrs[column])
    return attrs.sort_values("city_key", kind="stable").reset_index(drop=True)


def _linear_tercile_cutpoints(values: pd.Series) -> tuple[float, float]:
    clean = _num(values).replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
    if not len(clean):
        return (np.nan, np.nan)
    cuts = np.quantile(clean, [1 / 3, 2 / 3], method="linear")
    return float(cuts[0]), float(cuts[1])


def _tercile_labels(values: pd.Series, cut1: float, cut2: float) -> pd.Series:
    """Assign public low/middle/high labels while preserving missingness."""

    numeric = _num(values)
    out = pd.Series(pd.NA, index=values.index, dtype="string")
    finite = np.isfinite(numeric)
    if np.isfinite(cut1) and np.isfinite(cut2):
        out.loc[finite & numeric.le(cut1)] = "low"
        out.loc[finite & numeric.gt(cut1) & numeric.le(cut2)] = "middle"
        out.loc[finite & numeric.gt(cut2)] = "high"
    return out


def derive_city_type_attributes(
    attrs: pd.DataFrame,
    panel: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, tuple[float, float]], pd.DataFrame]:
    """Derive city-type entry and initial-scale fields from the two public inputs.

    The initial-scale value is the facility density in the first *following*
    complete calendar year, never the entry-year count.  Tercile cut points
    are therefore calculated on the original-series positive-activity sample after
    that support has been reconstructed from the public annual panel.
    """

    out = attrs.copy()
    entry_year = _num(out["entry_year"])
    out["entry_cohort"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out.loc[entry_year.le(2019), "entry_cohort"] = "early"
    out.loc[entry_year.ge(2020), "entry_cohort"] = "late"
    out["initial_scale_year"] = entry_year.add(1).where(entry_year.notna())

    required = {"city_key", "year", "E", "W", "source_week_rows", "calendar_week_count"}
    missing = sorted(required - set(panel.columns))
    if missing:
        raise KeyError(f"annual_panel.csv missing initial-scale fields: {missing}")
    annual = panel[list(required)].copy()
    for column in ("year", "E", "W", "source_week_rows", "calendar_week_count"):
        annual[column] = _num(annual[column])
    annual = annual.rename(columns={"year": "initial_scale_year"})
    out = out.merge(annual, on=["city_key", "initial_scale_year"], how="left", validate="one_to_one")
    complete = (
        np.isfinite(out["E"])
        & np.isfinite(out["W"])
        & np.isfinite(out["source_week_rows"])
        & np.isfinite(out["calendar_week_count"])
        & out["E"].gt(0)
        & out["W"].gt(0)
        & np.isclose(out["W"], out["calendar_week_count"])
        & np.isclose(out["source_week_rows"], out["calendar_week_count"])
    )
    out["initial_scale_value"] = (out["E"] / out["W"]).where(complete)
    out = out.drop(columns=["E", "W", "source_week_rows", "calendar_week_count"])

    # This support construction has no dependence on initial_scale, so it is
    # safe to use as the fixed reference sample for its own cut points.
    reference = load_annual_support("original", out, panel=panel)
    reference_keys = reference["city_key"].drop_duplicates().tolist()
    lookup = out.set_index("city_key")
    cutpoints = {
        "initial_scale_value": _linear_tercile_cutpoints(
            lookup.reindex(reference_keys)["initial_scale_value"]
        )
    }
    cut1, cut2 = cutpoints["initial_scale_value"]
    out["initial_scale"] = _tercile_labels(out["initial_scale_value"], cut1, cut2)
    return out, cutpoints, reference


def _scenario_columns(frame: pd.DataFrame, scenario: str) -> tuple[str, str, str]:
    if scenario == "original":
        cols = ("Q", "E", "W")
    else:
        cols = (f"Q_{scenario}", f"E_{scenario}", f"W_{scenario}")
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise KeyError(f"annual_panel.csv lacks {missing} for scenario {scenario}")
    return cols


def load_annual_support(
    scenario: str,
    attrs: pd.DataFrame,
    *,
    sample: str = "positive",
    exclude_year: int | None = None,
    panel: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the annual city-type sample from public inputs only.

    ``positive`` implements the published positive-activity sample.
    ``with_zeros`` retains compatible zero outcomes after removing all-zero
    and singleton cities.  Both use the selected facility series.
    """

    raw = load_annual_panel() if panel is None else panel.copy()
    qcol, ecol, wcol = _scenario_columns(raw, scenario)
    needed = ["city_key", "city", "province", "year", qcol, ecol, wcol, *WEATHER]
    missing = [c for c in needed if c not in raw.columns]
    if missing:
        raise KeyError(f"annual panel missing columns {missing}")
    d = raw[needed].copy()
    d = d.rename(columns={qcol: "Q", ecol: "E", wcol: "W"})
    for col in ("Q", "E", "W", "year", *WEATHER):
        d[col] = _num(d[col])
    if exclude_year is not None:
        d = d.loc[d["year"].ne(int(exclude_year))].copy()
    attributes = attrs.drop(columns=[c for c in ("city", "province", "admin_code") if c in attrs], errors="ignore")
    d = d.merge(attributes, on="city_key", how="left", validate="many_to_one")
    d["N"] = d["E"] / d["W"]
    d["lnN"] = np.log(d["N"].where(d["N"] > 0))
    d["lnW"] = np.log(d["W"].where(d["W"] > 0))
    valid = (
        np.isfinite(d["Q"])
        & d["Q"].ge(0)
        & np.isfinite(d["E"])
        & d["E"].gt(0)
        & np.isfinite(d["W"])
        & d["W"].gt(0)
        & np.isfinite(d["N"])
        & d["N"].gt(0)
        & np.isfinite(d[list(WEATHER)].to_numpy(float)).all(axis=1)
    )
    candidate = d.loc[valid].copy()
    if sample == "positive":
        candidate = candidate.loc[candidate["Q"].gt(0)].copy()
    elif sample == "with_zeros":
        sums = candidate.groupby("city_key", sort=False)["Q"].sum(min_count=1)
        candidate = candidate.loc[candidate["city_key"].isin(sums.index[sums.gt(0)])].copy()
    else:
        raise ValueError(f"unknown city-type annual sample {sample!r}")
    counts = candidate.groupby("city_key", sort=False).size()
    singleton = set(counts[counts.eq(1)].index.astype(str))
    candidate = candidate.loc[~candidate.city_key.astype(str).isin(singleton)].copy()
    return candidate.sort_values(["city_key", "year"], kind="stable").reset_index(drop=True)


def _independent_columns(x: np.ndarray, names: Sequence[str], rtol: float = 1e-10) -> tuple[np.ndarray, list[str], list[int]]:
    if x.size == 0:
        return x, [], []
    q, r, piv = linalg.qr(x, mode="economic", pivoting=True)
    diag = np.abs(np.diag(r)) if r.size else np.array([])
    tol = rtol * max(x.shape) * (diag.max() if diag.size else 1.0)
    rank = int((diag > tol).sum())
    keep = sorted(int(i) for i in piv[:rank])
    return x[:, keep], [str(names[i]) for i in keep], keep


def _design_with_independent_fe(
    main: np.ndarray,
    main_names: Sequence[str],
    fixed_effects: np.ndarray,
    fixed_effect_names: Sequence[str],
    *,
    rtol: float = 1e-10,
) -> tuple[np.ndarray, list[str]]:
    """Keep displayed regressors intact and retain only independent FE columns.

    A generic pivoted QR over the whole matrix can legally replace a displayed
    slope with an algebraically equivalent dummy column.  That is unsuitable
    for a reproducible public estimation interface, so this routine first
    locks the intercept, slopes and weather controls, then rank-reduces only
    the nuisance fixed-effect block.
    """

    if main.shape[1] != len(main_names) or fixed_effects.shape[1] != len(fixed_effect_names):
        raise ValueError("design/name dimension mismatch")
    if np.linalg.matrix_rank(main) != main.shape[1]:
        # Return the invalid displayed block unchanged.  fit_ppml will report
        # it as not identified rather than silently deleting a named term.
        return main, list(main_names)
    if not fixed_effects.shape[1]:
        return main, list(main_names)
    q, _ = linalg.qr(main, mode="economic")
    residual = fixed_effects - q @ (q.T @ fixed_effects)
    _, r, piv = linalg.qr(residual, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(r)) if r.size else np.array([])
    tolerance = rtol * max(residual.shape) * (diagonal.max() if diagonal.size else 1.0)
    rank = int((diagonal > tolerance).sum())
    keep = sorted(int(index) for index in piv[:rank])
    if not keep:
        return main, list(main_names)
    return (
        np.hstack([main, fixed_effects[:, keep]]),
        [*map(str, main_names), *(str(fixed_effect_names[index]) for index in keep)],
    )


def _dummy_block(values: pd.Series, prefix: str, *, drop_first: bool = True) -> tuple[np.ndarray, list[str]]:
    text = values.astype("string").fillna("<missing>").astype(str)
    levels = sorted(text.unique())
    if drop_first and levels:
        levels = levels[1:]
    if not levels:
        return np.zeros((len(text), 0)), []
    return np.column_stack([(text == level).astype(float) for level in levels]), [f"{prefix}[{level}]" for level in levels]


def _valid_group_values(frame: pd.DataFrame, group: str) -> pd.Series:
    """Return nonmissing category labels for one city-type grouping."""

    if group not in GROUP_LEVELS:
        raise KeyError(f"unknown city-type group {group!r}")
    values = _category(frame[group])
    return values.notna() & values.isin(GROUP_LEVELS[group])


def _prune_fe_support(frame: pd.DataFrame, axes: Mapping[str, pd.Series]) -> tuple[pd.DataFrame, int]:
    """Iteratively remove singleton or all-zero fixed-effect cells.

    Positive-activity samples usually need no removals.  The explicit cleanup is
    important for the zero-inclusive sensitivity, where an all-zero
    group-by-year or province-by-year cell would otherwise be separated.
    """

    work = frame.copy()
    dropped = 0
    while not work.empty:
        drop = pd.Series(False, index=work.index)
        q = _num(work["Q"])
        for name, original in axes.items():
            labels = original.reindex(work.index).astype("string").fillna("<missing>")
            tab = pd.DataFrame({"label": labels, "Q": q}, index=work.index).groupby("label", sort=False)["Q"].agg(["size", "sum"])
            bad = tab.index[tab["size"].le(1) | tab["sum"].fillna(0).le(0)]
            if len(bad):
                drop |= labels.isin(bad)
        if not bool(drop.any()):
            break
        dropped += int(drop.sum())
        work = work.loc[~drop].copy()
    return work.reset_index(drop=True), dropped


def _support_for_group(
    frame: pd.DataFrame,
    group: str,
    *,
    province_year: bool = False,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply a supplied group label and fixed-effect support rule."""

    valid = _valid_group_values(frame, group)
    dropped_missing = int((~valid).sum())
    work = frame.loc[valid].copy()
    work[group] = _category(work[group])
    year = _num(work["year"]).astype("Int64").astype("string")
    axes: dict[str, pd.Series] = {
        "city": work["city_key"].astype("string"),
        "group_time": work[group].astype("string") + "__" + year,
    }
    if province_year:
        axes["province_time"] = work["province"].astype("string") + "__" + year
    pruned, dropped_fe = _prune_fe_support(work, axes)
    return pruned, {"dropped_missing_group": dropped_missing, "dropped_fe_support": dropped_fe}


def _support_for_m2(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Create the complete-case, estimable support for the additive M2."""

    valid = pd.Series(True, index=frame.index)
    for group in M2_GROUPS:
        valid &= _valid_group_values(frame, group)
    dropped_missing = int((~valid).sum())
    work = frame.loc[valid].copy()
    for group in M2_GROUPS:
        work[group] = _category(work[group])
    year = _num(work["year"]).astype("Int64").astype("string")
    axes = {"city": work["city_key"].astype("string"), "year": year}
    for group in ("G1", "G2", "G3"):
        axes[f"{group}_time"] = work[group].astype("string") + "__" + year
    pruned, dropped_fe = _prune_fe_support(work, axes)
    return pruned, {"dropped_missing_group": dropped_missing, "dropped_fe_support": dropped_fe}


def _design(
    frame: pd.DataFrame,
    group: str | None,
    *,
    additive: bool = False,
    province_year: bool = False,
) -> tuple[np.ndarray, list[str], list[str]]:
    """Construct the annual city-type PPML design with a full-rank basis."""

    blocks: list[np.ndarray] = [np.ones((len(frame), 1))]
    names: list[str] = ["Intercept"]
    main_terms: list[str] = []
    ln_n = _num(frame["lnN"]).to_numpy(float)
    if group is None:
        blocks.append(ln_n[:, None])
        names.append("beta[pooled]")
        main_terms.append("beta[pooled]")
    elif additive:
        blocks.append(ln_n[:, None])
        names.append("beta[reference:common]")
        main_terms.append("beta[reference:common]")
        for current_group in M2_GROUPS:
            values = _category(frame[current_group])
            reference = M2_REFERENCE[current_group]
            present = set(values.dropna().astype(str))
            if reference not in present:
                raise ValueError(f"M2 support lacks reference {current_group}={reference}")
            for level in GROUP_LEVELS[current_group]:
                if level == reference or level not in present:
                    continue
                term = f"delta[{current_group}={level}]"
                blocks.append((values.eq(level).to_numpy(float) * ln_n)[:, None])
                names.append(term)
                main_terms.append(term)
    else:
        if group not in GROUP_LEVELS:
            raise KeyError(f"unknown city-type group {group!r}")
        values = _category(frame[group])
        present = set(values.dropna().astype(str))
        for level in GROUP_LEVELS[group]:
            if level not in present:
                continue
            term = f"beta[{group}={level}]"
            blocks.append((values.eq(level).to_numpy(float) * ln_n)[:, None])
            names.append(term)
            main_terms.append(term)

    blocks.append(frame[list(WEATHER)].apply(_num).to_numpy(float))
    names.extend(WEATHER)
    main_width = sum(block.shape[1] for block in blocks)
    city_block, city_names = _dummy_block(frame["city_key"], "city")
    blocks.append(city_block)
    names.extend(city_names)
    year_text = _num(frame["year"]).astype("Int64").astype("string")

    if additive:
        # Model M2: common calendar FE plus additive G1/G2/G3-by-year FE.
        year_block, year_names = _dummy_block(year_text, "year")
        blocks.append(year_block)
        names.extend(year_names)
        for current_group in ("G1", "G2", "G3"):
            time_key = _category(frame[current_group]).astype("string") + "__" + year_text
            gt_block, gt_names = _dummy_block(time_key, f"{current_group}_time")
            blocks.append(gt_block)
            names.extend(gt_names)
    else:
        if province_year:
            province_time = frame["province"].astype("string") + "__" + year_text
            province_block, province_names = _dummy_block(province_time, "province_time")
            blocks.append(province_block)
            names.extend(province_names)
        time_key = (_category(frame[group]).astype("string") + "__" + year_text) if group else year_text
        time_block, time_names = _dummy_block(time_key, f"{group or 'year'}_time")
        blocks.append(time_block)
        names.extend(time_names)

    x_all = np.hstack(blocks)
    x, names = _design_with_independent_fe(
        x_all[:, :main_width],
        names[:main_width],
        x_all[:, main_width:],
        names[main_width:],
    )
    retained_main_terms = [term for term in main_terms if term in names]
    return x, names, retained_main_terms


def fit_ppml(
    frame: pd.DataFrame,
    group: str | None,
    *,
    additive: bool = False,
    province_year: bool = False,
    model_id: str = "city_type",
) -> dict[str, object]:
    """Fit PPML through the release-wide score/Hessian CR1 implementation."""

    try:
        x, names, main_terms = _design(frame, group, additive=additive, province_year=province_year)
    except (KeyError, ValueError, np.linalg.LinAlgError) as exc:
        return {"status": "not_identified", "reason": str(exc), "names": [], "main_terms": []}
    if not len(frame) or not x.shape[1] or x.shape[1] >= len(frame):
        return {
            "status": "not_identified",
            "reason": "design rank is not below observation count",
            "names": names,
            "main_terms": main_terms,
            "n": int(len(frame)),
            "cities": int(frame["city_key"].nunique()) if "city_key" in frame else 0,
        }
    try:
        public_fit = _public_fit_ppml(
            frame["Q"].to_numpy(float),
            x,
            names,
            frame["lnW"].to_numpy(float),
            frame["city_key"].astype(str),
            model_id=model_id,
        )
    except (FloatingPointError, ValueError, np.linalg.LinAlgError) as exc:
        return {
            "status": "not_identified",
            "reason": f"PPML failed: {exc}",
            "names": names,
            "main_terms": main_terms,
            "n": int(len(frame)),
            "cities": int(frame["city_key"].nunique()),
        }
    result: dict[str, object] = dict(public_fit)
    result.update(
        {
            "cov": np.asarray(public_fit["covariance"]),
            "main_terms": main_terms,
            "cities": int(frame["city_key"].nunique()),
            "reason": "",
            "score_max": float(public_fit.get("score_max_abs", np.nan)),
            "cr1_factor": float(public_fit.get("covariance_meta", {}).get("cr1_factor", np.nan)),
            "province_year": bool(province_year),
            "additive": bool(additive),
        }
    )
    return result


def _term_index(fit: Mapping[str, object], term: str) -> int:
    try:
        return list(fit["names"]).index(term)  # type: ignore[arg-type]
    except ValueError as exc:
        raise KeyError(term) from exc


def _coef(fit: Mapping[str, object], term: str) -> dict[str, float | str]:
    if fit.get("status") != "estimated" or term not in fit.get("names", []):
        return {"beta": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan, "p_beta_1": np.nan, "status": str(fit.get("status", "unsupported"))}
    i = _term_index(fit, term)
    b = float(np.asarray(fit["beta"])[i])
    se = float(np.sqrt(max(np.asarray(fit["cov"])[i, i], 0.0)))
    crit = float(stats.t.ppf(0.975, int(fit["df"])))
    p = float(2 * stats.t.sf(abs((b - 1) / se), int(fit["df"]))) if se > 0 else np.nan
    return {"beta": b, "se": se, "ci_low": b - crit * se, "ci_high": b + crit * se, "p_beta_1": p, "status": "estimated"}


def _linear_combination(
    fit: Mapping[str, object], weights: Mapping[str, float]
) -> dict[str, float | str]:
    """Return one city-clustered linear combination from a fitted PPML model."""

    if fit.get("status") != "estimated":
        return {
            "estimate": np.nan,
            "se": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "p_value": np.nan,
            "status": str(fit.get("status", "unsupported")),
        }
    try:
        vector = np.zeros(len(fit["names"]), dtype=float)  # type: ignore[arg-type]
        for term, value in weights.items():
            vector[_term_index(fit, term)] = float(value)
    except KeyError:
        return {
            "estimate": np.nan,
            "se": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "p_value": np.nan,
            "status": "not_identified",
        }
    beta = np.asarray(fit["beta"], dtype=float)
    covariance = np.asarray(fit["cov"], dtype=float)
    estimate = float(vector @ beta)
    se = float(np.sqrt(max(float(vector @ covariance @ vector), 0.0)))
    critical = float(stats.t.ppf(0.975, int(fit["df"])))
    return {
        "estimate": estimate,
        "se": se,
        "ci_low": estimate - critical * se,
        "ci_high": estimate + critical * se,
        "p_value": float(2 * stats.t.sf(abs(estimate / se), int(fit["df"]))) if se > 0 else np.nan,
        "status": "estimated",
    }


def _contrast(fit: Mapping[str, object], first: str, second: str) -> dict[str, float | str]:
    return _linear_combination(fit, {first: 1.0, second: -1.0})


def _wald(fit: Mapping[str, object], terms: Sequence[str]) -> dict[str, float | str]:
    if fit.get("status") != "estimated" or len(terms) < 2:
        return {"statistic": np.nan, "df": max(len(terms) - 1, 0), "p_value": np.nan, "status": str(fit.get("status", "unsupported"))}
    try:
        k = len(terms)
        c = np.zeros((k - 1, len(fit["names"])), dtype=float)  # type: ignore[arg-type]
        base = _term_index(fit, terms[0])
        for row, term in enumerate(terms[1:]):
            c[row, _term_index(fit, term)] = 1
            c[row, base] = -1
    except KeyError:
        return {"statistic": np.nan, "df": max(len(terms) - 1, 0), "p_value": np.nan, "status": "not_identified"}
    d = c @ np.asarray(fit["beta"])
    vc = c @ np.asarray(fit["cov"]) @ c.T
    try:
        stat = float(d @ np.linalg.solve(vc, d))
    except np.linalg.LinAlgError:
        return {"statistic": np.nan, "df": k - 1, "p_value": np.nan, "status": "not_identified"}
    return {"statistic": stat, "df": k - 1, "p_value": float(stats.chi2.sf(stat, k - 1)), "status": "estimated"}


def _fit_metadata(
    fit: Mapping[str, object], support: pd.DataFrame, support_info: Mapping[str, int]
) -> dict[str, object]:
    return {
        "n": int(fit.get("n", len(support))),
        "cities": int(fit.get("cities", support["city_key"].nunique())),
        "clusters": int(fit.get("clusters", support["city_key"].nunique())),
        "rank": fit.get("rank", np.nan),
        "cr1_factor": fit.get("cr1_factor", np.nan),
        "fit_status": fit.get("status", "not_identified"),
        "fit_reason": fit.get("reason", ""),
        **dict(support_info),
    }


def _observed_group_levels(support: pd.DataFrame, group: str) -> list[str]:
    values = set(_category(support[group]).dropna().astype(str))
    return [level for level in GROUP_LEVELS[group] if level in values]


def _group_estimate_rows(
    fit: Mapping[str, object],
    support: pd.DataFrame,
    group: str,
    *,
    scenario: str,
    sample: str,
    support_info: Mapping[str, int],
    output: list[dict[str, object]],
) -> list[str]:
    """Append slope rows and return the actual estimable group-slope terms."""

    terms: list[str] = []
    for level in _observed_group_levels(support, group):
        term = f"beta[{group}={level}]"
        terms.append(term)
        subgroup = support.loc[_category(support[group]).eq(level)]
        output.append(
            {
                "scenario": scenario,
                "sample": sample,
                "term": term,
                "group_variable": group,
                "group": level,
                **_coef(fit, term),
                **_fit_metadata(fit, support, support_info),
                "group_cities": int(subgroup["city_key"].nunique()),
                "group_city_years": int(len(subgroup)),
            }
        )
    return terms


def _apply_holm(tests: list[dict[str, object]]) -> None:
    """In-place Holm correction for the three pre-specified original-series Wald tests."""

    candidates = [
        (float(row["p_value"]), index)
        for index, row in enumerate(tests)
        if row.get("scenario") == "original"
        and row.get("row_type") == "overall_wald"
        and row.get("group_variable") in PRIMARY_GROUPS
        and np.isfinite(row.get("p_value", np.nan))
    ]
    candidates.sort(key=lambda item: item[0])
    running = 0.0
    total = len(candidates)
    for rank, (value, index) in enumerate(candidates):
        running = max(running, min(1.0, value * (total - rank)))
        tests[index]["p_holm"] = running
    for row in tests:
        row.setdefault("p_holm", np.nan)


def _fit_outputs(attrs: pd.DataFrame, panel: pd.DataFrame) -> dict[str, Any]:
    """Fit the formal five-series M1, pooled model, and additive M2."""

    estimates: list[dict[str, object]] = []
    tests: list[dict[str, object]] = []
    directions: list[dict[str, object]] = []
    original_supports: dict[str, pd.DataFrame] = {}
    contrasts: dict[tuple[str, str], float] = {}

    for scenario in SCENARIOS:
        source = load_annual_support(scenario, attrs, panel=panel)
        for group in PRIMARY_GROUPS:
            support, support_info = _support_for_group(source, group)
            fit = fit_ppml(support, group, model_id=f"city_type_M1_{scenario}_{group}")
            if scenario == "original":
                original_supports[group] = support
            terms = _group_estimate_rows(
                fit,
                support,
                group,
                scenario=scenario,
                sample="positive",
                support_info=support_info,
                output=estimates,
            )
            metadata = _fit_metadata(fit, support, support_info)
            tests.append(
                {
                    "scenario": scenario,
                    "sample": "positive",
                    "row_type": "overall_wald",
                    "group_variable": group,
                    **_wald(fit, terms),
                    **metadata,
                }
            )
            high, low = PAIR_CONTRASTS[group]
            contrast = _contrast(fit, f"beta[{group}={high}]", f"beta[{group}={low}]")
            estimate = contrast.get("estimate", np.nan)
            contrasts[(scenario, group)] = float(estimate) if np.isfinite(estimate) else np.nan
            tests.append(
                {
                    "scenario": scenario,
                    "sample": "positive",
                    "row_type": "prespecified_contrast",
                    "group_variable": group,
                    "contrast": f"{high} minus {low}",
                    **contrast,
                    **metadata,
                }
            )

    _apply_holm(tests)
    for group in PRIMARY_GROUPS:
        original = contrasts.get(("original", group), np.nan)
        original_sign = int(np.sign(original)) if np.isfinite(original) else 0
        group_rows: list[dict[str, object]] = []
        for scenario in SCENARIOS:
            value = contrasts.get((scenario, group), np.nan)
            sign = int(np.sign(value)) if np.isfinite(value) else 0
            group_rows.append(
                {
                    "group_variable": group,
                    "series": scenario,
                    "contrast_estimate": value,
                    "sign": sign,
                    "matches_original": bool(sign == original_sign and original_sign != 0),
                    "reference": "original prespecified contrast",
                }
            )
        consistent_count = int(sum(bool(row["matches_original"]) for row in group_rows))
        for row in group_rows:
            row["consistent_count"] = consistent_count
            directions.append(row)

    pooled_support = load_annual_support("original", attrs, panel=panel)
    pooled_fit = fit_ppml(pooled_support, None, model_id="city_type_pooled_original")
    pooled = pd.DataFrame(
        [
            {
                "scenario": "original",
                "sample": "positive",
                "model": "pooled",
                **_coef(pooled_fit, "beta[pooled]"),
                **_fit_metadata(pooled_fit, pooled_support, {}),
            }
        ]
    )

    m2_support, m2_info = _support_for_m2(pooled_support)
    m2_fit = fit_ppml(m2_support, "M2", additive=True, model_id="city_type_M2_original")
    m2_rows: list[dict[str, object]] = []
    m2_metadata = _fit_metadata(m2_fit, m2_support, m2_info)
    for term in m2_fit.get("main_terms", []):
        term = str(term)
        zero_test = _linear_combination(m2_fit, {term: 1.0})
        m2_rows.append(
            {
                "row_type": "parameter",
                "term": term,
                "group_variable": "M2",
                "group": "reference" if term == "beta[reference:common]" else term.split("=", 1)[-1].rstrip("]"),
                "interpretation": "reference slope" if term.startswith("beta[") else "additive slope increment",
                **_coef(m2_fit, term),
                "p_value_zero": zero_test.get("p_value", np.nan),
                **m2_metadata,
            }
        )
    common = "beta[reference:common]"
    for group in M2_GROUPS:
        reference = M2_REFERENCE[group]
        for level in GROUP_LEVELS[group]:
            if level == reference:
                continue
            term = f"delta[{group}={level}]"
            profile = _linear_combination(m2_fit, {common: 1.0, term: 1.0})
            m2_rows.append(
                {
                    "row_type": "reference_profile_slope",
                    "term": term,
                    "group_variable": group,
                    "group": level,
                    "reference_level": reference,
                    "interpretation": "category slope with every other dimension at reference",
                    "beta": profile.get("estimate", np.nan),
                    "se": profile.get("se", np.nan),
                    "ci_low": profile.get("ci_low", np.nan),
                    "ci_high": profile.get("ci_high", np.nan),
                    "p_value_zero": profile.get("p_value", np.nan),
                    "status": profile.get("status", "not_identified"),
                    **m2_metadata,
                }
            )
    return {
        "estimates": pd.DataFrame(estimates),
        "tests": pd.DataFrame(tests),
        "m2": pd.DataFrame(m2_rows),
        "directions": pd.DataFrame(directions),
        "pooled": pooled,
        "original_supports": original_supports,
        "pooled_support": pooled_support,
    }


def _cutpoint_diagnostics(
    attrs: pd.DataFrame,
    reference_support: pd.DataFrame,
    initial_cutpoints: Mapping[str, tuple[float, float]],
) -> pd.DataFrame:
    """Validate demographic labels and report the exact reference cut points."""

    keys = reference_support["city_key"].drop_duplicates().tolist()
    lookup = attrs.set_index("city_key").reindex(keys)
    specifications = (
        ("population_2020", ("G3", "population_tercile"), PUBLISHED_CUTS["population_2020"]),
        ("gdp_pc_2019", ("gdp_pc_tercile",), PUBLISHED_CUTS["gdp_pc_2019"]),
        ("initial_scale_value", ("initial_scale",), initial_cutpoints.get("initial_scale_value", (np.nan, np.nan))),
    )
    rows: list[dict[str, object]] = []
    for variable, label_columns, published in specifications:
        values = _num(lookup[variable])
        cut1, cut2 = _linear_tercile_cutpoints(values)
        expected = _tercile_labels(values, cut1, cut2)
        label_match_count = 0
        label_mismatch_count = 0
        checked = 0
        for label_column in label_columns:
            declared = _category(lookup[label_column])
            mask = expected.notna() & declared.notna()
            checked += int(mask.sum())
            matched = declared.loc[mask].astype(str).eq(expected.loc[mask].astype(str))
            label_match_count += int(matched.sum())
            label_mismatch_count += int((~matched).sum())
        published_cut1, published_cut2 = published
        published_ok = bool(
            (not np.isfinite(published_cut1) and not np.isfinite(published_cut2))
            or (np.isclose(cut1, published_cut1, rtol=0.0, atol=1e-9) and np.isclose(cut2, published_cut2, rtol=0.0, atol=1e-9))
        )
        rows.append(
            {
                "variable": variable,
                "label_columns": ";".join(label_columns),
                "reference_sample": "annual_positive_original",
                "reference_cities": int(len(keys)),
                "reference_nonmissing": int(values.notna().sum()),
                "calculated_cut1": cut1,
                "calculated_cut2": cut2,
                "published_cut1": published_cut1,
                "published_cut2": published_cut2,
                "cutpoints_match_published": published_ok,
                "label_values_checked": checked,
                "label_match_count": label_match_count,
                "label_mismatch_count": label_mismatch_count,
                "labels_match_calculated_cutpoints": bool(checked > 0 and label_mismatch_count == 0),
            }
        )
    return pd.DataFrame(rows)


def _require_cutpoint_validation(diagnostics: pd.DataFrame) -> None:
    """Check demographic labels and cut points against the published definitions."""

    required = diagnostics.loc[
        diagnostics["variable"].isin(["population_2020", "gdp_pc_2019"])
    ].copy()
    if len(required) != 2:
        raise ValueError("Incomplete demographic cut point diagnostics")
    invalid = required.loc[
        ~required["cutpoints_match_published"].astype(bool)
        | ~required["labels_match_calculated_cutpoints"].astype(bool),
        "variable",
    ].tolist()
    if invalid:
        raise ValueError(
            "City-type cut point or label mismatch for: " + ", ".join(map(str, invalid))
        )


def _fit_population_gdp_sensitivity(reference_support: pd.DataFrame) -> pd.DataFrame:
    """Fit sensitivity models grouped by population and GDP per capita.

    These models are deliberately excluded from the three-family Holm
    correction; the output labels them as sensitivity analyses.
    """

    rows: list[dict[str, object]] = []
    for group in ("population_tercile", "gdp_pc_tercile"):
        support, support_info = _support_for_group(reference_support, group)
        fit = fit_ppml(support, group, model_id=f"city_type_sensitivity_{group}")
        metadata = _fit_metadata(fit, support, support_info)
        terms = _group_estimate_rows(
            fit,
            support,
            group,
            scenario="original",
            sample="positive",
            support_info=support_info,
            output=rows,
        )
        for row in rows[-len(terms):] if terms else []:
            row["analysis_role"] = "sensitivity"
            row["row_type"] = "group_estimate"
            row["holm_family"] = "excluded"
        rows.append(
            {
                "analysis_role": "sensitivity",
                "row_type": "overall_wald",
                "holm_family": "excluded",
                "scenario": "original",
                "sample": "positive",
                "group_variable": group,
                **_wald(fit, terms),
                **metadata,
            }
        )
        high, low = PAIR_CONTRASTS[group]
        rows.append(
            {
                "analysis_role": "sensitivity",
                "row_type": "prespecified_contrast",
                "holm_family": "excluded",
                "scenario": "original",
                "sample": "positive",
                "group_variable": group,
                "contrast": f"{high} minus {low}",
                **_contrast(fit, f"beta[{group}={high}]", f"beta[{group}={low}]"),
                **metadata,
            }
        )
    return pd.DataFrame(rows)


def _fit_annual_robustness(attrs: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct the annual zero/year/FE sensitivity models."""

    rows: list[dict[str, object]] = []
    specifications = (
        ("with_zeros", "with_zeros", None, False),
        ("drop_2022", "positive", 2022, False),
        ("province_year", "positive", None, True),
    )
    for specification, sample, exclude_year, province_year in specifications:
        source = load_annual_support(
            "original", attrs, sample=sample, exclude_year=exclude_year, panel=panel
        )
        for group in PRIMARY_GROUPS:
            support, support_info = _support_for_group(source, group, province_year=province_year)
            fit = fit_ppml(
                support,
                group,
                province_year=province_year,
                model_id=f"city_type_robustness_{specification}_{group}",
            )
            terms = _group_estimate_rows(
                fit,
                support,
                group,
                scenario="original",
                sample=sample,
                support_info=support_info,
                output=rows,
            )
            for row in rows[-len(terms):] if terms else []:
                row["specification"] = specification
                row["row_type"] = "group_estimate"
                row["province_year"] = province_year
            metadata = _fit_metadata(fit, support, support_info)
            rows.append(
                {
                    "specification": specification,
                    "province_year": province_year,
                    "scenario": "original",
                    "sample": sample,
                    "row_type": "overall_wald",
                    "group_variable": group,
                    **_wald(fit, terms),
                    **metadata,
                }
            )
            high, low = PAIR_CONTRASTS[group]
            rows.append(
                {
                    "specification": specification,
                    "province_year": province_year,
                    "scenario": "original",
                    "sample": sample,
                    "row_type": "prespecified_contrast",
                    "group_variable": group,
                    "contrast": f"{high} minus {low}",
                    **_contrast(fit, f"beta[{group}={high}]", f"beta[{group}={low}]"),
                    **metadata,
                }
            )
    return pd.DataFrame(rows)


def _build_figure_data(
    estimates: pd.DataFrame,
    tests: pd.DataFrame,
    directions: pd.DataFrame,
    pooled: pd.DataFrame,
    original_supports: Mapping[str, pd.DataFrame],
    cutpoints: pd.DataFrame,
) -> pd.DataFrame:
    """Build calculated Figure 7 data using subgroup-specific modeled support."""

    diagnostics = cutpoints.set_index("variable")
    population = diagnostics.loc["population_2020"]
    gdp = diagnostics.loc["gdp_pc_2019"]
    validation = bool(population["labels_match_calculated_cutpoints"]) and bool(
        population["cutpoints_match_published"]
    )
    common_meta = {
        "figure_source": "calculated_default_city_type",
        "model_sample": "positive",
        "population_cut1": population["calculated_cut1"],
        "population_cut2": population["calculated_cut2"],
        "gdp_cut1": gdp["calculated_cut1"],
        "gdp_cut2": gdp["calculated_cut2"],
        "population_cutpoint_label_validated": validation,
        "population_cutpoint_reference_cities": int(population["reference_cities"]),
    }
    rows: list[dict[str, object]] = []
    pooled_row = pooled.iloc[0]
    rows.append(
        {
            "block": "All cities",
            "label": "Pooled",
            "group_variable": "pooled",
            "group_level": "pooled",
            "n": int(pooled_row["cities"]),
            "city_years": int(pooled_row["n"]),
            "beta": pooled_row["beta"],
            "lo": pooled_row["ci_low"],
            "hi": pooled_row["ci_high"],
            "pooled": True,
            "holm": np.nan,
            "agree": np.nan,
            **common_meta,
        }
    )
    labels = {
        "G1": ("City tier", (("Central", "central"), ("Other", "other"))),
        "G2": ("Region", (("North", "north"), ("South", "south"))),
        "G3": ("Population tercile", (("Lowest", "low"), ("Middle", "middle"), ("Highest", "high"))),
    }
    for group, (block, items) in labels.items():
        support = original_supports[group]
        test = tests.loc[
            (tests["scenario"] == "original")
            & (tests["row_type"] == "overall_wald")
            & (tests["group_variable"] == group)
        ].iloc[0]
        matching_directions = directions.loc[directions["group_variable"].eq(group), "consistent_count"]
        agreement = int(matching_directions.iloc[0]) if len(matching_directions) else 0
        for label, level in items:
            estimate = estimates.loc[
                (estimates["scenario"] == "original")
                & (estimates["group_variable"] == group)
                & (estimates["group"] == level)
            ].iloc[0]
            subgroup = support.loc[_category(support[group]).eq(level)]
            rows.append(
                {
                    "block": block,
                    "label": label,
                    "group_variable": group,
                    "group_level": level,
                    "n": int(subgroup["city_key"].nunique()),
                    "city_years": int(len(subgroup)),
                    "beta": estimate["beta"],
                    "lo": estimate["ci_low"],
                    "hi": estimate["ci_high"],
                    "pooled": False,
                    "holm": test.get("p_holm", np.nan),
                    "agree": agreement,
                    **common_meta,
                }
            )
    return pd.DataFrame(rows)


def render_figure(figdata: pd.DataFrame, *, output: Path | None = None) -> Path:
    if plt is None:
        raise RuntimeError("matplotlib is required to render Figure 7")
    fig, ax = plt.subplots(figsize=(5.0, 3.2))
    blue, grey, dark = "#2a78d6", "#9a9a9a", "#333333"
    y, ticks, labels = 0, [], []
    for block, group in figdata.groupby("block", sort=False):
        ax.annotate(block, xy=(0, -y), xycoords=("axes fraction", "data"), xytext=(-4, 0), textcoords="offset points", ha="right", va="center", fontsize=8, style="italic", color=dark)
        if not bool(group.pooled.iloc[0]):
            ax.annotate(f"Holm p = {group.holm.iloc[0]:.2f}, {int(group.agree.iloc[0])} of 5 series agree", xy=(1, -y), xycoords=("axes fraction", "data"), ha="right", va="center", fontsize=8, color="#555555")
        y += 1
        for _, row in group.iterrows():
            color = blue if bool(row.pooled) else dark
            ax.plot([row.lo, row.hi], [-y, -y], color=color, lw=1.5 if bool(row.pooled) else 1.0, solid_capstyle="butt")
            ax.plot(row.beta, -y, "o", color=color, ms=4.5 if bool(row.pooled) else 3.8)
            ticks.append(-y)
            labels.append(f"{row.label} ({int(row.n)})")
            y += 1
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.axvline(1, color=grey, lw=0.8, ls="--")
    ax.set_xlim(-0.1, 1.35)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0, 1.25])
    ax.set_xlabel("Elasticity of activity to facilities (95% CI)")
    title = f"{int(figdata.iloc[0]['n'])} cities"
    if "city_years" in figdata and pd.notna(figdata.iloc[0]["city_years"]):
        title += f", {int(figdata.iloc[0]['city_years'])} city-years"
    ax.set_title(title, loc="left", fontsize=9)
    ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    out = ROOT / "output" / "fig07.png" if output is None else output
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def render_html(title: str, image_name: str, data_href: str, path: Path) -> None:
    """Write a small self-contained landing page for the generated figure."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "<!doctype html><html lang='en'><meta charset='utf-8'>"
        f"<title>{title}</title><h1>{title}</h1>"
        f"<p><img src='{image_name}' alt='{title}'></p>"
        f"<p>Aggregate figure data: <a href='{data_href}'>{data_href}</a>.</p>"
        "</html>",
        encoding="utf-8",
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="draw Figure 7 from its supplied data",
    )
    args = parser.parse_args(argv)

    if args.figures_only:
        # This branch deliberately reads only the accepted Figure 7 aggregate
        # source; it does not load the analysis inputs, estimate models, or render
        # supplementary tables.
        fig_path = FIGURE_DIR / "figure_data.csv"
        if not fig_path.is_file():
            raise FileNotFoundError(fig_path)
        figdata = read_csv(fig_path)
        fig = render_figure(figdata)
        render_html(
            "Figure 7 — City-type elasticities",
            "fig07.png",
            "../data/figures/fig07/figure_data.csv",
            ROOT / "output" / "fig07.html",
        )
        print(
            json.dumps(
                {
                    "mode": "supplied-figure-only",
                    "figure": str(fig.relative_to(ROOT)),
                    "rows": len(figdata),
                    "source": str(fig_path.relative_to(ROOT)),
                },
                ensure_ascii=False,
            )
        )
        return

    # The default analysis uses only the two public analytical inputs.
    # The subsequent table renderer merely formats supplied supplementary tables.
    panel = load_annual_panel()
    base_attributes = load_city_attributes()
    attributes, initial_cutpoints, reference_support = derive_city_type_attributes(base_attributes, panel)
    cutpoints = _cutpoint_diagnostics(attributes, reference_support, initial_cutpoints)
    _require_cutpoint_validation(cutpoints)
    fitted = _fit_outputs(attributes, panel)
    population_gdp = _fit_population_gdp_sensitivity(fitted["pooled_support"])
    robustness = _fit_annual_robustness(attributes, panel)
    figure_data = _build_figure_data(
        fitted["estimates"],
        fitted["tests"],
        fitted["directions"],
        fitted["pooled"],
        fitted["original_supports"],
        cutpoints,
    )

    artifacts = {
        "city_type_M1_estimates.csv": _write_output_csv(fitted["estimates"], "city_type_M1_estimates.csv"),
        "city_type_M1_tests.csv": _write_output_csv(fitted["tests"], "city_type_M1_tests.csv"),
        "city_type_M2_estimates.csv": _write_output_csv(fitted["m2"], "city_type_M2_estimates.csv"),
        "city_type_direction_check.csv": _write_output_csv(fitted["directions"], "city_type_direction_check.csv"),
        "city_type_pooled_reproduction.csv": _write_output_csv(fitted["pooled"], "city_type_pooled_reproduction.csv"),
        "city_type_robustness_annual.csv": _write_output_csv(robustness, "city_type_robustness_annual.csv"),
        "city_type_population_gdp_sensitivity.csv": _write_output_csv(
            population_gdp, "city_type_population_gdp_sensitivity.csv"
        ),
        "city_type_cutpoint_diagnostics.csv": _write_output_csv(cutpoints, "city_type_cutpoint_diagnostics.csv"),
        "city_type_figure_data_calculated.csv": _write_output_csv(
            figure_data, "city_type_figure_data_calculated.csv"
        ),
    }
    calculated_figure = render_figure(figure_data)
    render_html(
        "Figure 7 — City-type elasticities",
        calculated_figure.name,
        "city_types/city_type_figure_data_calculated.csv",
        ROOT / "output" / "fig07.html",
    )
    render_tables("tableS20", "tableS21", "tableS22", "tableS23")
    manifest = {
        "mode": "default_city_type_reconstruction",
        "inputs": {
            "data/city_attributes.csv": _md5(DATA / "city_attributes.csv"),
            "data/annual_panel.csv": _md5(DATA / "annual_panel.csv"),
        },
        "models": {
            "M1_grouped_fits": len(SCENARIOS) * len(PRIMARY_GROUPS),
            "pooled_fits": 1,
            "M2_fits": 1,
            "population_GDP_sensitivity_groupings": 2,
            "annual_robustness_specifications": 3,
        },
        "calculation_artifacts": {
            name: {"path": str(path.relative_to(ROOT)), "md5": _md5(path)}
            for name, path in artifacts.items()
        },
        "calculated_figure": str(calculated_figure.relative_to(ROOT)),
        "tables_rendered": ["tableS20", "tableS21", "tableS22", "tableS23"],
    }
    manifest_path = _write_output_json(manifest, "city_type_manifest.json")
    print(
        json.dumps(
            {
                "mode": "default_city_type_reconstruction",
                "figure": str(calculated_figure.relative_to(ROOT)),
                "calculation_directory": str(RESULTS.relative_to(ROOT)),
                "manifest": str(manifest_path.relative_to(ROOT)),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
