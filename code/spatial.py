"""Recompute published spatial results from the supplied panels.

The script intentionally keeps all row-level fitting support in memory.  It
renders only aggregate spatial result tables under ``output/spatial`` and
the pre-specified supplementary tables through ``common``.  The
implementation follows the pre-specified definitions: 200-km inverse-distance
and dynamic nearest-five row-standardised weights, 999 global Moran
permutations, conditional LISA permutations, annual/quarterly SLX PPML, and
uniform-kernel Conley inference for the annual baseline.

Run from the repository root with::

    python code/spatial.py

``--figures-only`` keeps the estimation entry point available while rendering
the pre-specified S28--S30 tables without reading or refitting any model.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from pyproj import Geod
from scipy import stats

try:
    import common
    from _models import fe_design, fit_ppml
except ImportError:  # pragma: no cover - supports importing as code.spatial
    from . import common
    from ._models import fe_design, fit_ppml


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "output"
RESULTS = OUTPUT / "spatial"
WEATHER = (
    "weather_hdd18_degree_days",
    "weather_cdd24_degree_days",
    "weather_precipitation_sum_mm",
    "weather_wind_speed_mean_ms",
    "weather_relative_humidity_mean_pct",
)
SEED = 20261203
N_PERMUTATIONS = 999
GEOD = Geod(ellps="WGS84")


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="utf-8", low_memory=False)


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _finite(series: pd.Series) -> pd.Series:
    values = _numeric(series)
    return values.notna() & np.isfinite(values.to_numpy(float))


def _code(value: object) -> str:
    text = "" if value is None else str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text


def _write(frame: pd.DataFrame, path: Path) -> None:
    output_root = OUTPUT.resolve()
    try:
        path.resolve().relative_to(output_root)
    except ValueError as exc:
        raise ValueError(f"spatial results must be written inside the repository output directory: {output_root}") from exc
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig", lineterminator="\n", float_format="%.15g")


def _render_tables(*names: str) -> None:
    """Render pre-specified tables through common at the repository root."""

    old = {name: getattr(common, name) for name in ("ROOT", "DATA", "FIGURES", "TABLES", "OUTPUT")}
    try:
        common.ROOT = ROOT
        common.DATA = DATA
        common.FIGURES = common.DATA / "figures"
        common.TABLES = common.DATA / "tables"
        common.OUTPUT = OUTPUT
        common.render_tables(*names)
    finally:
        for name, value in old.items():
            setattr(common, name, value)


def _require(frame: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise KeyError(f"{label} is missing columns: {missing}")


def _load_annual(path: Path) -> pd.DataFrame:
    frame = _read_csv(path)
    _require(frame, ("city_key", "year", "Q", "E", "W"), "annual panel")
    frame = frame.copy()
    frame["city_key"] = frame["city_key"].astype(str)
    frame["year"] = _numeric(frame["year"]).astype("Int64")
    for col in ("Q", "E", "W"):
        frame[col] = _numeric(frame[col])
    # The pre-specified annual estimator recomputes N from E/W.
    frame["N"] = np.divide(frame["E"], frame["W"], out=np.full(len(frame), np.nan), where=frame["W"].to_numpy(float) != 0)
    frame["lnN"] = np.where((frame["N"] > 0) & _finite(frame["N"]), np.log(frame["N"]), np.nan)
    if frame.duplicated(["city_key", "year"]).any():
        raise ValueError("annual panel is not unique on city_key-year")
    return frame


def _load_quarterly(path: Path) -> pd.DataFrame:
    frame = _read_csv(path)
    _require(
        frame,
        ("city_key", "year", "quarter_num", "quarter_period_ordinal", "quarter", "Q", "E", "W"),
        "quarterly panel",
    )
    frame = frame.copy()
    frame["city_key"] = frame["city_key"].astype(str)
    frame["year"] = _numeric(frame["year"]).astype("Int64")
    frame["quarter_num"] = _numeric(frame["quarter_num"]).astype("Int64")
    frame["quarter_period_ordinal"] = _numeric(frame["quarter_period_ordinal"]).astype("Int64")
    for col in ("Q", "E", "W"):
        frame[col] = _numeric(frame[col])
    frame["N"] = np.divide(frame["E"], frame["W"], out=np.full(len(frame), np.nan), where=frame["W"].to_numpy(float) != 0)
    frame["lnN"] = np.where((frame["N"] > 0) & _finite(frame["N"]), np.log(frame["N"]), np.nan)
    if frame.duplicated(["city_key", "quarter_period_ordinal"]).any():
        raise ValueError("quarterly panel is not unique on city_key-quarter_period_ordinal")
    return frame


def _load_attributes() -> pd.DataFrame:
    path = DATA / "city_attributes.csv"
    if not path.is_file():
        raise FileNotFoundError(f"supplied city attributes not found: {path}")
    attrs = _read_csv(path)
    _require(
        attrs,
        ("city_key", "city", "province", "admin_code", "centroid_lon", "centroid_lat"),
        "supplied city attributes",
    )
    attrs = attrs.copy()
    attrs["city_key"] = attrs["city_key"].astype(str)
    if attrs.duplicated("city_key").any():
        raise ValueError("city attributes must have unique city_key")
    attrs["admin_code"] = attrs["admin_code"].map(_code)
    return attrs


def _load_centroids(attrs: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Load only the supplied centroid_lon/centroid_lat fields."""

    centroids: dict[str, tuple[float, float]] = {}
    for row in attrs.itertuples(index=False):
        if pd.isna(row.centroid_lon) and pd.isna(row.centroid_lat):
            continue
        try:
            lon, lat = float(row.centroid_lon), float(row.centroid_lat)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid centroid for {row.city_key}") from exc
        if not np.isfinite([lon, lat]).all() or not (-180 <= lon <= 180 and -90 <= lat <= 90):
            raise ValueError(f"Invalid centroid for {row.city_key}")
        centroids[str(row.city_key)] = (lon, lat)
    return centroids


def _admin_map(attrs: pd.DataFrame) -> dict[str, str]:
    return {str(row.city_key): _code(row.admin_code) for row in attrs.itertuples(index=False)}


def _city_sort(key: str, admin: Mapping[str, str]) -> tuple[int, int | str]:
    value = _code(admin.get(key, ""))
    return (0, int(value)) if value.isdigit() else (1, f"{value}|{key}")


def _distance(a: str, b: str, centroids: Mapping[str, tuple[float, float]]) -> float:
    if a == b:
        raise ValueError("self distance requested")
    if a not in centroids or b not in centroids:
        raise KeyError(f"missing centroid for {a!r} or {b!r}")
    _, _, meters = GEOD.inv(*centroids[a], *centroids[b])
    value = abs(float(meters)) / 1000.0
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"invalid centroid distance {a!r}, {b!r}: {value}")
    return value


def _edges(nodes: Sequence[str], centroids: Mapping[str, tuple[float, float]], mode: str) -> tuple[np.ndarray, list[dict[str, object]]]:
    ordered = list(nodes)
    index = {key: i for i, key in enumerate(ordered)}
    weights = np.zeros((len(ordered), len(ordered)), dtype=float)
    rows: list[dict[str, object]] = []
    for src in ordered:
        values = []
        for dst in ordered:
            if dst == src:
                continue
            d = _distance(src, dst, centroids)
            if mode == "moran200" and d > 200.0:
                continue
            values.append((dst, d))
        values.sort(key=lambda x: (x[1], x[0]))
        if mode == "knn5":
            values = values[:5]
        if mode == "moran200" and values:
            raw = np.asarray([1.0 / d for _, d in values], dtype=float)
            ww = raw / raw.sum()
        else:
            ww = np.full(len(values), 1.0 / len(values)) if values else np.array([], dtype=float)
        for (dst, d), w in zip(values, ww):
            weights[index[src], index[dst]] = float(w)
            rows.append({"city_i": src, "city_j": dst, "distance_km": d, "w_rowstd": float(w)})
    return weights, rows


def _moran(values: np.ndarray, weights: np.ndarray) -> float:
    centered = values - values.mean()
    den = float(centered @ centered)
    s0 = float(weights.sum())
    return float((len(values) / s0) * (centered @ weights @ centered) / den) if den > 0 and s0 > 0 else float("nan")


def _local(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    centered = values - values.mean()
    m2 = float(centered @ centered) / len(values)
    return centered * (weights @ centered) / m2 if m2 > 0 else np.full(len(values), np.nan)


def _quadrant(deviation: float, lag: float) -> str:
    if deviation > 0 and lag > 0:
        return "high-high"
    if deviation < 0 and lag < 0:
        return "low-low"
    if deviation > 0 and lag < 0:
        return "high-low"
    if deviation < 0 and lag > 0:
        return "low-high"
    return "zero_or_boundary"


def _load_i3() -> tuple[dict[str, float], dict[str, str]]:
    path = DATA / "figures" / "fig10" / "cities.csv"
    if not path.is_file():
        raise FileNotFoundError(f"supplied Figure 10 I3 city table not found: {path}")
    frame = _read_csv(path)
    _require(frame, ("city_key", "I3"), "I3 city table")
    frame["city_key"] = frame["city_key"].astype(str)
    frame["I3"] = _numeric(frame["I3"])
    frame = frame.loc[frame["I3"].notna() & np.isfinite(frame["I3"].to_numpy(float))].copy()
    if frame.duplicated("city_key").any():
        raise ValueError("I3 city table has duplicate city_key")
    names = {str(row.city_key): str(row.city) for row in frame.itertuples(index=False)} if "city" in frame else {}
    return frame.set_index("city_key")["I3"].astype(float).to_dict(), names


def _dln_i(annual: pd.DataFrame) -> tuple[dict[str, float], dict[str, str]]:
    work = annual.loc[annual["year"].isin([2022, 2023]) & (annual["Q"] > 0) & (annual["E"] > 0)].copy()
    work["intensity"] = work["Q"] / work["E"]
    piv = work.pivot(index="city_key", columns="year", values="intensity").dropna(subset=[2022, 2023])
    values = np.log(piv[2023]) - np.log(piv[2022])
    names = annual.drop_duplicates("city_key").set_index("city_key").get("city", pd.Series(dtype=str)).astype(str).to_dict()
    return values.astype(float).to_dict(), names


def _run_moran(annual: pd.DataFrame, attrs: pd.DataFrame, centroids: Mapping[str, tuple[float, float]]) -> dict[str, pd.DataFrame]:
    dln, dln_names = _dln_i(annual)
    i3, i3_names = _load_i3()
    objects = {"dlnI": dln, "I3": i3}
    names = {"dlnI": dln_names | i3_names, "I3": i3_names | dln_names}
    rng = np.random.default_rng(SEED)
    summary_rows, moran_rows, perm_rows, lisa_rows = [], [], [], []
    for object_id in ("dlnI", "I3"):
        value_map = objects[object_id]
        nodes = sorted(value_map, key=lambda key: _city_sort(key, _admin_map(attrs)))
        located = [key for key in nodes if key in centroids]
        if len(located) != len(nodes):
            missing = sorted(set(nodes).difference(located))
            raise RuntimeError(f"{object_id} lacks centroids for {missing[:5]}")
        for weight_id, mode in (("moran200", "moran200"), ("knn5", "knn5")):
            weights_all, edge_rows = _edges(located, centroids, mode)
            degree = (weights_all > 0).sum(axis=1)
            used = [key for key, degree_i in zip(located, degree) if degree_i > 0]
            used_index = [located.index(key) for key in used]
            weights = weights_all[np.ix_(used_index, used_index)]
            values = np.asarray([value_map[key] for key in used], dtype=float)
            observed = _moran(values, weights)
            expected = -1.0 / (len(used) - 1)
            perms = []
            for permutation in range(1, N_PERMUTATIONS + 1):
                iv = _moran(rng.permutation(values), weights)
                perms.append(iv)
                perm_rows.append({"object": object_id, "weight": weight_id, "permutation": permutation, "I_perm": iv, "expected_I": expected, "n_used": len(used), "seed": SEED})
            perm_arr = np.asarray(perms, dtype=float)
            pval = (1.0 + np.sum(np.abs(perm_arr - expected) >= abs(observed - expected))) / (N_PERMUTATIONS + 1.0)
            pmean, psd = float(perm_arr.mean()), float(perm_arr.std(ddof=1))
            moran_rows.append({"object": object_id, "weight": weight_id, "n_input": len(nodes), "n_isolates": int(np.sum(degree == 0)), "n_used": len(used), "directed_edges": len(edge_rows), "I": observed, "expected_I": expected, "perm_mean": pmean, "perm_sd": psd, "z": (observed - pmean) / psd if psd > 0 else np.nan, "pseudo_p": pval, "n_permutations": N_PERMUTATIONS, "seed": SEED, "sign": "positive" if observed > 0 else ("negative" if observed < 0 else "zero"), "p_formula": "(1 + count(abs(I_perm-expected_I) >= abs(I-expected_I))) / (999+1)", "z_formula": "(I - permutation_mean) / permutation_SD"})
            summary_rows.append({"object": object_id, "weight": weight_id, "n_input": len(nodes), "n_located": len(located), "n_location_missing": len(nodes) - len(located), "n_isolates": int(np.sum(degree == 0)), "n_used": len(used), "directed_edges": len(edge_rows), "distance_rule": "distance <= 200 km; inverse distance; row standardised" if mode == "moran200" else "five nearest result cities; equal weight; row standardised", "row_standardised": 1, "self_edges": 0})
            local_obs = _local(values, weights)
            centered = values - values.mean()
            m2 = float(centered @ centered) / len(values)
            used_index_map = {key: i for i, key in enumerate(used)}
            for city in nodes:
                if city not in used_index_map:
                    lisa_rows.append({"object": object_id, "weight": weight_id, "city_key": city, "city": names[object_id].get(city, city), "included": 0, "status": "no_neighbour", "n_neighbours": 0, "value": value_map[city], "local_I": np.nan, "spatial_lag": np.nan, "pseudo_p": np.nan, "quadrant": "", "n_permutations": N_PERMUTATIONS, "seed": SEED, "p_formula": "conditional absolute local-I; +1 correction"})
                    continue
                idx = used_index_map[city]
                others = np.asarray([j for j in range(len(used)) if j != idx], dtype=int)
                perm_local = []
                for _ in range(N_PERMUTATIONS):
                    shuffled = rng.permutation(values[others])
                    perm_values = values.copy()
                    perm_values[others] = shuffled
                    lag_p = float(weights[idx] @ (perm_values - values.mean()))
                    perm_local.append((values[idx] - values.mean()) * lag_p / m2)
                perm_local = np.asarray(perm_local)
                lag = float(weights[idx] @ centered)
                obs_local = float(local_obs[idx])
                local_p = (1.0 + np.sum(np.abs(perm_local) >= abs(obs_local))) / (N_PERMUTATIONS + 1.0)
                lisa_rows.append({"object": object_id, "weight": weight_id, "city_key": city, "city": names[object_id].get(city, city), "included": 1, "status": "used", "n_neighbours": int(np.count_nonzero(weights[idx])), "value": value_map[city], "local_I": obs_local, "spatial_lag": lag, "pseudo_p": local_p, "quadrant": _quadrant(float(values[idx] - values.mean()), lag), "n_permutations": N_PERMUTATIONS, "seed": SEED, "p_formula": "(1 + count(abs(I_i_perm) >= abs(I_i))) / (999+1)"})
            # The edge list is deliberately not published.  It is rebuilt on
            # every run from the released centroids.
    return {"weights_summary": pd.DataFrame(summary_rows), "moran": pd.DataFrame(moran_rows), "moran_permutations": pd.DataFrame(perm_rows), "lisa": pd.DataFrame(lisa_rows)}


def _annual_support(annual: pd.DataFrame) -> pd.DataFrame:
    data = annual.copy()
    weather_ok = np.isfinite(data[list(WEATHER)].to_numpy(float)).all(axis=1) if set(WEATHER).issubset(data.columns) else np.zeros(len(data), dtype=bool)
    candidate = (data["Q"] >= 0) & (data["E"] > 0) & (data["W"] > 0) & (data["N"] > 0) & weather_ok
    positive = data.loc[candidate & (data["Q"] > 0)].copy()
    counts = positive.groupby("city_key").size()
    singleton = set(counts.index[counts.eq(1)].astype(str))
    positive = positive.loc[~positive["city_key"].astype(str).isin(singleton)].copy()
    positive["lnW"] = np.log(positive["W"])
    positive = positive.sort_values(["city_key", "year"], kind="stable").reset_index(drop=True)
    if len(positive) == 0:
        raise RuntimeError("annual spatial support is empty")
    return positive


def _quarter_support(quarterly: pd.DataFrame) -> pd.DataFrame:
    data = quarterly.sort_values(["city_key", "quarter_period_ordinal"], kind="stable").copy()
    by_key = data.set_index(["city_key", "quarter_period_ordinal"])["N"]
    candidate = []
    for row in data.itertuples(index=False):
        if int(row.year) < 2017 or not (np.isfinite(row.Q) and row.Q >= 0 and np.isfinite(row.E) and row.E > 0 and np.isfinite(row.W) and row.W > 0 and np.isfinite(row.N) and row.N > 0):
            candidate.append(False)
            continue
        candidate.append(all(np.isfinite(by_key.get((row.city_key, int(row.quarter_period_ordinal) - lag), np.nan)) and by_key.get((row.city_key, int(row.quarter_period_ordinal) - lag), np.nan) > 0 for lag in (1, 2, 3)))
    cand = data.loc[np.asarray(candidate, dtype=bool)].copy()
    city_stats = cand.groupby("city_key")["Q"].agg(["sum", "size"])
    cand = cand.loc[~cand["city_key"].isin(city_stats.index[(city_stats["sum"] == 0) | (city_stats["size"] == 1)])].copy()
    # The pre-specified quarterly support applies the city/quarter FE support
    # cleanup repeatedly after candidate and all-zero-city screening.
    while True:
        cstat = cand.groupby("city_key")["Q"].agg(["sum", "size"])
        qstat = cand.groupby("quarter_period_ordinal")["Q"].agg(["sum", "size"])
        bad_city = set(cstat.index[(cstat["sum"] == 0) | (cstat["size"] == 1)])
        bad_q = set(qstat.index[(qstat["sum"] == 0) | (qstat["size"] == 1)])
        if not bad_city and not bad_q:
            break
        old_len = len(cand)
        cand = cand.loc[~cand["city_key"].isin(bad_city) & ~cand["quarter_period_ordinal"].isin(bad_q)].copy()
        if len(cand) == old_len:
            break
    cand["lnW"] = np.log(cand["W"])
    cand = cand.sort_values(["city_key", "quarter_period_ordinal"], kind="stable").reset_index(drop=True)
    if len(cand) == 0:
        raise RuntimeError("quarterly spatial support is empty")
    return cand


def _positive_pools(panel: pd.DataFrame, frequency: str) -> dict[object, set[str]]:
    period = "year" if frequency == "annual" else "quarter_period_ordinal"
    valid = panel.loc[np.isfinite(panel["N"]) & (panel["N"] > 0)]
    return {key: set(group["city_key"].astype(str)) for key, group in valid.groupby(period, sort=False)}


def _slx_support(base: pd.DataFrame, panel: pd.DataFrame, centroids: Mapping[str, tuple[float, float]], frequency: str, mode: str) -> tuple[pd.DataFrame, dict[str, int]]:
    period = "year" if frequency == "annual" else "quarter_period_ordinal"
    pools = _positive_pools(panel, frequency)
    ln_n = {(str(row.city_key), getattr(row, period)): float(row.lnN) for row in panel.itertuples(index=False) if np.isfinite(row.lnN)}
    values, rows = [], []
    all_nodes = sorted(centroids)
    for row in base.itertuples(index=False):
        city, per = str(row.city_key), getattr(row, period)
        candidates = [(dst, _distance(city, dst, centroids)) for dst in all_nodes if dst != city and dst in pools.get(per, set())]
        candidates.sort(key=lambda x: (x[1], x[0]))
        if mode == "radius":
            candidates = [(d, dist) for d, dist in candidates if dist <= 200.0]
            if candidates:
                raw = np.asarray([1.0 / dist for _, dist in candidates])
                ww = raw / raw.sum()
            else:
                ww = np.array([])
        else:
            candidates = candidates[:5]
            ww = np.full(len(candidates), 1.0 / len(candidates)) if candidates else np.array([])
        if not candidates:
            values.append(np.nan)
        else:
            values.append(sum(ln_n.get((dst, per), np.nan) * float(w) for (dst, _), w in zip(candidates, ww)))
    frame = base.copy()
    frame["W_lnN"] = values
    frame = frame.loc[frame["W_lnN"].notna()].copy()
    counts = frame.groupby("city_key").size()
    singletons = set(counts.index[counts <= 1].astype(str))
    final = frame.loc[~frame["city_key"].astype(str).isin(singletons)].copy()
    return final.sort_values(["city_key", period], kind="stable").reset_index(drop=True), {"base_n": len(base), "base_cities": int(base.city_key.nunique()), "no_neighbor_n": int(base.__len__() - frame.__len__()), "singleton_n": int(frame.city_key.astype(str).isin(singletons).sum()), "n_obs": len(final), "n_cities": int(final.city_key.nunique())}


def _fit_slx_one(frame: pd.DataFrame, frequency: str, spatial: bool):
    regressors = ["lnN"] + ([*WEATHER, "W_lnN"] if frequency == "annual" and spatial else ["W_lnN"] if spatial else [])
    if frequency == "annual" and not spatial:
        regressors = ["lnN", *WEATHER]
    if frequency == "quarterly" and not spatial:
        regressors = ["lnN"]
    fixed = ["city_key", "year" if frequency == "annual" else "quarter_period_ordinal"]
    X, names, _ = fe_design(frame, regressors, fixed)
    return fit_ppml(frame["Q"], X, names, np.log(frame["W"].to_numpy(float)), frame["city_key"], model_id=f"{frequency}_{'slx' if spatial else 'baseline'}")


def _term(fit: Mapping, name: str) -> dict[str, float]:
    if name not in fit["names"]:
        return {"estimate": np.nan, "se": np.nan, "ci_low": np.nan, "ci_high": np.nan}
    i = fit["names"].index(name)
    return {"estimate": float(fit["beta"][i]), "se": float(fit["se"][i]), "ci_low": float(fit["ci_low"][i]), "ci_high": float(fit["ci_high"][i])}


def _run_slx(annual: pd.DataFrame, quarterly: pd.DataFrame, centroids: Mapping[str, tuple[float, float]]) -> pd.DataFrame:
    rows = []
    for frequency, panel, base in (("annual", annual, _annual_support(annual)), ("quarterly", quarterly, _quarter_support(quarterly))):
        for weight_id, mode in (("200km_inverse_distance", "radius"), ("knn5_equal", "knn")):
            final, audit = _slx_support(base, panel, centroids, frequency, mode)
            slx = _fit_slx_one(final, frequency, True)
            baseline = _fit_slx_one(final, frequency, False)
            beta, theta, bb = _term(slx, "lnN"), _term(slx, "W_lnN"), _term(baseline, "lnN")
            rows.append({"model_id": f"{frequency}_slx_{weight_id}", "frequency": frequency, "period": "year" if frequency == "annual" else "quarter_period_ordinal", "weight_id": weight_id, "weight": "200 km inverse distance" if mode == "radius" else "nearest 5 equal weight", "spatial_weight": "inverse_distance_row_standardized" if mode == "radius" else "nearest_5_equal_row_standardized", "distance_rule": "200 km" if mode == "radius" else "dynamic nearest 5", "beta": beta["estimate"], "beta_se": beta["se"], "beta_ci_low": beta["ci_low"], "beta_ci_high": beta["ci_high"], "theta": theta["estimate"], "theta_se": theta["se"], "theta_ci_low": theta["ci_low"], "theta_ci_high": theta["ci_high"], "baseline_beta_same_sample": bb["estimate"], "baseline_beta_se_same_sample": bb["se"], "baseline_beta_ci_low_same_sample": bb["ci_low"], "baseline_beta_ci_high_same_sample": bb["ci_high"], "n_obs": audit["n_obs"], "n_cities": audit["n_cities"], "clusters": slx["clusters"], "df": slx["df"], "excluded_n": audit["base_n"] - audit["n_obs"], "excluded_no_neighbor_n": audit["no_neighbor_n"], "excluded_singleton_n": audit["singleton_n"], "base_n": audit["base_n"], "base_cities": audit["base_cities"], "fit_status": slx["status"], "baseline_fit_status": baseline["status"], "baseline_reused": False, "controls": ";".join(WEATHER) if frequency == "annual" else "none_quarterly_static", "fixed_effects": "city_key + year" if frequency == "annual" else "city_key + complete_calendar_quarter", "offset": "ln W", "cluster": "city_key", "ci_critical": slx["critical_t"]})
    return pd.DataFrame(rows)


def _run_conley(annual: pd.DataFrame, centroids: Mapping[str, tuple[float, float]]) -> pd.DataFrame:
    support = _annual_support(annual)
    regressors = ["lnN", *WEATHER]
    X, names, _ = fe_design(support, regressors, ["city_key", "year"])
    fit = fit_ppml(support["Q"], X, names, np.log(support["W"].to_numpy(float)), support["city_key"], model_id="annual_baseline")
    y = support["Q"].to_numpy(float)
    mu = np.asarray(fit["mu"], dtype=float)
    H = X.T @ (mu[:, None] * X)
    bread = np.linalg.inv(H)
    scores = X * (y - mu)[:, None]
    city = support["city_key"].astype(str).to_numpy()
    years = support["year"].astype(str).to_numpy()
    idx = names.index("lnN")
    beta = float(fit["beta"][idx])
    cluster_cov = fit["covariance"]
    rows = []
    for cutoff in (200.0, 300.0):
        meat = np.zeros((X.shape[1], X.shape[1]), dtype=float)
        same_city_terms = 0
        groups = defaultdict(list)
        for i, key in enumerate(city):
            groups[key].append(i)
        for vals in groups.values():
            total = scores[np.asarray(vals)].sum(axis=0)
            meat += np.outer(total, total)
            same_city_terms += len(vals) ** 2
        cross_unordered = 0
        by_year = defaultdict(list)
        for i, year in enumerate(years):
            by_year[year].append(i)
        for vals in by_year.values():
            for left, i in enumerate(vals):
                for j in vals[left + 1 :]:
                    if city[i] == city[j]:
                        raise ValueError("duplicate city-year in annual support")
                    if _distance(city[i], city[j], centroids) <= cutoff + 1.0e-9:
                        meat += np.outer(scores[i], scores[j]) + np.outer(scores[j], scores[i])
                        cross_unordered += 1
        covariance = (bread @ meat @ bread + (bread @ meat @ bread).T) / 2.0
        variance = float(covariance[idx, idx])
        se = math.sqrt(max(variance, 0.0)) if variance >= -1.0e-10 else np.nan
        critical_normal = float(stats.norm.ppf(0.975))
        cse = float(np.sqrt(max(cluster_cov[idx, idx], 0.0)))
        rows.append({"model": "annual baseline PPML", "coefficient": "lnN", "cutoff_km": cutoff, "beta": beta, "conley_se": se, "conley_ci_low_normal": beta - critical_normal * se, "conley_ci_high_normal": beta + critical_normal * se, "city_cluster_se_cr1": cse, "city_cluster_ci_low_t": float(fit["ci_low"][idx]), "city_cluster_ci_high_t": float(fit["ci_high"][idx]), "n_obs": len(support), "n_cities": support.city_key.nunique(), "n_years": support.year.nunique(), "design_rank": fit["rank"], "design_columns": X.shape[1], "hessian_source": "recomputed_from_published_panel", "bread_source": "inverse_of_hessian_at_run_time", "hessian_condition_number": float(np.linalg.cond(H)), "kernel": "uniform", "small_sample_correction": "none for Conley; CR1 only for city-cluster comparison", "normal_critical_975": critical_normal, "city_cluster_critical_t": fit["critical_t"], "same_city_ordered_pair_terms": same_city_terms, "same_year_cross_city_unordered_pairs": cross_unordered, "same_year_cross_city_ordered_pair_terms": 2 * cross_unordered, "total_ordered_pair_terms": same_city_terms + 2 * cross_unordered, "distance_method": "published city_attributes centroid_lon/centroid_lat; WGS84 Geod ellipsoidal distance", "covariance_min_eigenvalue": float(np.linalg.eigvalsh(covariance).min()), "covariance_max_eigenvalue": float(np.linalg.eigvalsh(covariance).max()), "covariance_psd": bool(np.linalg.eigvalsh(covariance).min() >= -1.0e-8)})
    return pd.DataFrame(rows)


def _run_annual_reproduction(annual: pd.DataFrame) -> pd.DataFrame:
    support = _annual_support(annual)
    X, names, _ = fe_design(support, ["lnN", *WEATHER], ["city_key", "year"])
    fit = fit_ppml(support["Q"], X, names, np.log(support["W"].to_numpy(float)), support["city_key"], model_id="annual_baseline")
    t = _term(fit, "lnN")
    return pd.DataFrame([{"model": "annual positive-activity PPML (city and year effects with weather controls)", "frequency": "annual", "actual_beta": t["estimate"], "actual_se": t["se"], "actual_ci_low": t["ci_low"], "actual_ci_high": t["ci_high"], "actual_obs": len(support), "actual_cities": support.city_key.nunique(), "fit_status": fit["status"], "converged": fit["converged"]}])


def _inclusion(moran: pd.DataFrame, slx: pd.DataFrame) -> pd.DataFrame:
    m = moran.loc[moran["object"].eq("dlnI")]
    # The reporting rule requires both dlnI weight definitions to be strongly
    # significant and to have the same non-zero sign.  Do not turn an empty
    # or one-row subset into a pass by accident.
    msign = m.loc[m["pseudo_p"] < 0.01, "sign"].astype(str)
    moran_pass = bool(
        len(m) == 2
        and len(msign) == 2
        and msign.nunique() == 1
        and msign.iloc[0] in {"positive", "negative"}
    )
    s = slx.loc[slx["frequency"].eq("annual")]
    slx_pass = bool(len(s) and (s["theta"].abs() > 0).all() and (s["theta_ci_low"] * s["theta_ci_high"] > 0).all() and s["theta"].map(np.sign).nunique() == 1)
    return pd.DataFrame([
        {"rule": "main_dlnI_Moran", "passed": moran_pass, "criterion": "both p < 0.01 and same nonzero sign"},
        {"rule": "annual_SLX_theta", "passed": slx_pass, "criterion": "same nonzero sign; both 95% intervals exclude 0"},
        {"rule": "spatial_main_result", "passed": bool(moran_pass or slx_pass), "criterion": "Moran OR annual SLX criterion"},
    ])


def run(*, figures_only: bool = False) -> dict[str, pd.DataFrame]:
    results_dir = RESULTS
    if figures_only:
        _render_tables("tableS28", "tableS29", "tableS30")
        return {}
    annual = _load_annual(DATA / "annual_panel.csv")
    quarterly = _load_quarterly(DATA / "quarterly_panel.csv")
    attrs = _load_attributes()
    centroids = _load_centroids(attrs)
    moran = _run_moran(annual, attrs, centroids)
    slx = _run_slx(annual, quarterly, centroids)
    conley = _run_conley(annual, centroids)
    results = {
        **moran,
        "slx": slx,
        "conley": conley,
        "annual_reproduction": _run_annual_reproduction(annual),
    }
    results["lisa_isolates"] = results["lisa"].loc[results["lisa"]["status"].eq("no_neighbour")].copy()
    results["lisa_significant"] = results["lisa"].loc[
        results["lisa"]["status"].eq("used") & (results["lisa"]["pseudo_p"] < 0.05)
    ].copy()
    results["inclusion_rules"] = _inclusion(results["moran"], slx)
    names = {
        "weights_summary": "weights_summary.csv",
        "moran": "moran.csv",
        "moran_permutations": "moran_permutations.csv",
        "lisa": "lisa.csv",
        "lisa_isolates": "lisa_isolates.csv",
        "lisa_significant": "lisa_significant.csv",
        "slx": "slx.csv",
        "conley": "conley.csv",
        "annual_reproduction": "annual_reproduction.csv",
        "inclusion_rules": "inclusion_rules.csv",
    }
    for key, filename in names.items():
        _write(results[key], results_dir / filename)
    _render_tables("tableS28", "tableS29", "tableS30")
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures-only", action="store_true", help="render pre-specified S28--S30 tables without estimation")
    args = parser.parse_args(argv)
    result = run(figures_only=args.figures_only)
    if result:
        print(json.dumps({"outputs": sorted(result), "results_dir": str(RESULTS.resolve())}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
