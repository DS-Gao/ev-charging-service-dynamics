"""Recompute published stacked event-study results from the supplied data.

The event sequence, first-event inventory, controls, and nine-quarter stacks
are reconstructed from the published quarterly panel in memory.  Only aggregate
coefficient, contrast, pre-trend, path, and structure tables are written to
``output/event_study``; no city-quarter or stack-support table is written.

Run from the repository root with::

    python code/event_study.py

The ``--figures-only`` switch keeps the estimation entry point available while
rendering the pre-specified S31--S32 tables without fitting a model.
"""

from __future__ import annotations

import argparse
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

try:
    import common
except ImportError:  # pragma: no cover - supports ``import code.event_study``
    from . import common


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "output"
RESULTS = OUTPUT / "event_study"

EVENT_TIMES = (-4, -3, -2, 0, 1, 2, 3, 4)
ALL_EVENT_TIMES = (-4, -3, -2, -1, 0, 1, 2, 3, 4)
THRESHOLD = 0.3
CONTROL_JUMP = 0.15
EVENT_CUTOFF = (2022, 4)


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="utf-8", low_memory=False)


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _finite(values: pd.Series | np.ndarray) -> np.ndarray:
    return np.isfinite(_numeric(pd.Series(values)).to_numpy(float))


def _require(frame: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    missing = sorted(set(columns).difference(frame.columns))
    if missing:
        raise KeyError(f"{label} is missing columns: {missing}")


def _write(frame: pd.DataFrame, path: Path) -> None:
    output_root = OUTPUT.resolve()
    try:
        path.resolve().relative_to(output_root)
    except ValueError as exc:
        raise ValueError(f"event-study results must be written inside the repository output directory: {output_root}") from exc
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


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_quarterly() -> pd.DataFrame:
    path = DATA / "quarterly_panel.csv"
    frame = _read_csv(path)
    _require(
        frame,
        (
            "city_key", "year", "quarter_num", "quarter_period_ordinal", "quarter",
            "Q_B", "E_B", "W_B", "A_B", "N_B", "I_B",
        ),
        "quarterly panel for the event study",
    )
    frame = frame.copy()
    frame["city_key"] = frame["city_key"].astype(str)
    frame["year"] = _numeric(frame["year"]).astype(int)
    frame["quarter_num"] = _numeric(frame["quarter_num"]).astype(int)
    frame["quarter_period_ordinal"] = _numeric(frame["quarter_period_ordinal"]).astype(int)
    for col in ("Q_B", "E_B", "W_B", "A_B", "N_B", "I_B"):
        frame[col] = _numeric(frame[col])
    if frame.duplicated(["city_key", "quarter_period_ordinal"]).any():
        raise ValueError("quarterly panel is not unique on city_key-quarter_period_ordinal")
    calendar = frame[["year", "quarter_num", "quarter", "quarter_period_ordinal"]].drop_duplicates()
    calendar = calendar.sort_values("quarter_period_ordinal", kind="stable")
    ordinals = calendar["quarter_period_ordinal"].to_numpy(int)
    if len(calendar) != 32 or not np.array_equal(np.diff(ordinals), np.ones(31, dtype=int)):
        raise ValueError(f"event-study analysis requires 32 consecutive calendar quarters, found {len(calendar)}")
    if tuple(calendar.iloc[0][["year", "quarter_num"]]) != (2016, 1) or tuple(calendar.iloc[-1][["year", "quarter_num"]]) != (2023, 4):
        raise ValueError("event-study calendar must cover 2016Q1 through 2023Q4")
    if len(frame) != int(frame["city_key"].nunique()) * len(calendar):
        raise ValueError("quarterly panel is not a complete city-by-quarter grid")
    return frame.sort_values(["city_key", "quarter_period_ordinal"], kind="stable").reset_index(drop=True)


def _event_scaffold(panel: pd.DataFrame) -> pd.DataFrame:
    """Construct the event flags without persisting the city-quarter table."""

    frame = panel.copy()
    frame["n_observable"] = (
        frame["W_B"].gt(0)
        & frame["E_B"].gt(0)
        & frame["N_B"].notna()
        & np.isfinite(frame["N_B"].to_numpy(float))
        & frame["N_B"].gt(0)
    )
    frame["activity_observable"] = frame["n_observable"] & _finite(frame["Q_B"]) & frame["Q_B"].notna()
    frame["activity_positive"] = frame["activity_observable"] & frame["Q_B"].gt(0)
    grouped = frame.groupby("city_key", sort=False)
    frame["previous_ordinal"] = grouped["quarter_period_ordinal"].shift(1)
    frame["previous_N"] = grouped["N_B"].shift(1)
    frame["previous_n_observable"] = grouped["n_observable"].shift(1).fillna(False).astype(bool)
    frame["calendar_gap"] = frame["quarter_period_ordinal"] - frame["previous_ordinal"]
    frame["consecutive_quarter"] = (
        frame["n_observable"] & frame["previous_n_observable"] & frame["calendar_gap"].eq(1)
    ).astype(int)
    frame["dlnN"] = np.where(
        frame["consecutive_quarter"].eq(1),
        np.log(frame["N_B"]) - np.log(frame["previous_N"]),
        np.nan,
    )
    calendar = frame[["year", "quarter_num", "quarter", "quarter_period_ordinal"]].drop_duplicates()
    calendar = calendar.sort_values("quarter_period_ordinal", kind="stable")
    all_ordinals = set(calendar["quarter_period_ordinal"].astype(int))
    cutoff_ordinal = int(
        calendar.loc[(calendar["year"] == EVENT_CUTOFF[0]) & (calendar["quarter_num"] == EVENT_CUTOFF[1]), "quarter_period_ordinal"].iloc[0]
    )
    for col in (
        "pre4_calendar_complete",
        "post5_calendar_complete",
        "pre4_n_observable_count",
        "post5_n_observable_count",
        "pre4_active_count",
        "post5_active_count",
    ):
        frame[col] = 0
    frame["event_time_allowed"] = 0
    for _, group in frame.groupby("city_key", sort=False):
        obs = set(group.loc[group["n_observable"], "quarter_period_ordinal"].astype(int))
        active = set(group.loc[group["activity_positive"], "quarter_period_ordinal"].astype(int))
        for idx, row in group.iterrows():
            ordinal = int(row["quarter_period_ordinal"])
            pre = list(range(ordinal - 4, ordinal))
            post = list(range(ordinal, ordinal + 5))
            frame.at[idx, "pre4_calendar_complete"] = int(all(x in all_ordinals for x in pre))
            frame.at[idx, "post5_calendar_complete"] = int(all(x in all_ordinals for x in post))
            frame.at[idx, "pre4_n_observable_count"] = sum(x in obs for x in pre)
            frame.at[idx, "post5_n_observable_count"] = sum(x in obs for x in post)
            frame.at[idx, "pre4_active_count"] = sum(x in active for x in pre)
            frame.at[idx, "post5_active_count"] = sum(x in active for x in post)
            frame.at[idx, "event_time_allowed"] = int(ordinal <= cutoff_ordinal and all(x in all_ordinals for x in post))
    frame["pre4_all_active"] = frame["pre4_active_count"].eq(4)
    frame["post5_all_active"] = frame["post5_active_count"].eq(5)
    frame["candidate_ge_0_3"] = (frame["consecutive_quarter"].eq(1) & frame["dlnN"].ge(THRESHOLD)).astype(int)
    frame["eligible_ge_0_3"] = (
        frame["candidate_ge_0_3"].eq(1)
        & frame["pre4_all_active"]
        & frame["post5_all_active"]
        & frame["event_time_allowed"].eq(1)
    ).astype(int)
    return frame


def _first_events(scaffold: pd.DataFrame) -> pd.DataFrame:
    first = scaffold.loc[scaffold["eligible_ge_0_3"].eq(1)].copy()
    first = first.sort_values(["city_key", "quarter_period_ordinal"], kind="stable").drop_duplicates("city_key", keep="first")
    first = first.sort_values(["quarter_period_ordinal", "city_key"], kind="stable").reset_index(drop=True)
    if len(first) != 37 or first["city_key"].nunique() != 37:
        raise RuntimeError(f"expected 37 first eligible event-study events, got {len(first)} rows / {first['city_key'].nunique()} cities")
    first["event_year"] = first["year"].astype(int)
    first["event_quarter_num"] = first["quarter_num"].astype(int)
    return first[[
        "city_key", "city", "province", "admin_code", "quarter", "event_year", "event_quarter_num",
        "quarter_period_ordinal", "dlnN", "pre4_active_count", "post5_active_count",
    ]].rename(columns={"quarter": "event_quarter", "quarter_period_ordinal": "event_ordinal", "dlnN": "event_dlnN"})


def _build_inventory(scaffold: pd.DataFrame, first: pd.DataFrame) -> pd.DataFrame:
    pivots = {
        col: scaffold.pivot(index="city_key", columns="quarter_period_ordinal", values=col)
        for col in ("activity_positive", "n_observable", "consecutive_quarter", "dlnN")
    }
    records: list[dict[str, object]] = []
    for i, row in first.iterrows():
        event_ordinal = int(row["event_ordinal"])
        window = list(range(event_ordinal - 4, event_ordinal + 5))
        transitions = list(range(event_ordinal - 3, event_ordinal + 5))
        controls = (
            pivots["activity_positive"][window].fillna(False).sum(axis=1).eq(9)
            & pivots["n_observable"][window].fillna(False).sum(axis=1).eq(9)
            & pivots["consecutive_quarter"][transitions].fillna(0).sum(axis=1).eq(8)
            & pivots["dlnN"][transitions].lt(CONTROL_JUMP).sum(axis=1).eq(8)
        )
        if row["city_key"] not in controls.index:
            raise RuntimeError(f"event city {row['city_key']!r} is absent from the event support")
        controls.loc[row["city_key"]] = False
        control_cities = sorted(controls.loc[controls].index.astype(str).tolist())
        records.append({
            "stack_id": f"event-study_{i + 1:03d}",
            "event_city": str(row["city_key"]),
            "event_quarter": str(row["event_quarter"]),
            "event_year": int(row["event_year"]),
            "event_quarter_num": int(row["event_quarter_num"]),
            "event_ordinal": event_ordinal,
            "event_dlnN": float(row["event_dlnN"]),
            "n_controls": len(control_cities),
            "control_cities": ";".join(control_cities),
        })
    inventory = pd.DataFrame(records)
    if inventory["stack_id"].duplicated().any() or inventory[["event_city", "event_quarter"]].duplicated().any():
        raise RuntimeError("event-study stack inventory is not unique")
    if int(inventory["n_controls"].eq(0).sum()) != 1:
        raise RuntimeError("event-study structure changed: expected one zero-control candidate stack")
    return inventory


def _build_support(inventory: pd.DataFrame, panel: pd.DataFrame, selector: pd.Series) -> pd.DataFrame:
    lookup = panel.set_index(["city_key", "quarter_period_ordinal"])
    rows: list[dict[str, object]] = []
    for _, stack in inventory.loc[selector].iterrows():
        controls = [x for x in str(stack["control_cities"]).split(";") if x]
        cities = [str(stack["event_city"]), *controls]
        if len(cities) != len(set(cities)):
            raise RuntimeError(f"duplicate event/control city in {stack['stack_id']}")
        for city in cities:
            for ordinal in range(int(stack["event_ordinal"]) - 4, int(stack["event_ordinal"]) + 5):
                try:
                    row = lookup.loc[(city, ordinal)]
                except KeyError as exc:
                    raise RuntimeError(f"missing supplied quarter for {stack['stack_id']} / {city} / {ordinal}") from exc
                q, e, w, a, n, intensity = (float(row[col]) for col in ("Q_B", "E_B", "W_B", "A_B", "N_B", "I_B"))
                if not np.isfinite([q, e, w, a, n, intensity]).all() or min(e, w, a, n, intensity) <= 0 or q <= 0:
                    raise RuntimeError(f"non-positive event-study stack outcome in {stack['stack_id']} / {city} / {ordinal}")
                rows.append({
                    "stack_id": str(stack["stack_id"]),
                    "event_city": str(stack["event_city"]),
                    "event_quarter": str(stack["event_quarter"]),
                    "event_year": int(stack["event_year"]),
                    "event_ordinal": int(stack["event_ordinal"]),
                    "city_key": city,
                    "quarter": str(row["quarter"]),
                    "period_index": ordinal,
                    "event_time": ordinal - int(stack["event_ordinal"]),
                    "treated": int(city == str(stack["event_city"])),
                    "lnA": math.log(a),
                    "lnN": math.log(n),
                    "lnI": math.log(intensity),
                })
    support = pd.DataFrame(rows)
    if support.duplicated(["stack_id", "city_key", "period_index"]).any():
        raise RuntimeError("event-study stack support is not unique on stack-city-quarter")
    if not support["event_time"].isin(ALL_EVENT_TIMES).all() or support.groupby("stack_id")["period_index"].nunique().ne(9).any():
        raise RuntimeError("event-study stack support is not balanced across nine quarters")
    expected = int(((inventory.loc[selector, "n_controls"] + 1) * 9).sum())
    if len(support) != expected:
        raise RuntimeError(f"event-study support row count {len(support)} does not equal {expected}")
    return support.sort_values(["stack_id", "period_index", "treated", "city_key"], ascending=[True, True, False, True]).reset_index(drop=True)


def _svd_rank(matrix: np.ndarray, rtol: float = 1.0e-10) -> int:
    singular = np.linalg.svd(np.asarray(matrix, dtype=float), compute_uv=False)
    if singular.size == 0:
        return 0
    return int(np.sum(singular > rtol * max(float(singular[0]), 1.0)))


def _fixed_effect_design(frame: pd.DataFrame) -> np.ndarray:
    """Build a block-diagonal stack FE design for explicit rank checks."""

    groups = list(frame.groupby("stack_id", sort=False))
    widths = [1 + g["city_key"].nunique() - 1 + g["period_index"].nunique() - 1 for _, g in groups]
    design = np.zeros((len(frame), sum(widths)), dtype=float)
    column = 0
    for _, group in groups:
        positions = group.index.to_numpy(int)
        cities = sorted(group["city_key"].astype(str).unique())
        periods = sorted(group["period_index"].astype(int).unique())
        design[positions, column] = 1.0
        column += 1
        for city in cities[1:]:
            design[positions[group.loc[positions, "city_key"].astype(str).to_numpy() == city], column] = 1.0
            column += 1
        for period in periods[1:]:
            design[positions[group.loc[positions, "period_index"].astype(int).to_numpy() == period], column] = 1.0
            column += 1
        if column > design.shape[1]:
            raise RuntimeError("internal fixed-effect design width error")
    return design


def _residualise_two_way(frame: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    work = pd.DataFrame({
        "stack_id": frame["stack_id"].to_numpy(),
        "city_key": frame["city_key"].to_numpy(),
        "period_index": frame["period_index"].to_numpy(),
        "value": np.asarray(values, dtype=float),
    })
    city = work.groupby(["stack_id", "city_key"], sort=False)["value"].transform("mean")
    period = work.groupby(["stack_id", "period_index"], sort=False)["value"].transform("mean")
    stack = work.groupby("stack_id", sort=False)["value"].transform("mean")
    return (work["value"] - city - period + stack).to_numpy(float)


def _ci(estimate: float, se: float, df: int) -> tuple[float, float]:
    critical = float(stats.t.ppf(0.975, df))
    return estimate - critical * se, estimate + critical * se


def _fit_event_model(frame: pd.DataFrame, outcome: str) -> dict[str, object]:
    # The explicit FE design uses positional indexes.  Version slices are
    # ordinarily contiguous, but enforce that contract here instead of
    # allowing an externally supplied slice to address the wrong design rows.
    frame = frame.reset_index(drop=True)
    y = frame[outcome].to_numpy(float)
    if not np.isfinite(y).all():
        raise RuntimeError(f"event-study outcome {outcome} contains nonfinite values")
    X = np.column_stack([
        frame["treated"].to_numpy(float) * frame["event_time"].eq(k).to_numpy(float)
        for k in EVENT_TIMES
    ])
    yr = _residualise_two_way(frame, y)
    Xr = np.column_stack([_residualise_two_way(frame, X[:, j]) for j in range(X.shape[1])])
    event_rank = _svd_rank(Xr)
    if event_rank != len(EVENT_TIMES):
        raise RuntimeError(f"event-study event design rank {event_rank}, expected {len(EVENT_TIMES)}")
    Z = _fixed_effect_design(frame)
    fe_rank = _svd_rank(Z)
    full_rank = _svd_rank(np.column_stack([Z, X]))
    if full_rank != fe_rank + event_rank:
        raise RuntimeError(f"event-study full design rank {full_rank} != FE rank {fe_rank} + event rank {event_rank}")
    xtx = Xr.T @ Xr
    beta = np.linalg.solve(xtx, Xr.T @ yr)
    residual = yr - Xr @ beta
    clusters = frame["city_key"].astype(str).to_numpy()
    unique = pd.unique(clusters)
    G = len(unique)
    n = len(frame)
    if G <= 1 or n <= full_rank:
        raise RuntimeError(f"event-study invalid degrees of freedom n={n}, rank={full_rank}, G={G}")
    meat = np.zeros((len(EVENT_TIMES), len(EVENT_TIMES)), dtype=float)
    for city in unique:
        positions = np.flatnonzero(clusters == city)
        score = Xr[positions].T @ residual[positions]
        meat += np.outer(score, score)
    cr1 = (G / (G - 1.0)) * ((n - 1.0) / (n - full_rank))
    covariance = cr1 * np.linalg.inv(xtx) @ meat @ np.linalg.inv(xtx)
    covariance = (covariance + covariance.T) / 2.0
    se = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    return {
        "outcome": outcome,
        "event_times": list(EVENT_TIMES),
        "beta": beta,
        "std_error": se,
        "covariance": covariance,
        "n_rows": n,
        "n_stacks": int(frame["stack_id"].nunique()),
        "n_clusters": G,
        "fe_full_rank": fe_rank,
        "event_residualized_rank": event_rank,
        "full_design_rank": full_rank,
        "df_resid_ols": n - full_rank,
        "df_ci": G - 1,
        "cr1_factor": cr1,
    }


def _event_rows(fits: Mapping[str, Mapping[str, Mapping[str, object]]], stamp: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for version, outcomes in fits.items():
        for outcome, result in outcomes.items():
            for k in ALL_EVENT_TIMES:
                if k == -1:
                    est, se, lo, hi, ref = 0.0, np.nan, 0.0, 0.0, True
                else:
                    idx = result["event_times"].index(k)
                    est = float(result["beta"][idx])
                    se = float(result["std_error"][idx])
                    lo, hi = _ci(est, se, int(result["df_ci"]))
                    ref = False
                rows.append({
                    "version": version, "outcome": outcome, "event_time": k, "k": k,
                    "estimate": est, "std_error": se, "ci_low": lo, "ci_high": hi,
                    "reference": ref, "n_rows": result["n_rows"], "n_stacks": result["n_stacks"],
                    "n_clusters": result["n_clusters"], "fe_full_rank": result["fe_full_rank"],
                    "event_residualized_rank": result["event_residualized_rank"],
                    "full_design_rank": result["full_design_rank"], "df_resid_ols": result["df_resid_ols"],
                    "df_ci": result["df_ci"], "cr1_factor": result["cr1_factor"], "fit_time": stamp,
                })
    return pd.DataFrame(rows)


def _contrast_rows(fits: Mapping[str, Mapping[str, Mapping[str, object]]], stamp: str) -> pd.DataFrame:
    rows = []
    for version, outcomes in fits.items():
        result = outcomes["lnI"]
        index = {k: j for j, k in enumerate(result["event_times"])}
        i0, i4 = index[0], index[4]
        d0, d4 = float(result["beta"][i0]), float(result["beta"][i4])
        v0, v4, cov04 = (float(result["covariance"][i0, i0]), float(result["covariance"][i4, i4]), float(result["covariance"][i0, i4]))
        diff = d4 - d0
        se0, se4, sediff = math.sqrt(max(v0, 0.0)), math.sqrt(max(v4, 0.0)), math.sqrt(max(v4 + v0 - 2.0 * cov04, 0.0))
        lo0, hi0 = _ci(d0, se0, int(result["df_ci"]))
        lo4, hi4 = _ci(d4, se4, int(result["df_ci"]))
        lod, hid = _ci(diff, sediff, int(result["df_ci"]))
        rows.append({
            "version": version, "outcome": "lnI", "delta0": d0, "se_delta0": se0,
            "ci_low_delta0": lo0, "ci_high_delta0": hi0, "delta4": d4, "se_delta4": se4,
            "ci_low_delta4": lo4, "ci_high_delta4": hi4, "delta4_minus_delta0": diff,
            "se_delta4_minus_delta0": sediff, "ci_low_delta4_minus_delta0": lod,
            "ci_high_delta4_minus_delta0": hid, "cov_delta0_delta4": cov04,
            "n_rows": result["n_rows"], "n_stacks": result["n_stacks"], "n_clusters": result["n_clusters"],
            "full_design_rank": result["full_design_rank"], "df_resid_ols": result["df_resid_ols"],
            "df_ci": result["df_ci"], "cr1_factor": result["cr1_factor"], "fit_time": stamp,
        })
    return pd.DataFrame(rows)


def _pretrend_rows(fits: Mapping[str, Mapping[str, Mapping[str, object]]], stamp: str) -> pd.DataFrame:
    rows = []
    for version, outcomes in fits.items():
        for outcome, result in outcomes.items():
            index = {k: j for j, k in enumerate(result["event_times"])}
            pre = [index[k] for k in (-4, -3, -2)]
            beta = np.asarray(result["beta"])[pre]
            cov = np.asarray(result["covariance"])[np.ix_(pre, pre)]
            stat = float(beta @ np.linalg.pinv(cov, rcond=1.0e-12) @ beta)
            f_stat = stat / 3.0
            rows.append({
                "version": version, "outcome": outcome, "delta_minus4": float(beta[0]),
                "delta_minus3": float(beta[1]), "delta_minus2": float(beta[2]),
                "wald_chi2": stat, "chi2_df": 3, "chi2_p": float(stats.chi2.sf(stat, 3)),
                "wald_F": f_stat, "F_df1": 3, "F_df2": result["df_ci"],
                "F_p": float(stats.f.sf(f_stat, 3, result["df_ci"])), "n_rows": result["n_rows"],
                "n_stacks": result["n_stacks"], "n_clusters": result["n_clusters"],
                "full_design_rank": result["full_design_rank"], "df_resid_ols": result["df_resid_ols"],
                "fit_time": stamp,
            })
    return pd.DataFrame(rows)


def _path_rows(versions: Mapping[str, pd.DataFrame], outcomes: Sequence[str], stamp: str) -> pd.DataFrame:
    rows = []
    for version, frame in versions.items():
        for outcome in outcomes:
            for role, treated in (("treated", 1), ("control", 0)):
                for k in ALL_EVENT_TIMES:
                    subset = frame.loc[frame["treated"].eq(treated) & frame["event_time"].eq(k), outcome]
                    values = subset.to_numpy(float)
                    values = values[np.isfinite(values)]
                    rows.append({
                        "version": version, "outcome": outcome, "role": role, "event_time": k,
                        "mean": float(values.mean()) if len(values) else np.nan,
                        "std": float(values.std(ddof=1)) if len(values) > 1 else np.nan,
                        "n_rows": int(len(values)),
                        "n_unique_cities": int(frame.loc[frame["treated"].eq(treated) & frame["event_time"].eq(k), "city_key"].nunique()),
                        "n_stacks": int(frame.loc[frame["treated"].eq(treated) & frame["event_time"].eq(k), "stack_id"].nunique()),
                        "fit_time": stamp,
                    })
    return pd.DataFrame(rows)


def _versions(inventory: pd.DataFrame, panel: pd.DataFrame) -> dict[str, pd.DataFrame]:
    used = inventory["n_controls"].gt(0)
    selectors = {
        "main": used,
        "drop2022": used & inventory["event_year"].ne(2022),
        "min5controls": inventory["n_controls"].ge(5),
    }
    versions = {name: _build_support(inventory, panel, selector) for name, selector in selectors.items()}
    expected = {"main": (36, 4878, 62), "drop2022": (21, 1782, 42), "min5controls": (28, 4608, 58)}
    for name, frame in versions.items():
        stacks, rows, clusters = expected[name]
        actual = (frame["stack_id"].nunique(), len(frame), frame["city_key"].nunique())
        if actual != (stacks, rows, clusters):
            raise RuntimeError(f"event-study {name} structure mismatch: expected {(stacks, rows, clusters)}, got {actual}")
    return versions


def _structure_counts(inventory: pd.DataFrame, versions: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    selectors = {
        "main": inventory["n_controls"].gt(0),
        "drop2022": inventory["n_controls"].gt(0) & inventory["event_year"].ne(2022),
        "min5controls": inventory["n_controls"].ge(5),
    }
    for version, selector in selectors.items():
        subset = inventory.loc[selector]
        frame = versions[version]
        controls = {city for text in subset["control_cities"] for city in str(text).split(";") if city}
        event_cities = set(subset["event_city"])
        rows.append({
            "version": version, "first_event_cities": int(len(inventory)),
            "stacks_excluded_total": int(len(inventory) - len(subset)), "stacks_used": int(len(subset)),
            "stacked_city_quarter_rows": int(len(frame)), "distinct_control_cities": int(len(controls)),
            "clusters": int(len(controls | event_cities)), "controls_min": int(subset["n_controls"].min()),
            "controls_median": float(subset["n_controls"].median()), "controls_max": int(subset["n_controls"].max()),
            "n_city_quarter_per_stack": 9, "stacks_zero_controls_all_candidates": int(inventory["n_controls"].eq(0).sum()),
            "stacks_excluded_by_version_with_controls": int((~selector & inventory["n_controls"].gt(0)).sum()),
        })
    return pd.DataFrame(rows)


def _structure_reference_compare(inventory: pd.DataFrame, versions: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    counts = _structure_counts(inventory, versions).set_index("version")
    expected = {
        "main.first_event_cities": (37, 37), "main.stacks_with_zero_controls": (1, 1),
        "main.stacks_used": (36, 36), "main.stacked_city_quarter_rows": (4878, 4878),
        "drop2022.stacks_used": (21, 21), "drop2022.stacked_city_quarter_rows": (1782, 1782),
        "min5controls.stacks_used": (28, 28), "min5controls.stacked_city_quarter_rows": (4608, 4608),
    }
    rows = []
    for check, (published, computed) in expected.items():
        if check == "main.first_event_cities": value = len(inventory)
        elif check == "main.stacks_with_zero_controls": value = int(inventory["n_controls"].eq(0).sum())
        else:
            version, metric = check.split(".", 1)
            key = {"stacks_used": "stacks_used", "stacked_city_quarter_rows": "stacked_city_quarter_rows"}[metric]
            value = int(counts.loc[version, key])
        rows.append({"part": "event-study", "check": check, "reference": published, "local": value, "equal": bool(float(value) == float(published))})
    return pd.DataFrame(rows)


def _structure_stacks_compare(inventory: pd.DataFrame, versions: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Aggregate stack checks; event-city identifiers are intentionally omitted."""

    rows = []
    for version, frame in versions.items():
        n_stacks = int(frame["stack_id"].nunique())
        for metric, value, expected in (
            ("nine_quarter_balance", int((frame.groupby("stack_id")["period_index"].nunique() == 9).all()), 1),
            ("one_treated_city_per_stack", int((frame.groupby("stack_id")["treated"].sum() == 9).all()), 1),
            ("rows", len(frame), {"main": 4878, "drop2022": 1782, "min5controls": 4608}[version]),
        ):
            rows.append({"version": version, "metric": metric, "n_stacks": n_stacks, "local_value": value, "reference_value": expected, "equal": bool(value == expected)})
    return pd.DataFrame(rows)


def _inclusion_rules(contrasts: pd.DataFrame, inventory: pd.DataFrame, versions: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    main = contrasts.loc[contrasts["version"].eq("main")].iloc[0]
    enough = bool(len(versions["main"]["event_city"].unique()) >= 20)
    criterion_a = bool(float(main["ci_high_delta0"]) < 0 and float(main["ci_low_delta4_minus_delta0"]) > 0)
    criterion_b = bool(float(main["ci_high_delta4"]) < 0)
    return pd.DataFrame([
        {"rule": "at_least_20_event_cities", "passed": enough, "criterion": f"{len(inventory)} eligible first events; {versions['main']['event_city'].nunique()} estimable event cities >= 20"},
        {"rule": "a_decline_then_recovery", "passed": criterion_a, "criterion": "main lnI: upper CI(delta0)<0 AND lower CI(delta4-delta0)>0"},
        {"rule": "b_persistent_gap", "passed": criterion_b, "criterion": "main lnI: upper CI(delta4)<0"},
        {"rule": "event_study_main_result", "passed": bool(enough and (criterion_a or criterion_b)), "criterion": "20-city threshold AND (a OR b); sensitivity and pretrend do not alter rule"},
    ])


def run(*, figures_only: bool = False) -> dict[str, pd.DataFrame]:
    results_dir = RESULTS
    if figures_only:
        _render_tables("tableS31", "tableS32")
        return {}
    panel = _load_quarterly()
    scaffold = _event_scaffold(panel)
    first = _first_events(scaffold)
    inventory = _build_inventory(scaffold, first)
    versions = _versions(inventory, panel)
    fits = {
        version: {outcome: _fit_event_model(frame, outcome) for outcome in ("lnA", "lnN", "lnI")}
        for version, frame in versions.items()
    }
    stamp = _timestamp()
    results = {
        "event_study": _event_rows(fits, stamp),
        "contrasts": _contrast_rows(fits, stamp),
        "pretrend": _pretrend_rows(fits, stamp),
        "paths_descriptive": _path_rows(versions, ("lnA", "lnN", "lnI"), stamp),
        "structure_counts": _structure_counts(inventory, versions),
    }
    results["structure_reference_compare"] = _structure_reference_compare(inventory, versions)
    results["structure_stacks_compare"] = _structure_stacks_compare(inventory, versions)
    results["inclusion_rules"] = _inclusion_rules(results["contrasts"], inventory, versions)
    names = {
        "event_study": "event_study.csv", "contrasts": "contrasts.csv", "pretrend": "pretrend.csv",
        "paths_descriptive": "paths_descriptive.csv", "structure_counts": "structure_counts.csv",
        "structure_reference_compare": "structure_reference_compare.csv",
        "structure_stacks_compare": "structure_stacks_compare.csv", "inclusion_rules": "inclusion_rules.csv",
    }
    for key, filename in names.items():
        _write(results[key], results_dir / filename)
    _render_tables("tableS31", "tableS32")
    return results


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args(argv)
    result = run(figures_only=args.figures_only)
    if result:
        print(f"event-study outputs written to {RESULTS.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
