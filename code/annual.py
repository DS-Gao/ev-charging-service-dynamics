"""Estimate annual models from data and render the published Figure S1.

By default this entry point refits the annual PPML, Log-OLS and spline
specifications from ``data/annual_panel.csv`` and writes runtime-only
results plus ``output/figS01.png``.  The ``--figures-only`` path instead
reads the compact published Figure S1 data in ``data/figures/figS01`` and
redraws that same named figure without fitting.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

try:
    from ._models import fe_design, fit_ols, fit_ppml, numeric, read_csv, result_rows, safe_write
except ImportError:
    from _models import fe_design, fit_ols, fit_ppml, numeric, read_csv, result_rows, safe_write


HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "output"
RESULTS = OUTPUT / "annual"
FIGURE_DIR = DATA / "figures" / "figS01"
INPUT = DATA / "annual_panel.csv"
PUBLISHED_FIGURE_SOURCE = FIGURE_DIR / "published_figure_s1.csv"

WEATHER_ALIASES = {
    "weather_hdd18_degree_days": ("weather_hdd18_degree_days", "hdd18_degree_days", "HDD18", "hdd18"),
    "weather_cdd24_degree_days": ("weather_cdd24_degree_days", "cdd24_degree_days", "CDD24", "cdd24"),
    "weather_precipitation_sum_mm": ("weather_precipitation_sum_mm", "precipitation_sum_mm", "precipitation", "Precipitation"),
    "weather_wind_speed_mean_ms": ("weather_wind_speed_mean_ms", "wind_speed_mean_ms", "wind_speed", "WindSpeed"),
    "weather_relative_humidity_mean_pct": ("weather_relative_humidity_mean_pct", "relative_humidity_mean_pct", "relative_humidity", "RelativeHumidity"),
}


def resolve_weather(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    out = frame.copy()
    cols: list[str] = []
    for canonical, choices in WEATHER_ALIASES.items():
        found = next((x for x in choices if x in out.columns), None)
        if found is None:
            raise KeyError(f"annual_panel.csv is missing weather control {canonical}; tried {choices}")
        if found != canonical:
            out[canonical] = numeric(out[found])
        cols.append(canonical)
    return out, cols


def load_panel(path: Path = INPUT) -> pd.DataFrame:
    frame = read_csv(path)
    required = {"city_key", "city", "province", "year", "Q", "E", "W"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"annual_panel.csv missing required columns: {missing}")
    frame = frame.copy()
    frame["city_key"] = frame["city_key"].astype(str)
    frame["province"] = frame["province"].astype(str)
    frame["year"] = numeric(frame["year"]).astype("Int64")
    for col in ("Q", "E", "W"):
        frame[col] = numeric(frame[col])
    frame, weather = resolve_weather(frame)
    for col in weather:
        frame[col] = numeric(frame[col])
    frame["N"] = np.divide(frame["E"], frame["W"], out=np.full(len(frame), np.nan), where=frame["W"].to_numpy(float) != 0)
    frame["A"] = np.divide(frame["Q"], frame["W"], out=np.full(len(frame), np.nan), where=frame["W"].to_numpy(float) != 0)
    frame["I"] = np.divide(frame["Q"], frame["E"], out=np.full(len(frame), np.nan), where=frame["E"].to_numpy(float) != 0)
    frame["lnN"] = np.where(frame["N"].gt(0), np.log(frame["N"]), np.nan)
    frame["lnA"] = np.where(frame["A"].gt(0), np.log(frame["A"]), np.nan)
    frame["lnI"] = np.where(frame["I"].gt(0), np.log(frame["I"]), np.nan)
    if frame.duplicated(["city_key", "year"]).any():
        raise ValueError("annual_panel.csv must be unique on city_key-year")
    frame = frame.sort_values(["city_key", "year"], kind="stable").reset_index(drop=True)
    frame.insert(0, "analysis_row_id", np.arange(len(frame), dtype=int))
    return frame


def candidate_masks(frame: pd.DataFrame, weather: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    finite_q = frame["Q"].notna() & np.isfinite(frame["Q"])
    common = (
        finite_q
        & frame["Q"].ge(0)
        & frame["E"].gt(0)
        & frame["W"].gt(0)
        & frame["N"].gt(0)
        & frame[list(weather)].notna().all(axis=1)
    )
    candidate = frame.loc[common].copy()
    city_q = candidate.groupby("city_key", sort=False)["Q"].sum(min_count=1)
    all_zero = set(city_q.index[city_q.eq(0)].astype(str))
    candidate["all_zero_city"] = candidate["city_key"].isin(all_zero)
    nonzero = candidate.loc[~candidate["all_zero_city"]].copy()
    counts = nonzero.groupby("city_key", sort=False).size()
    singleton_zero = set(counts.index[counts.eq(1)].astype(str))
    positive = candidate.loc[candidate["Q"].gt(0)].copy()
    positive_counts = positive.groupby("city_key", sort=False).size()
    singleton_pos = set(positive_counts.index[positive_counts.eq(1)].astype(str))
    zeros_model = nonzero.loc[~nonzero["city_key"].isin(singleton_zero)].copy()
    positive_model = positive.loc[~positive["city_key"].isin(singleton_pos)].copy()
    zeros_model["lnW"] = np.log(zeros_model["W"])
    positive_model["lnW"] = np.log(positive_model["W"])
    return positive_model, zeros_model


def rcs_basis(x: np.ndarray, knots: Sequence[float]) -> np.ndarray:
    k1, k2, k3, k4 = map(float, knots)
    d = (k4 - k1) ** 2
    if d <= 0 or k4 <= k3:
        raise ValueError(f"invalid knots {knots}")
    pos = lambda z: np.maximum(z, 0.0)
    return np.column_stack(
        [
            (pos(x - kj) ** 3 - (k4 - kj) / (k4 - k3) * pos(x - k3) ** 3 + (k3 - kj) / (k4 - k3) * pos(x - k4) ** 3) / d
            for kj in (k1, k2)
        ]
    )


def rcs_derivative(x: np.ndarray, knots: Sequence[float]) -> np.ndarray:
    k1, k2, k3, k4 = map(float, knots)
    d = (k4 - k1) ** 2
    pos = lambda z: np.maximum(z, 0.0)
    return np.column_stack(
        [
            (3 * pos(x - kj) ** 2 - 3 * (k4 - kj) / (k4 - k3) * pos(x - k3) ** 2 + 3 * (k3 - kj) / (k4 - k3) * pos(x - k4) ** 2) / d
            for kj in (k1, k2)
        ]
    )


def fit_core(frame: pd.DataFrame, weather: Sequence[str], model_id: str, extra_controls: Sequence[str] = ()):
    x = frame["lnN"].to_numpy(float)
    regressors = ["lnN", *weather, *extra_controls]
    X, names, types = fe_design(frame, regressors, ["city_key", "year"])
    y = frame["Q"].to_numpy(float)
    if model_id.startswith("P0"):
        fit = fit_ppml(y, X, names, np.log(frame["W"].to_numpy(float)), frame["city_key"], model_id=model_id)
    else:
        fit = fit_ols(frame["lnA"], X, names, frame["city_key"], model_id=model_id)
    fit["term_types"] = types
    return fit


def fit_nonlinear(frame: pd.DataFrame, weather: Sequence[str], model_id: str, knots: Sequence[float]):
    x = frame["lnN"].to_numpy(float)
    blocks = frame.copy()
    if model_id in {"L1", "P1"}:
        h = rcs_basis(x, knots)
        blocks["H1"], blocks["H2"] = h[:, 0], h[:, 1]
        regressors = ["lnN", "H1", "H2", *weather]
    else:
        regressors = ["lnN", *weather]
    X, names, types = fe_design(blocks, regressors, ["city_key", "year"])
    if model_id == "P1":
        fit = fit_ppml(blocks["Q"], X, names, np.log(blocks["W"]), blocks["city_key"], model_id=model_id)
    else:
        fit = fit_ols(blocks["lnA"], X, names, blocks["city_key"], model_id=model_id)
    fit["term_types"] = {**types, "H1": "nonlinear_basis", "H2": "nonlinear_basis"}
    fit["knots"] = list(knots)
    return fit


def make_curve_table(model: pd.DataFrame, fits: dict, knots: Sequence[float]) -> pd.DataFrame:
    x_obs = model["lnN"].to_numpy(float)
    x_med = float(np.median(x_obs))
    grid = np.linspace(float(np.min(x_obs)), float(np.max(x_obs)), 201)
    h_grid = rcs_basis(grid, knots)
    h_ref = rcs_basis(np.array([x_med]), knots)[0]
    dh = rcs_derivative(grid, knots)
    counts = {"below_p5": int(np.sum(x_obs < knots[0])), "p5_p95": int(np.sum((x_obs >= knots[0]) & (x_obs <= knots[3]))), "above_p95": int(np.sum(x_obs > knots[3]))}
    city_counts = {
        "below_p5": int(model.loc[model["lnN"] < knots[0], "city_key"].nunique()),
        "p5_p95": int(model.loc[model["lnN"].between(knots[0], knots[3], inclusive="both"), "city_key"].nunique()),
        "above_p95": int(model.loc[model["lnN"] > knots[3], "city_key"].nunique()),
    }
    rows = []
    for model_id, fit in fits.items():
        idx = {n: i for i, n in enumerate(fit["names"])}
        for i, xv in enumerate(grid):
            curve_g = np.zeros(len(fit["names"]))
            eta_g = np.zeros(len(fit["names"]))
            curve_g[idx["lnN"]] = xv - x_med
            eta_g[idx["lnN"]] = 1.0
            if model_id in {"L1", "P1"}:
                curve_g[idx["H1"]] = h_grid[i, 0] - h_ref[0]
                curve_g[idx["H2"]] = h_grid[i, 1] - h_ref[1]
                eta_g[idx["H1"]] = dh[i, 0]
                eta_g[idx["H2"]] = dh[i, 1]
            est = float(curve_g @ fit["beta"])
            se = float(np.sqrt(max(curve_g @ fit["covariance"] @ curve_g, 0.0)))
            eta = float(eta_g @ fit["beta"])
            eta_se = float(np.sqrt(max(eta_g @ fit["covariance"] @ eta_g, 0.0)))
            critical = fit["critical_t"]
            region = "below_p5" if xv < knots[0] else ("p5_p95" if xv <= knots[3] else "above_p95")
            rows.append(
                {
                    "model": model_id,
                    "model_scale": "E[ln A|X]" if model_id in {"L0", "L1"} else "ln E[A|X]",
                    "outcome": "lnA" if model_id in {"L0", "L1"} else "Q",
                    "x": xv,
                    "x_grid_index": i,
                    "curve": est,
                    "curve_ci_low": est - critical * se,
                    "curve_ci_high": est + critical * se,
                    "eta": eta,
                    "eta_ci_low": eta - critical * eta_se,
                    "eta_ci_high": eta + critical * eta_se,
                    "x_median_center": x_med,
                    "center_definition": "f(x)-f(sample median x)",
                    "support_region": region,
                    "support_n_rows_region": counts[region],
                    "support_n_cities_region": city_counts[region],
                    "support_n_rows_total": len(model),
                    "support_n_cities_total": model["city_key"].nunique(),
                    "p5": knots[0], "p35": knots[1], "p65": knots[2], "p95": knots[3],
                    "eta_minus_one": eta - 1,
                    "interval_type": "pointwise city-cluster t(G-1)",
                    "simultaneous_band": False,
                    "fit_status": fit["status"],
                }
            )
    return pd.DataFrame(rows)


def summary_rows(fits: dict) -> pd.DataFrame:
    rows = []
    for model_id, fit in fits.items():
        idx = {n: i for i, n in enumerate(fit["names"])}
        i = idx.get("lnN")
        if i is None:
            raise KeyError(f"published annual specification {model_id!r} lacks lnN")
        rows.append({"model_id": model_id, "estimate": fit["beta"][i], "se": fit["se"][i], "ci_low": fit["ci_low"][i], "ci_high": fit["ci_high"][i], "p_value": fit["p_value"][i], "n": fit["n"], "cities": fit["clusters"], "rank": fit["rank"], "design_dimension": fit["dimension"], "df": fit["df"], "fit_status": fit["status"], "covariance_method": fit["covariance_method"]})
    return pd.DataFrame(rows)


def _output_file(filename: str) -> Path:
    return OUTPUT / filename


def load_published_figure() -> tuple[pd.DataFrame, dict[str, float], dict[str, float]]:
    """Read and structurally validate the compact Figure S1 source."""

    curves = read_csv(PUBLISHED_FIGURE_SOURCE).copy()
    needed = {
        "panel",
        "model",
        "title",
        "x",
        "x_grid_index",
        "eta",
        "eta_ci_low",
        "eta_ci_high",
        "p5",
        "p35",
        "p65",
        "p95",
        "constant_estimate",
        "constant_ci_low",
        "constant_ci_high",
    }
    missing = sorted(needed - set(curves.columns))
    if missing:
        raise KeyError(f"{PUBLISHED_FIGURE_SOURCE.name} lacks columns: {missing}")
    for column in (
        "x",
        "x_grid_index",
        "eta",
        "eta_ci_low",
        "eta_ci_high",
        "p5",
        "p35",
        "p65",
        "p95",
        "constant_estimate",
        "constant_ci_low",
        "constant_ci_high",
    ):
        curves[column] = numeric(curves[column])
    constants: dict[str, dict[str, float]] = {}
    for model in ("L1", "P1"):
        block = curves.loc[curves["model"].astype(str).eq(model)].copy()
        if len(block) != 201 or block["x_grid_index"].duplicated().any():
            raise ValueError(f"published Figure S1 source has an invalid {model} grid")
        required = ["x", "eta", "eta_ci_low", "eta_ci_high", "constant_estimate", "constant_ci_low", "constant_ci_high"]
        if not np.isfinite(block[required].to_numpy(float)).all():
            raise ValueError(f"published Figure S1 source has non-finite {model} values")
        constant_columns = ["constant_estimate", "constant_ci_low", "constant_ci_high"]
        if block[constant_columns].nunique(dropna=False).ne(1).any():
            raise ValueError(f"published Figure S1 source has varying {model} constant values")
        constants[model] = {
            "estimate": float(block["constant_estimate"].iloc[0]),
            "ci_low": float(block["constant_ci_low"].iloc[0]),
            "ci_high": float(block["constant_ci_high"].iloc[0]),
        }
    return curves, constants["P1"], constants["L1"]


def render_figure(
    curves: pd.DataFrame,
    ppml_constant: dict[str, float],
    ols_constant: dict[str, float],
    path: Path | None = None,
) -> Path:
    """Render the two published Figure S1 panels from their published data."""

    import matplotlib.pyplot as plt

    target = _output_file("figS01.png") if path is None else path.resolve()
    knots = curves.loc[curves["model"].astype(str).eq("L1"), ["p5", "p35", "p65", "p95"]].iloc[0].to_numpy(float)
    panels = (
        ("P1", ppml_constant, "PPML, weekly activity", "#2a78d6", "a", (-0.2, 1.75)),
        ("L1", ols_constant, "Log-OLS, ln A", "#e69500", "b", (-0.4, 3.3)),
    )
    fig, axes = plt.subplots(1, 2, figsize=(160 / 25.4, 66 / 25.4), dpi=220)
    for ax, (model, constant, title, color, letter, ylim) in zip(axes, panels):
        data = curves.loc[curves["model"].astype(str).eq(model)].sort_values("x")
        ax.axhspan(constant["ci_low"], constant["ci_high"], color="#a9a9a9", alpha=0.25, lw=0, zorder=1)
        ax.axhline(constant["estimate"], color="#52514e", lw=0.8, ls=(0, (3, 2)), zorder=2, label=f"Constant elasticity, {constant['estimate']:.2f}")
        ax.fill_between(data["x"].to_numpy(float), data["eta_ci_low"].to_numpy(float), data["eta_ci_high"].to_numpy(float), color=color, alpha=0.20, lw=0, zorder=2)
        ax.plot(data["x"].to_numpy(float), data["eta"].to_numpy(float), color=color, lw=1.5, zorder=3, label="Local elasticity (restricted cubic)")
        ax.axhline(1.0, color="#000000", lw=0.6, zorder=2)
        for knot in knots:
            ax.axvline(knot, color="#e4e3df", lw=0.6, zorder=0)
        ax.set_ylim(*ylim)
        ax.set_xlabel("ln N; vertical lines: knots at 5th, 35th, 65th, 95th percentiles")
        ax.set_ylabel("Elasticity (95% CI)")
        ax.set_title(f"{letter}   {title}", loc="left", fontsize=9, pad=5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper right", frameon=False, handlelength=1.4, fontsize=8)
    fig.subplots_adjust(left=0.075, right=0.975, bottom=0.20, top=0.86, wspace=0.30)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(target, dpi=220, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)
    return target


def _fit_constant(fit: dict, term: str = "lnN") -> dict[str, float]:
    index = {name: position for position, name in enumerate(fit["names"])}
    if term not in index:
        raise KeyError(f"fitted annual model does not contain {term!r}")
    position = index[term]
    return {
        "estimate": float(fit["beta"][position]),
        "ci_low": float(fit["ci_low"][position]),
        "ci_high": float(fit["ci_high"][position]),
    }


def _require_estimated(fit: dict, label: str) -> dict:
    if fit.get("status") != "estimated":
        raise RuntimeError(f"published annual specification {label!r} did not converge: {fit.get('status')!r}")
    return fit


def _reestimate(input_path: Path = INPUT) -> None:
    """Estimate all public annual specifications and write runtime results only."""

    RESULTS.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS / "annual_model_summary.csv"
    coeff_path = RESULTS / "annual_coefficients.csv"
    curve_path = RESULTS / "annual_curves_reestimated.csv"
    panel = load_panel(input_path)
    _, weather = resolve_weather(panel)
    positive, zeros = candidate_masks(panel, weather)
    if positive.empty or zeros.empty:
        raise ValueError("annual sample construction returned an empty model")
    p0_pos = _require_estimated(fit_core(positive, weather, "P0_positive"), "P0_positive")
    p0_zero = _require_estimated(fit_core(zeros, weather, "P0_with_zeros"), "P0_with_zeros")
    # The nonlinear sample is the positive candidate with common weather and
    # singleton cities removed, matching the source annual-model construction.
    model = positive.copy()
    knots = np.quantile(model["lnN"].to_numpy(float), [0.05, 0.35, 0.65, 0.95], method="linear")
    nl_fits = {
        model_id: _require_estimated(fit_nonlinear(model, weather, model_id, knots), model_id)
        for model_id in ("L0", "L1", "P1")
    }
    fits = {"P0_positive": p0_pos, "P0_with_zeros": p0_zero, **nl_fits}
    summary = summary_rows(fits)
    safe_write(summary, summary_path)
    coeff = pd.DataFrame(sum((result_rows(f, term_types=f.get("term_types", {})) for f in fits.values()), []))
    safe_write(coeff, coeff_path)
    curves = make_curve_table(model, nl_fits, knots)
    safe_write(curves, curve_path)
    # Alternative public facility series and the share-52 / 2022 checks use
    # the same sample rules and are written to the annual output directory.
    spec_rows = []
    suffixes = ("", "_A", "_B", "_R05", "_R10")
    for suffix in suffixes:
        required = [f"{name}{suffix}" for name in ("Q", "E", "W", "N")]
        missing = [name for name in required if name not in panel]
        if missing:
            raise KeyError(f"published annual facility-series specification {suffix or 'original'!r} lacks columns: {missing}")
        variant = panel.copy()
        if suffix:
            for x in ("Q", "E", "W", "N"):
                variant[x] = numeric(variant[f"{x}{suffix}"])
            variant["A"] = np.divide(variant["Q"], variant["W"], out=np.full(len(variant), np.nan), where=variant["W"].to_numpy(float) != 0)
            variant["I"] = np.divide(variant["Q"], variant["E"], out=np.full(len(variant), np.nan), where=variant["E"].to_numpy(float) != 0)
            variant["lnN"] = np.where(variant["N"].gt(0), np.log(variant["N"]), np.nan)
            variant["lnA"] = np.where(variant["A"].gt(0), np.log(variant["A"]), np.nan)
        pos_v, zero_v = candidate_masks(variant, weather)
        for name, sample in (("P0_positive", pos_v), ("P0_with_zeros", zero_v)):
            f = _require_estimated(fit_core(sample, weather, name), f"{suffix or 'original'}:{name}")
            i = f["names"].index("lnN")
            spec_rows.append({"variant": suffix or "original", "specification": name, "estimate": f["beta"][i], "se": f["se"][i], "ci_low": f["ci_low"][i], "ci_high": f["ci_high"][i], "p_value": f["p_value"][i], "n": f["n"], "cities": f["clusters"], "status": f["status"]})
    for year_rule, sub in (("exclude_2022", panel.loc[panel["year"].ne(2022)].copy()),):
        pos_v, zero_v = candidate_masks(sub, weather)
        for name, sample in (("P0_positive", pos_v), ("P0_with_zeros", zero_v)):
            f = _require_estimated(fit_core(sample, weather, name), f"{year_rule}:{name}")
            i = f["names"].index("lnN")
            spec_rows.append({"variant": year_rule, "specification": name, "estimate": f["beta"][i], "se": f["se"][i], "ci_low": f["ci_low"][i], "ci_high": f["ci_high"][i], "p_value": f["p_value"][i], "n": f["n"], "cities": f["clusters"], "status": f["status"]})
    share_cols = ("share52", "share52_plug")
    missing_share = [name for name in share_cols if name not in panel]
    if missing_share:
        raise KeyError(f"published annual share-52 specification lacks columns: {missing_share}")
    for name, sample in (("P0_positive", positive), ("P0_with_zeros", zeros)):
        sample_share = sample.loc[sample[list(share_cols)].notna().all(axis=1)].copy()
        if sample_share.empty or sample_share["city_key"].nunique() < 2:
            raise ValueError(f"published annual share-52 specification {name!r} has no estimable sample")
        f = _require_estimated(fit_core(sample_share, weather, name, share_cols), f"original_share52:{name}")
        i = f["names"].index("lnN")
        spec_rows.append({"variant": "original_share52", "specification": name, "estimate": f["beta"][i], "se": f["se"][i], "ci_low": f["ci_low"][i], "ci_high": f["ci_high"][i], "p_value": f["p_value"][i], "n": f["n"], "cities": f["clusters"], "status": f["status"]})
    safe_write(pd.DataFrame(spec_rows), RESULTS / "annual_specifications.csv")
    render_figure(
        curves,
        _fit_constant(p0_pos),
        _fit_constant(nl_fits["L0"]),
        _output_file("figS01.png"),
    )


def _render_published_tables() -> None:
    try:
        from .common import render_tables
    except ImportError:
        from common import render_tables  # type: ignore
    render_tables("table03", "tableS13")


def _render_published_figure() -> None:
    curves, ppml_constant, ols_constant = load_published_figure()
    render_figure(curves, ppml_constant, ols_constant, _output_file("figS01.png"))


def run(input_path: Path = INPUT, figures_only: bool = False) -> None:
    """Fit from data by default; redraw the published figure on request."""

    if figures_only:
        _render_published_figure()
    else:
        _reestimate(input_path)
    _render_published_tables()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--figures-only", action="store_true")
    parser.add_argument("--input", type=Path, default=INPUT)
    args = parser.parse_args()
    run(args.input, figures_only=args.figures_only)


if __name__ == "__main__":
    main()

