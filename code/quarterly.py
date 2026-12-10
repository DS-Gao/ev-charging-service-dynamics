"""Estimate quarterly distributed-lag models and render published Figure 6.

By default this entry point refits the public quarterly specifications from
``data/quarterly_panel.csv`` and writes runtime-only paths plus
``output/fig06.png``.  The ``--figures-only`` path instead reads the
compact published Figure 6 data in ``data/figures/fig06`` and redraws the same
named figure without fitting.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import stats

try:
    from ._models import fe_design, fit_ppml, numeric, read_csv, safe_write
except ImportError:
    from _models import fe_design, fit_ppml, numeric, read_csv, safe_write


HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]
DATA = ROOT / "data"
OUTPUT = ROOT / "output"
RESULTS = OUTPUT / "quarterly"
FIGURE_DIR = DATA / "figures" / "fig06"
INPUT = DATA / "quarterly_panel.csv"
PUBLISHED_FIGURE_SOURCE = FIGURE_DIR / "published_figure_6.csv"


def load_panel(path: Path = INPUT) -> pd.DataFrame:
    frame = read_csv(path).copy()
    required = {"city_key", "province", "year", "quarter_num", "Q", "E", "W", "quarter_period_ordinal"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"quarterly_panel.csv missing required columns: {missing}")
    frame["city_key"] = frame["city_key"].astype(str)
    frame["province"] = frame["province"].astype(str)
    for col in ("year", "quarter_num", "quarter_period_ordinal", "Q", "E", "W"):
        frame[col] = numeric(frame[col])
    frame["year"] = frame["year"].astype("Int64")
    frame["quarter_num"] = frame["quarter_num"].astype("Int64")
    frame["quarter_period_ordinal"] = frame["quarter_period_ordinal"].astype("Int64")
    if "quarter" not in frame:
        frame["quarter"] = frame["year"].astype(str) + "Q" + frame["quarter_num"].astype(str)
    if frame.duplicated(["city_key", "quarter_period_ordinal"]).any():
        raise ValueError("quarterly_panel.csv must be unique on city_key-quarter_period_ordinal")
    frame = frame.sort_values(["city_key", "quarter_period_ordinal"], kind="stable").reset_index(drop=True)
    frame.insert(0, "panel_source_row", np.arange(len(frame), dtype=int))
    return frame


def series_columns(frame: pd.DataFrame, suffix: str) -> tuple[str, str, str, str]:
    names = {x: f"{x}{suffix}" for x in ("Q", "E", "W", "N")}
    if suffix == "":
        # N is normally already present but derive it from E/W if it is not.
        if "N" not in frame:
            frame["N"] = np.divide(frame["E"], frame["W"], out=np.full(len(frame), np.nan), where=frame["W"].to_numpy(float) != 0)
    missing = [x for x in names.values() if x not in frame]
    if missing:
        raise KeyError(f"quarterly panel lacks series {suffix}: {missing}")
    return names["Q"], names["E"], names["W"], names["N"]


def exact_lags(frame: pd.DataFrame, n_col: str, max_lag: int) -> pd.DataFrame:
    out = frame.copy()
    for lag in range(1, max_lag + 1):
        lagged = frame[["city_key", "quarter_period_ordinal", n_col]].copy()
        lagged["quarter_period_ordinal"] = lagged["quarter_period_ordinal"] + lag
        lagged = lagged.rename(columns={n_col: f"N_lag{lag}"})
        out = out.merge(lagged, on=["city_key", "quarter_period_ordinal"], how="left", validate="one_to_one")
    return out


def iter_fe_cleanup(frame: pd.DataFrame) -> pd.DataFrame:
    """Remove all-zero and singleton city/quarter FE groups until stable."""

    work = frame.copy()
    for _ in range(50):
        city = work.groupby("city_key")["Q_model"].agg(size="size", total="sum")
        quarter = work.groupby("quarter_period_ordinal")["Q_model"].agg(size="size", total="sum")
        bad_city = set(city.index[city["total"].eq(0) | city["size"].eq(1)])
        bad_quarter = set(quarter.index[quarter["total"].eq(0) | quarter["size"].eq(1)])
        if not bad_city and not bad_quarter:
            return work
        work = work.loc[~work["city_key"].isin(bad_city) & ~work["quarter_period_ordinal"].isin(bad_quarter)].copy()
    raise RuntimeError("iterative city/quarter FE cleanup did not stabilize")


def build_support(panel: pd.DataFrame, suffix: str, lag_length: int, controls: Sequence[str] = ()) -> pd.DataFrame:
    q_col, e_col, w_col, n_col = series_columns(panel, suffix)
    frame = exact_lags(panel, n_col, lag_length)
    frame["Q_model"] = numeric(frame[q_col])
    frame["W_model"] = numeric(frame[w_col])
    frame["N_model"] = numeric(frame[n_col])
    frame["candidate"] = frame["Q_model"].notna() & frame["Q_model"].ge(0) & frame["W_model"].gt(0) & frame["N_model"].gt(0)
    for lag in range(1, lag_length + 1):
        frame["candidate"] &= frame[f"N_lag{lag}"].gt(0)
    if controls:
        frame["candidate"] &= frame[list(controls)].notna().all(axis=1)
    cand = frame.loc[frame["candidate"]].copy()
    if cand.empty:
        raise ValueError(f"no quarterly candidate rows for suffix={suffix!r}, L={lag_length}")
    cand["city_q_sum"] = cand.groupby("city_key")["Q_model"].transform("sum")
    cand = cand.loc[cand["city_q_sum"].gt(0)].copy()
    cand["x0"] = np.log(cand["N_model"].astype(float))
    for lag in range(1, lag_length + 1):
        cand[f"x{lag}"] = np.log(cand[f"N_lag{lag}"].astype(float))
    cand["Q_model"] = cand["Q_model"].astype(float)
    cand["W_model"] = cand["W_model"].astype(float)
    return iter_fe_cleanup(cand)


def dynamic_fit(frame: pd.DataFrame, lag_length: int, controls: Sequence[str] = (), model_id: str = "D") -> tuple[dict, pd.DataFrame]:
    # Reparameterize level lags as the persistent-level path c_h.  The last
    # level x_L is theta and each adjacent difference is delta_h.
    regs = [f"x{lag_length}"]
    frame = frame.copy()
    for h in range(lag_length):
        col = f"delta{h}"
        frame[col] = frame[f"x{h}"] - frame[f"x{h+1}"]
        regs.append(col)
    regs.extend(controls)
    X, names, types = fe_design(frame, regs, ["city_key", "quarter_period_ordinal"])
    fit = fit_ppml(frame["Q_model"], X, names, np.log(frame["W_model"]), frame["city_key"], model_id=model_id)
    fit["term_types"] = types
    fit["lag_length"] = lag_length
    fit["controls"] = list(controls)
    idx = {x: i for i, x in enumerate(names)}
    path_labels = [f"c{h}" for h in range(lag_length + 1)]
    path_vectors = []
    for h in range(lag_length + 1):
        v = np.zeros(len(names))
        if h < lag_length:
            v[idx[f"delta{h}"]] = 1.0
        else:
            v[idx[f"x{lag_length}"]] = 1.0
        path_vectors.append(v)
    T = np.vstack(path_vectors)
    cov = T @ fit["covariance"] @ T.T
    est = T @ fit["beta"]
    se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    critical = fit["critical_t"]
    pval = 2 * stats.t.sf(np.abs(np.divide(est, se, out=np.full_like(est, np.nan), where=se > 0)), fit["df"])
    path = pd.DataFrame({"model_id": model_id, "series_suffix": "", "lag_length": lag_length, "h": range(lag_length + 1), "path_term": path_labels, "estimate": est, "se": se, "ci_low": est - critical * se, "ci_high": est + critical * se, "p_value_vs_zero": pval, "n": fit["n"], "cities": fit["clusters"], "clusters": fit["clusters"], "df": fit["df"], "rank": fit["rank"], "controls": "+".join(controls), "status": fit["status"], "definition": "conditional weekly activity elasticity after a stipulated persistent facility-level change; not cumulative or causal"})
    fit["path_estimate"], fit["path_covariance"], fit["path_se"] = est, cov, se
    return fit, path


def run_specs(panel: pd.DataFrame) -> pd.DataFrame:
    outputs = []
    # All five supplied facility series are published specifications.  They
    # must either be estimated or fail loudly; none is silently omitted.
    suffixes = ("", "_A", "_B", "_R05", "_R10")
    for suffix in suffixes:
        required = [f"{name}{suffix}" for name in ("Q", "E", "W", "N")]
        missing = [name for name in required if name not in panel]
        if missing:
            raise KeyError(f"published quarterly facility-series specification {suffix or 'original'!r} lacks columns: {missing}")
        # L3 is the primary dynamic specification. L6/L8 are supplementary
        # path checks used by the quarterly table.
        for lag in (1, 3, 6, 8):
            support = build_support(panel, suffix, lag)
            fit, path = dynamic_fit(support, lag, model_id=f"series{suffix or '_original'}_L{lag}")
            if fit.get("status") != "estimated":
                raise RuntimeError(
                    f"published quarterly specification {suffix or 'original'}:L{lag} "
                    f"did not converge: {fit.get('status')!r}"
                )
            path["series_suffix"] = suffix or "original"
            outputs.append(path)
    # The supplied share-52 controls form a separate published specification;
    # absence or failed estimation must be visible rather than silently skipped.
    share_cols = [c for c in ("share52", "share52_plug") if c in panel.columns]
    if not share_cols:
        raise KeyError("published quarterly share-52 specification lacks share52 or share52_plug")
    support = build_support(panel, "", 3, share_cols)
    fit, path = dynamic_fit(support, 3, share_cols, model_id="original_share52_L3")
    if fit.get("status") != "estimated":
        raise RuntimeError(f"published quarterly share-52 specification did not converge: {fit.get('status')!r}")
    path["series_suffix"] = "original_share52"
    outputs.append(path)
    return pd.concat(outputs, ignore_index=True)


def _output_file(filename: str) -> Path:
    return OUTPUT / filename


def _published_panel(frame: pd.DataFrame, *, lag_length: int) -> pd.DataFrame:
    required = {"panel", "lag_length", "h", "estimate", "ci_low", "ci_high", "n", "cities"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise KeyError(f"published Figure 6 source lacks columns: {missing}")
    work = frame.copy()
    for column in ("lag_length", "h", "estimate", "ci_low", "ci_high", "n", "cities"):
        work[column] = numeric(work[column])
    panel = work.loc[work["lag_length"].eq(lag_length)].sort_values("h").copy()
    if len(panel) != lag_length + 1 or panel["h"].duplicated().any():
        raise ValueError(f"published Figure 6 L={lag_length} panel has an invalid path grid")
    if panel["h"].tolist() != list(range(lag_length + 1)):
        raise ValueError(f"published Figure 6 L={lag_length} panel has nonconsecutive horizons")
    if not np.isfinite(panel[["estimate", "ci_low", "ci_high", "n", "cities"]].to_numpy(float)).all():
        raise ValueError(f"published Figure 6 L={lag_length} panel has non-finite values")
    if panel["n"].nunique() != 1 or panel["cities"].nunique() != 1:
        raise ValueError(f"published Figure 6 L={lag_length} panel has inconsistent support")
    return panel


def load_published_paths() -> dict[int, pd.DataFrame]:
    """Read and structurally validate the three published Figure 6 panels."""

    source = read_csv(PUBLISHED_FIGURE_SOURCE)
    return {
        3: _published_panel(source, lag_length=3),
        6: _published_panel(source, lag_length=6),
        8: _published_panel(source, lag_length=8),
    }


def fitted_panels(paths: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """Convert fresh distributed-lag output into the three Figure 6 panels."""

    required = {"series_suffix", "lag_length", "h", "estimate", "ci_low", "ci_high", "n", "cities"}
    missing = sorted(required - set(paths.columns))
    if missing:
        raise KeyError(f"fresh quarterly output lacks columns: {missing}")
    panels: dict[int, pd.DataFrame] = {}
    for panel, lag_length in zip("abc", (3, 6, 8)):
        block = paths.loc[
            paths["series_suffix"].astype(str).eq("original") & numeric(paths["lag_length"]).eq(lag_length),
            ["h", "estimate", "ci_low", "ci_high", "n", "cities"],
        ].copy()
        block.insert(0, "panel", panel)
        block.insert(1, "lag_length", lag_length)
        panels[lag_length] = _published_panel(block, lag_length=lag_length)
    return panels


def render_figure(panels: dict[int, pd.DataFrame], path: Path | None = None) -> Path:
    """Render the three Figure 6 panels from published or freshly fitted paths."""

    import matplotlib.pyplot as plt

    target = _output_file("fig06.png") if path is None else path.resolve()
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(160 / 25.4, 62 / 25.4),
        dpi=220,
        sharey=True,
        gridspec_kw={"width_ratios": [5, 7, 9], "wspace": 0.14},
    )
    for ax, lag_length, letter in zip(axes, (3, 6, 8), "abc"):
        panel = panels[lag_length]
        n = int(panel["n"].iloc[0])
        cities = int(panel["cities"].iloc[0])
        ax.axhline(1.0, color="#52514e", lw=0.7, ls=(0, (4, 3)), zorder=1)
        ax.fill_between(panel["h"].to_numpy(float), panel["ci_low"].to_numpy(float), panel["ci_high"].to_numpy(float), color="#cde2fb", lw=0, zorder=2)
        ax.plot(panel["h"].to_numpy(float), panel["estimate"].to_numpy(float), color="#2a78d6", lw=1.6, zorder=3)
        ax.scatter(panel["h"].to_numpy(float), panel["estimate"].to_numpy(float), s=20, color="#2a78d6", edgecolor="white", linewidth=0.8, zorder=4)
        ax.set_xticks(range(lag_length + 1))
        ax.set_xlim(-0.4, lag_length + 0.4)
        ax.set_ylim(0, 1.25)
        ax.grid(axis="y", color="#e4e3df", lw=0.5, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(length=2.5)
        ax.set_title(f"{letter}   $L={lag_length}$\n{cities} cities, {n:,} city-quarters", loc="left", fontsize=9, pad=4, linespacing=1.3)
        ax.set_xlabel("Quarters after facility change ($h$)")
        last = panel.iloc[-1]
        ax.annotate(f"{float(last['estimate']):.2f}", (float(last["h"]), float(last["estimate"])), xytext=(-2, -11), textcoords="offset points", ha="right", fontsize=8)
    axes[0].set_ylabel("Cumulative elasticity $c_h^{(L)}$")
    axes[0].text(0.0, 1.02, "Unit elasticity", fontsize=8, va="bottom")
    fig.subplots_adjust(left=0.095, right=0.995, top=0.82, bottom=0.19)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(target, dpi=220, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)
    return target


def _reestimate(input_path: Path = INPUT) -> None:
    """Estimate public quarterly specifications and write runtime results only."""

    panel = load_panel(input_path)
    paths = run_specs(panel)
    safe_write(paths, RESULTS / "quarterly_paths_reestimated.csv")
    render_figure(fitted_panels(paths), _output_file("fig06.png"))


def _render_published_table() -> None:
    try:
        from .common import render_tables
    except ImportError:
        from common import render_tables  # type: ignore
    render_tables("tableS16")


def _render_published_figure() -> None:
    render_figure(load_published_paths(), _output_file("fig06.png"))


def run(input_path: Path = INPUT, figures_only: bool = False) -> None:
    """Fit from data by default; redraw the published figure on request."""

    if figures_only:
        _render_published_figure()
    else:
        _reestimate(input_path)
    _render_published_table()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--figures-only", action="store_true")
    parser.add_argument("--input", type=Path, default=INPUT)
    args = parser.parse_args()
    run(args.input, figures_only=args.figures_only)


if __name__ == "__main__":
    main()

