"""Rebuild Figures 3–5 and 9 from public release inputs.

Figures 4, 5, and 9 are reconstructed from the public annual panel.  Figure
3 reads its two committed public weekly series tables because the underlying
inputs consist of aggregate facility counts.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from common import DATA, OUTPUT, ROOT, finish_figure, render_tables


FIG03_DIR = ROOT / "data" / "figures" / "fig03"
MM = 1 / 25.4
INK, MUTED, GRID, BLUE_LIGHT = "#000000", "#52514e", "#e4e3df", "#cde2fb"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]

WINDOWS = [
    ("continuous_2019_2023", 2019, 2023, 36, "19–23"),
    ("adjacent_2019_2020", 2019, 2020, 39, "19–20"),
    ("adjacent_2020_2021", 2020, 2021, 55, "20–21"),
    ("adjacent_2021_2022", 2021, 2022, 77, "21–22"),
    ("adjacent_2022_2023", 2022, 2023, 93, "22–23"),
    ("continuous_2019_2021", 2019, 2021, 38, "19–21"),
    ("continuous_2020_2022", 2020, 2022, 53, "20–22"),
    ("continuous_2021_2023", 2021, 2023, 73, "21–23"),
]


def _style(ax, grid: str | None = "y") -> None:
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK)
    for label in (*ax.get_xticklabels(), *ax.get_yticklabels()):
        label.set_color(INK)


def _panel(ax, label: str, title: str, x: float = -0.08) -> None:
    ax.set_title(f"{label}   {title}", loc="left", color=INK, pad=5, x=x)


def _read_panel() -> pd.DataFrame:
    path = DATA / "annual_panel.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Expected public annual panel at {path.relative_to(ROOT)}")
    panel = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    required = {"city_key", "city", "province", "year", "A", "N", "I", "Q", "E", "W"}
    missing = sorted(required.difference(panel.columns))
    if missing:
        raise KeyError(f"annual_panel.csv is missing required columns: {missing}")
    numeric = {"year"}
    for scenario in ("original", "A", "B", "R05", "R10"):
        suffix = "" if scenario == "original" else f"_{scenario}"
        numeric.update(f"{base}{suffix}" for base in ("A", "N", "I", "Q", "E", "W"))
    for column in sorted(numeric.intersection(panel.columns)):
        panel[column] = pd.to_numeric(panel[column], errors="coerce")
    panel["year"] = pd.to_numeric(panel["year"], errors="coerce").astype("Int64")
    return panel


def _scenario_columns(panel: pd.DataFrame, scenario: str) -> dict[str, str]:
    """Return the public annual-panel fields used by one facility series."""
    suffix = "" if scenario == "original" else f"_{scenario}"
    columns = {base: f"{base}{suffix}" for base in ("Q", "E", "W", "A", "N", "I")}
    missing = sorted(value for value in columns.values() if value not in panel.columns)
    if missing:
        raise KeyError(
            f"annual_panel.csv lacks public fields for series {scenario!r}: {missing}"
        )
    return columns


def _members(
    panel: pd.DataFrame, start: int, end: int, scenario: str = "original"
) -> pd.Index:
    """Select complete, positive-observation city windows for one series."""
    columns = _scenario_columns(panel, scenario)
    sub = panel.loc[panel["year"].between(start, end)].copy()
    counts = sub.groupby("city_key")["year"].nunique()
    complete = counts.loc[counts.eq(end - start + 1)].index
    sub = sub.loc[sub["city_key"].isin(complete)]
    support = [columns[key] for key in ("Q", "E", "W", "A", "N")]
    valid = sub.groupby("city_key").apply(
        lambda frame: bool(frame[support].gt(0).all().all()),
        include_groups=False,
    )
    return valid.index[valid].sort_values()


def _window_summary(panel: pd.DataFrame) -> pd.DataFrame:
    """Build the compact aggregate summary used to plot Figures 4 and 5."""
    rows: list[dict[str, object]] = []
    for scenario in ("original", "A", "B", "R05", "R10"):
        columns = _scenario_columns(panel, scenario)
        for window_id, start, end, reference_n, label in WINDOWS:
            keys = _members(panel, start, end, scenario)
            endpoint = panel.loc[
                panel["city_key"].isin(keys) & panel["year"].isin([start, end]),
                ["city_key", "year", columns["A"], columns["N"]],
            ]
            first = endpoint.loc[endpoint["year"].eq(start)].set_index("city_key")
            last = endpoint.loc[endpoint["year"].eq(end)].set_index("city_key")
            a_start = float(first[columns["A"]].sum())
            a_end = float(last[columns["A"]].sum())
            n_start = float(first[columns["N"]].sum())
            n_end = float(last[columns["N"]].sum())
            if not (a_start > 0 and a_end > 0 and n_start > 0 and n_end > 0):
                raise ValueError(
                    f"Nonpositive aggregate endpoint for {scenario}/{window_id}"
                )
            rows.append(
                {
                    "scenario": scenario,
                    "window_id": window_id,
                    "window_label": label,
                    "start_year": start,
                    "end_year": end,
                    "original_reference_n": reference_n,
                    "current_rule_n": int(len(keys)),
                    "A_aggregate_percent_change": 100 * (a_end / a_start - 1),
                    "N_aggregate_percent_change": 100 * (n_end / n_start - 1),
                    "I_aggregate_percent_change": 100
                    * ((a_end / n_end) / (a_start / n_start) - 1),
                }
            )
    return pd.DataFrame(rows)


def _series_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    adjusted_path = FIG03_DIR / "adjusted_facilities.csv"
    net_stock_path = FIG03_DIR / "net_stock.csv"
    if not adjusted_path.exists() or not net_stock_path.exists():
        raise FileNotFoundError("Expected data/figures/fig03/adjusted_facilities.csv and net_stock.csv")
    adjusted = pd.read_csv(adjusted_path, encoding="utf-8-sig", low_memory=False, parse_dates=["date"])
    net_stock = pd.read_csv(net_stock_path, encoding="utf-8-sig", low_memory=False, parse_dates=["date"])
    required_adjusted = {"date", "delta", "cumulative_plugs", "facility_A", "facility_B"}
    required_net = {"date", "facility_R05", "facility_R10"}
    if not required_adjusted.issubset(adjusted.columns) or not required_net.issubset(net_stock.columns):
        raise KeyError("Figure 3 network source columns are incomplete")
    return adjusted, net_stock


def _render_fig03(adjusted: pd.DataFrame, net_stock: pd.DataFrame) -> pd.DataFrame:
    import matplotlib.dates as mdates

    increments = adjusted.groupby("date", as_index=True)["delta"].sum().sort_index()
    stocks = adjusted.groupby("date", as_index=True)[["cumulative_plugs", "facility_A", "facility_B"]].sum().sort_index()
    stocks = stocks.join(net_stock.groupby("date")[["facility_R05", "facility_R10"]].sum(), how="outer").sort_index()
    batch = [pd.Timestamp("2021-11-14"), pd.Timestamp("2022-03-13"), pd.Timestamp("2023-02-12")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(160 * MM, 62 * MM), gridspec_kw={"wspace": 0.28})
    ax1.vlines(increments.index, 0, increments.values, color="#b9b8b2", lw=0.6, zorder=2)
    for date in batch:
        if date in increments.index:
            ax1.vlines(date, 0, increments.loc[date], color=COLORS[1], lw=1.6, zorder=3)
    if batch[-1] in increments.index:
        ax1.annotate(f"{batch[-1]:%d %b %Y}\n{increments.loc[batch[-1]]:,.0f}", (batch[-1], increments.loc[batch[-1]]), xytext=(-4, 2), textcoords="offset points", ha="right", va="bottom", fontsize=7, color=INK)
    if batch[0] in increments.index and batch[1] in increments.index:
        ax1.annotate(f"{batch[0]:%d %b %Y}: {increments.loc[batch[0]]:,.0f}\n{batch[1]:%d %b %Y}: {increments.loc[batch[1]]:,.0f}", (batch[0], increments.loc[batch[0]]), xytext=(-4, 4), textcoords="offset points", ha="right", va="bottom", fontsize=7, color=INK)
    median_increment = float(increments.median())
    ax1.axhline(median_increment, color=MUTED, lw=0.6, ls=(0, (3, 2)))
    ax1.text(increments.index[min(3, len(increments) - 1)], float(increments.max()) * 0.88, f"Median week: {median_increment:,.0f}\n(dashed line)", fontsize=7, color=INK, va="bottom")
    ax1.set_ylabel("Network facility increment per week")
    ax1.set_ylim(0, float(increments.max()) * 1.18)
    ax1.xaxis.set_major_locator(mdates.YearLocator(2))
    ax1.xaxis.set_minor_locator(mdates.YearLocator(1))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _style(ax1)
    _panel(ax1, "a", "Weekly recorded increments", x=-0.12)
    labels = {
        "cumulative_plugs": ("Original", COLORS[0], "-"),
        "facility_A": ("A: batch weeks removed", COLORS[1], "-"),
        "facility_B": ("B: all flagged removed", COLORS[2], "-"),
        "facility_R05": ("5% annual retirement", COLORS[3], "--"),
        "facility_R10": ("10% annual retirement", COLORS[4], "--"),
    }
    ends = {column: float(stocks[column].iloc[-1]) / 1000 for column in labels}
    positions: dict[str, float] = {}
    last = -1e9
    for column, value in sorted(ends.items(), key=lambda item: item[1]):
        positions[column] = max(value, last + 2.6)
        last = positions[column]
    for column, (label, color, linestyle) in labels.items():
        series = stocks[column] / 1000
        ax2.plot(series.index, series.values, color=color, lw=1.3 if column == "cumulative_plugs" else 1.0, ls=linestyle, label=label, zorder=3)
        ax2.text(series.index[-1] + pd.Timedelta(days=30), positions[column], f"{series.values[-1]:.1f}", fontsize=7, color=INK, va="center")
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_minor_locator(mdates.YearLocator(1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.set_ylabel("Network facility indicator (thousands)")
    ax2.legend(loc="upper left", handlelength=1.8, frameon=False)
    ax2.set_xlim(stocks.index[0], stocks.index[-1] + pd.Timedelta(days=220))
    _style(ax2)
    _panel(ax2, "b", "Cumulative indicator under five series", x=-0.12)
    finish_figure(fig, "fig03")
    output = stocks.reset_index()
    output.insert(1, "weekly_increment", increments.reindex(output["date"]).to_numpy())
    return output


def _window_row(summary: pd.DataFrame, scenario: str, window_id: str, reference_n: int) -> pd.Series:
    rows = summary.loc[
        summary["scenario"].eq(scenario)
        & summary["window_id"].eq(window_id)
        & summary["original_reference_n"].eq(reference_n)
    ]
    if len(rows) != 1:
        raise ValueError(f"No summary row for {scenario}/{window_id}/{reference_n}")
    return rows.iloc[0]


def _city_change_stats(panel: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for window_id, start, end, reference_n, label in WINDOWS:
        member_keys = _members(panel, start, end)
        sub = panel.loc[panel["city_key"].isin(member_keys) & panel["year"].isin([start, end])].copy()
        first = sub.loc[sub["year"].eq(start)].set_index("city_key")
        last = sub.loc[sub["year"].eq(end)].set_index("city_key")
        joined = first.merge(last, left_index=True, right_index=True, suffixes=("_start", "_end"), how="inner")
        for city_key, row in joined.iterrows():
            record: dict[str, object] = {
                "window_id": window_id,
                "start_year": start,
                "end_year": end,
                "window_label": label,
                "city_key": city_key,
                "city": row["city_start"],
                "province": row["province_start"],
                "n_cities": int(len(member_keys)),
            }
            for variable in ("A", "N", "I"):
                start_value = float(row[f"{variable}_start"])
                end_value = float(row[f"{variable}_end"])
                record[f"{variable}_start"] = start_value
                record[f"{variable}_end"] = end_value
                if start_value > 0 and end_value > 0:
                    record[f"delta_ln{variable}"] = float(np.log(end_value / start_value))
                    record[f"percent_change_{variable}"] = float(100 * (end_value / start_value - 1))
                else:
                    record[f"delta_ln{variable}"] = np.nan
                    record[f"percent_change_{variable}"] = np.nan
            rows.append(record)
    return pd.DataFrame(rows)


def _build_fig04_data(panel: pd.DataFrame, summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    changes = _city_change_stats(panel)
    cohort_keys = _members(panel, 2019, 2023)
    cohort = panel.loc[panel["city_key"].isin(cohort_keys) & panel["year"].between(2019, 2023)]
    yearly = cohort.groupby("year", as_index=False)[["A", "N"]].sum()
    yearly["I"] = yearly["A"] / yearly["N"]
    baseline = yearly.iloc[0][["A", "N", "I"]]
    cohort_index = yearly.copy()
    for variable in ("A", "N", "I"):
        cohort_index[f"{variable}_index"] = 100 * cohort_index[variable] / float(baseline[variable])
    cohort_index.insert(0, "cohort", f"continuous_2019_2023_{len(cohort_keys)}_cities")
    cohort_index.insert(1, "cohort_n_cities", int(len(cohort_keys)))

    bars: list[dict[str, object]] = []
    intensity: list[dict[str, object]] = []
    for window_id, start, end, reference_n, label in WINDOWS:
        row = _window_row(summary, "original", window_id, reference_n)
        bars.append(
            {
                "window_id": window_id,
                "window_label": label,
                "start_year": start,
                "end_year": end,
                "n_cities": int(reference_n),
                "A_aggregate_percent_change": float(row["A_aggregate_percent_change"]),
                "N_aggregate_percent_change": float(row["N_aggregate_percent_change"]),
                "I_aggregate_percent_change": float(row["I_aggregate_percent_change"]),
            }
        )
        city = changes.loc[changes["window_id"].eq(window_id), "percent_change_I"].dropna()
        intensity.append(
            {
                "window_id": window_id,
                "window_label": label,
                "start_year": start,
                "end_year": end,
                "n_cities": int(reference_n),
                "median_city_percent_change_I": float(city.median()),
                "p25_city_percent_change_I": float(city.quantile(0.25)),
                "p75_city_percent_change_I": float(city.quantile(0.75)),
                "network_percent_change_I": float(row["I_aggregate_percent_change"]),
            }
        )
    return cohort_index, pd.DataFrame(bars), pd.DataFrame(intensity)


def _trajectory_points(panel: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    keys = _members(panel, start, end)
    sub = panel.loc[panel["city_key"].isin(keys) & panel["year"].isin([start, end])].copy()
    first = sub.loc[sub["year"].eq(start)].set_index("city_key")
    last = sub.loc[sub["year"].eq(end)].set_index("city_key")
    joined = first[["city", "province", "N", "A"]].merge(last[["N", "A"]], left_index=True, right_index=True, suffixes=("_start", "_end"), how="inner")
    joined["dlnN"] = np.log(joined["N_end"] / joined["N_start"])
    joined["dlnA"] = np.log(joined["A_end"] / joined["A_start"])
    joined["dlnI"] = joined["dlnA"] - joined["dlnN"]
    joined["category"] = np.where(joined["dlnN"] > 0, np.where(joined["dlnA"] > joined["dlnN"], "Faster", np.where(joined["dlnA"] > 0, "Slower", np.where(joined["dlnA"] < 0, "Contraction", "Other"))), "Other")
    joined["start_year"] = start
    joined["end_year"] = end
    joined["city_key"] = joined.index
    return joined.reset_index(drop=True)


def _build_fig09_data(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    trajectory_frames = [_trajectory_points(panel, 2019, 2023), _trajectory_points(panel, 2022, 2023), _trajectory_points(panel, 2020, 2021)]
    trajectories = pd.concat(trajectory_frames, ignore_index=True)
    early = _trajectory_points(panel, 2020, 2021).set_index("city_key")[["category"]].rename(columns={"category": "early_category"})
    late = _trajectory_points(panel, 2022, 2023).set_index("city_key")[["category"]].rename(columns={"category": "late_category"})
    pair = early.join(late, how="inner").reset_index()
    transition = pair.groupby(["late_category", "early_category"], as_index=False).size().rename(columns={"size": "n"})
    transition["n_cities"] = int(len(pair))
    initial = _trajectory_points(panel, 2022, 2023).copy()
    initial["size_group"] = pd.qcut(initial["N_start"], 3, labels=["Lowest", "Middle", "Highest"]).astype(str)
    stats = initial.groupby("size_group", sort=False, as_index=False).agg(
        n_cities=("city_key", "size"),
        dlnI_p25=("dlnI", lambda x: float(x.quantile(0.25))),
        dlnI_median=("dlnI", "median"),
        dlnI_p75=("dlnI", lambda x: float(x.quantile(0.75))),
    )
    initial = initial[["city_key", "N_start", "dlnI", "size_group"]]
    return trajectories, transition, pd.concat([stats.assign(record_type="summary"), initial.assign(record_type="city")], ignore_index=True, sort=False)


def _render_fig09(trajectories: pd.DataFrame, transition: pd.DataFrame, terciles: pd.DataFrame) -> None:
    categories = ["Faster", "Slower", "Contraction", "Other"]
    category_colors = {"Faster": COLORS[0], "Slower": COLORS[1], "Contraction": COLORS[2], "Other": "#b9b8b2"}
    fig = plt.figure(figsize=(160 * MM, 118 * MM))
    axes = [fig.add_axes([0.07, 0.60, 0.38, 0.35]), fig.add_axes([0.58, 0.60, 0.39, 0.35]), fig.add_axes([0.13, 0.11, 0.32, 0.34]), fig.add_axes([0.62, 0.11, 0.33, 0.34])]
    for ax, (start, end, label) in zip(axes[:2], [(2019, 2023, "a"), (2022, 2023, "b")]):
        frame = trajectories.loc[trajectories["start_year"].eq(start) & trajectories["end_year"].eq(end)]
        lim = (min(frame["dlnN"].min(), frame["dlnA"].min()) - 0.3, max(frame["dlnN"].max(), frame["dlnA"].max()) + 0.3)
        ax.plot(lim, lim, color=MUTED, lw=0.6, ls=(0, (3, 2)))
        ax.axhline(0, color=GRID, lw=0.8)
        for category, color in category_colors.items():
            subset = frame.loc[frame["category"].eq(category)]
            ax.scatter(subset["dlnN"], subset["dlnA"], s=13, color=color, edgecolor="white", linewidth=0.5, zorder=3, label=f"{category} ({len(subset)})")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xlabel("Δ ln N (facilities)")
        ax.set_ylabel("Δ ln A (activity)")
        ax.legend(loc="lower right", handletextpad=0.2, borderaxespad=0.2, frameon=False)
        _style(ax, grid=None)
        _panel(ax, label, f"{start}–{end}, {len(frame)} cities", x=-0.1)
    ax = axes[2]
    matrix = transition.pivot(index="late_category", columns="early_category", values="n").reindex(index=categories, columns=categories, fill_value=0).fillna(0).to_numpy(int)
    column_sum = matrix.sum(axis=0)
    share = matrix / np.where(column_sum == 0, 1, column_sum)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f4f3ef", "#2a78d6"])
    ax.imshow(share, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{matrix[i, j]}", ha="center", va="center", fontsize=7.5, color="white" if share[i, j] > 0.55 else INK)
    ax.set_xticks(range(4))
    ax.set_xticklabels([f"{category}\n(n={column_sum[k]})" for k, category in enumerate(categories)], fontsize=7)
    ax.set_yticks(range(4))
    ax.set_yticklabels(categories, fontsize=7.2)
    ax.set_xlabel("Early window, 2020–2021")
    ax.set_ylabel("Late window, 2022–2023")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, colors=INK)
    _panel(ax, "c", f"Category transitions, {int(matrix.sum())} cities", x=-0.3)
    ax = axes[3]
    city = terciles.loc[terciles["record_type"].eq("city")].copy()
    for k, group in enumerate(("Lowest", "Middle", "Highest")):
        values = city.loc[city["size_group"].eq(group), "dlnI"].to_numpy(float)
        q1, median, q3 = np.quantile(values, [0.25, 0.50, 0.75])
        ax.add_patch(matplotlib.patches.FancyBboxPatch((k - 0.22, q1), 0.44, q3 - q1, boxstyle="round,pad=0,rounding_size=0.03", fc="#cde2fb", ec="none", zorder=2))
        ax.hlines(median, k - 0.22, k + 0.22, color=COLORS[0], lw=1.6, zorder=4)
        ax.scatter(k + np.random.default_rng(7 + k).uniform(-0.15, 0.15, len(values)), values, s=6, color=MUTED, alpha=0.6, zorder=3, linewidth=0)
        ax.text(k + 0.27, median, f"{median:.2f}".replace("-", "−"), fontsize=7, color=INK, va="center")
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Lowest", "Middle", "Highest"])
    ax.set_xlabel("Tercile of 2022 facility indicator (31 cities each)")
    ax.set_ylabel("Δ ln I, 2022–2023")
    ax.set_ylim(-3.5, 3.5)
    _style(ax)
    _panel(ax, "d", "Intensity change by initial scale", x=-0.12)
    finish_figure(fig, "fig09")


def _render_fig04(cohort: pd.DataFrame, bars: pd.DataFrame, intensity: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(160 * MM, 92 * MM))
    ax1 = fig.add_axes([0.075, 0.14, 0.27, 0.74])
    ax2 = fig.add_axes([0.47, 0.60, 0.51, 0.30])
    ax3 = fig.add_axes([0.47, 0.14, 0.51, 0.30])
    for variable, color, name in (("N", COLORS[1], "Facilities (N)"), ("A", COLORS[0], "Activity (A)"), ("I", COLORS[2], "Intensity (I)")):
        ax1.plot(cohort["year"], cohort[f"{variable}_index"], color=color, lw=1.4, marker="o", ms=3, mec="white", mew=0.6)
        ax1.text(2023.15, float(cohort.loc[cohort["year"].eq(2023), f"{variable}_index"].iloc[0]), f"{name}\n{float(cohort.loc[cohort['year'].eq(2023), f'{variable}_index'].iloc[0]):.0f}", fontsize=7, color=INK, va="center")
    ax1.axhline(100, color=MUTED, lw=0.5, ls=(0, (3, 2)))
    ax1.set_xticks(range(2019, 2024))
    ax1.set_xlim(2018.7, 2024.6)
    ax1.set_ylabel("Index (2019 = 100)")
    _style(ax1)
    _panel(
        ax1,
        "a",
        f"Fixed cohort: {int(cohort['cohort_n_cities'].iloc[0])} cities",
        x=-0.22,
    )

    x = np.arange(len(bars))
    ax2.bar(x - 0.19, bars["N_aggregate_percent_change"], width=0.36, color=COLORS[1], label="Facilities (ΔN)", edgecolor="white", linewidth=0.5)
    ax2.bar(x + 0.19, bars["A_aggregate_percent_change"], width=0.36, color=COLORS[0], label="Activity (ΔA)", edgecolor="white", linewidth=0.5)
    ax2.axhline(0, color=INK, lw=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels([])
    ax2.set_ylabel("Change (%)")
    ax2.legend(loc="upper right", handlelength=1, ncol=2, frameon=False)
    ax2.axvline(0.5, color=GRID, lw=0.8)
    ax2.axvline(4.5, color=GRID, lw=0.8)
    ax2.set_ylim(0, 330)
    _style(ax2)
    _panel(ax2, "b", "Change in summed facilities and activity", x=-0.1)

    ax3.vlines(x, intensity["p25_city_percent_change_I"], intensity["p75_city_percent_change_I"], color=BLUE_LIGHT, lw=5)
    ax3.scatter(x, intensity["median_city_percent_change_I"], s=16, color=COLORS[0], zorder=3, label="Median city (IQR)", edgecolor="white", linewidth=0.6)
    ax3.scatter(x, intensity["network_percent_change_I"], s=22, marker="D", color=INK, zorder=4, label="Network, facility-weighted", edgecolor="white", linewidth=0.6)
    ax3.axhline(0, color=INK, lw=0.6)
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"{row.window_label}\n{int(row.n_cities)} cities" for row in intensity.itertuples()], fontsize=7)
    ax3.set_ylim(-80, 185)
    ax3.set_ylabel("Change (%)")
    ax3.legend(loc="lower right", handlelength=1, ncol=2, bbox_to_anchor=(1.0, 1.0), borderaxespad=0.1, frameon=False)
    ax3.axvline(0.5, color=GRID, lw=0.8)
    ax3.axvline(4.5, color=GRID, lw=0.8)
    _style(ax3)
    _panel(ax3, "c", "Intensity change", x=-0.1)
    finish_figure(fig, "fig04")


def _build_fig05_data(summary: pd.DataFrame) -> pd.DataFrame:
    order = [WINDOWS[0], WINDOWS[5], WINDOWS[6], WINDOWS[7], WINDOWS[1], WINDOWS[2], WINDOWS[3], WINDOWS[4]]
    rows: list[dict[str, object]] = []
    for scenario in ("original", "A", "B", "R05", "R10"):
        for window_id, start, end, reference_n, label in order:
            row = _window_row(summary, scenario, window_id, reference_n)
            rows.append(
                {
                    "scenario": scenario,
                    "window_id": window_id,
                    "window_label": label,
                    "start_year": start,
                    "end_year": end,
                    "original_reference_n": reference_n,
                    "current_rule_n": int(row.get("current_rule_n", reference_n)),
                    "I_aggregate_percent_change": float(row["I_aggregate_percent_change"]),
                }
            )
    return pd.DataFrame(rows)


def _render_fig05(values: pd.DataFrame) -> None:
    order = [WINDOWS[0], WINDOWS[5], WINDOWS[6], WINDOWS[7], WINDOWS[1], WINDOWS[2], WINDOWS[3], WINDOWS[4]]
    series = [("original", "Original", "o"), ("A", "A: batch weeks removed", "s"), ("B", "B: all flagged removed", "^"), ("R05", "5% annual retirement", "v"), ("R10", "10% annual retirement", "D")]
    fig, ax = plt.subplots(figsize=(160 * MM, 66 * MM))
    ys = np.arange(len(order))[::-1].astype(float)
    ys[4:] -= 0.6
    ys[1:4] -= 0.3
    for (window_id, start, end, reference_n, label), y in zip(order, ys):
        row = values.loc[values["window_id"].eq(window_id)]
        vals = [float(row.loc[row["scenario"].eq(scenario), "I_aggregate_percent_change"].iloc[0]) for scenario, _, _ in series]
        ax.hlines(y, min(vals), max(vals), color=GRID, lw=3, zorder=1)
        for (scenario, _, marker), value, color in zip(series, vals, COLORS):
            ax.scatter(value, y, marker=marker, s=26, color=color, edgecolor="white", linewidth=0.6, zorder=4 if scenario == "original" else 3)
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_yticks(ys)
    ax.set_yticklabels(
        [f"{label} ({reference_n} cities)" for _, _, _, reference_n, label in order]
    )
    ax.text(-60.5, ys[0] + 0.55, "Five-year", fontsize=7.2, color=INK, ha="left")
    ax.text(-60.5, ys[1] + 0.55, "Three-year", fontsize=7.2, color=INK, ha="left")
    ax.text(-60.5, ys[4] + 0.55, "Single-year", fontsize=7.2, color=INK, ha="left")
    ax.set_xlim(-61, 8)
    ax.set_xlabel("Change in facility-weighted network intensity (%)")
    ax.legend(
        handles=[Line2D([], [], marker=marker, ls="", color=color, mec="white", ms=5.5, label=label) for (scenario, label, marker), color in zip(series, COLORS)],
        loc="lower left",
        ncol=1,
        bbox_to_anchor=(0.0, 0.02),
        frameon=False,
    )
    _style(ax, grid="x")
    fig.subplots_adjust(left=0.2, right=0.98, top=0.93, bottom=0.15)
    finish_figure(fig, "fig05")


def main() -> None:
    panel = _read_panel()
    summary = _window_summary(panel)
    adjusted, net_stock = _series_tables()
    series_network = _render_fig03(adjusted, net_stock)
    cohort, bars, intensity = _build_fig04_data(panel, summary)
    changes = _city_change_stats(panel)
    values = _build_fig05_data(summary)
    trajectories, transition, terciles = _build_fig09_data(panel)
    target03 = OUTPUT / "data" / "figures" / "fig03"
    target04 = OUTPUT / "data" / "figures" / "fig04"
    target05 = OUTPUT / "data" / "figures" / "fig05"
    target09 = OUTPUT / "data" / "figures" / "fig09"
    target03.mkdir(parents=True, exist_ok=True)
    target04.mkdir(parents=True, exist_ok=True)
    target05.mkdir(parents=True, exist_ok=True)
    target09.mkdir(parents=True, exist_ok=True)
    series_network.to_csv(target03 / "registration_network.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(target04 / "window_summary.csv", index=False, encoding="utf-8-sig")
    cohort.to_csv(target04 / "cohort_index.csv", index=False, encoding="utf-8-sig")
    bars.to_csv(target04 / "growth_window_bars.csv", index=False, encoding="utf-8-sig")
    intensity.to_csv(target04 / "growth_window_intensity.csv", index=False, encoding="utf-8-sig")
    changes.to_csv(target04 / "growth_window_city_changes.csv", index=False, encoding="utf-8-sig")
    values.to_csv(target05 / "five_series_window_values.csv", index=False, encoding="utf-8-sig")
    trajectories.to_csv(target09 / "trajectory_points.csv", index=False, encoding="utf-8-sig")
    transition.to_csv(target09 / "transition_matrix.csv", index=False, encoding="utf-8-sig")
    terciles.to_csv(target09 / "initial_scale_terciles.csv", index=False, encoding="utf-8-sig")
    _render_fig04(cohort, bars, intensity)
    _render_fig05(values)
    _render_fig09(trajectories, transition, terciles)
    render_tables("table02", "tableS04", "tableS05", "tableS06", "tableS07")
    print(f"fig03: {len(series_network)} weekly rows; fig04: {len(bars)} windows, {len(cohort)} cohort rows; fig05: {len(values)} series-window rows; fig09: {len(trajectories)} trajectory rows")


if __name__ == "__main__":
    main()
