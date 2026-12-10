"""Rebuild Figures 11 and 12 from public release inputs.

Figure 11 decomposes the change in facility-weighted intensity into the
within-city and facility-share terms. Figure 12 maps the city-level change
between 2022 and 2023 and summarizes it by region. Both figures are
reconstructed only from the public annual panel and public city boundaries.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon
import numpy as np
import pandas as pd

from common import DATA, OUTPUT, ROOT, finish_figure, render_tables


MM = 1 / 25.4
INK, MUTED, GRID = "#000000", "#52514e", "#e4e3df"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]

EAST = ["北京", "天津", "河北", "上海", "江苏", "浙江", "福建", "山东", "广东", "海南"]
CENTRAL = ["山西", "安徽", "江西", "河南", "湖北", "湖南"]
NORTHEAST = ["辽宁", "吉林", "黑龙江"]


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
    required = {"city_key", "city", "province", "year", "admin_code", "A", "N", "I", "Q", "E", "W"}
    missing = sorted(required.difference(panel.columns))
    if missing:
        raise KeyError(f"annual_panel.csv is missing required columns: {missing}")
    for column in panel.columns:
        if column in {"city_key", "city", "province"}:
            continue
        if column in {"year", "admin_code", "Q", "E", "W", "A", "N", "I"} or any(column.startswith(f"{base}_") for base in ("Q", "E", "W", "A", "N", "I")):
            panel[column] = pd.to_numeric(panel[column], errors="coerce")
    panel["year"] = pd.to_numeric(panel["year"], errors="coerce").astype("Int64")
    return panel


def _scenario_columns(panel: pd.DataFrame, scenario: str) -> dict[str, str] | None:
    suffix = "" if scenario == "original" else f"_{scenario}"
    columns = {base: f"{base}{suffix}" for base in ("Q", "E", "W", "A", "N", "I")}
    if all(value in panel.columns for value in columns.values()):
        return columns
    return None


def _members(panel: pd.DataFrame, start: int, end: int, scenario: str) -> tuple[pd.Index, dict[str, str]]:
    columns = _scenario_columns(panel, scenario)
    if columns is None:
        raise KeyError(f"annual_panel.csv lacks the suffixed fields required for series {scenario!r}")
    sub = panel.loc[panel["year"].between(start, end)].copy()
    counts = sub.groupby("city_key")["year"].nunique()
    complete = counts.loc[counts.eq(end - start + 1)].index
    sub = sub.loc[sub["city_key"].isin(complete)]
    support = [columns[key] for key in ("Q", "E", "W", "A", "N")]
    valid = sub.groupby("city_key").apply(lambda frame: bool(frame[support].gt(0).all().all()), include_groups=False)
    return valid.index[valid].sort_values(), columns


def _decomposition(panel: pd.DataFrame, start: int, end: int, scenario: str) -> tuple[pd.DataFrame, dict[str, object]]:
    keys, columns = _members(panel, start, end, scenario)
    sub = panel.loc[panel["city_key"].isin(keys) & panel["year"].isin([start, end])].copy()
    first = sub.loc[sub["year"].eq(start)].set_index("city_key")
    last = sub.loc[sub["year"].eq(end)].set_index("city_key")
    left = first[["city", "province", "admin_code", columns["A"], columns["N"], columns["I"]]].rename(columns={columns[k]: f"{k}_start" for k in ("A", "N", "I")})
    right = last[[columns["A"], columns["N"], columns["I"]]].rename(columns={columns[k]: f"{k}_end" for k in ("A", "N", "I")})
    joined = left.join(right, how="inner")
    joined["w_start"] = joined["N_start"] / joined["N_start"].sum()
    joined["w_end"] = joined["N_end"] / joined["N_end"].sum()
    joined["within_original_units"] = ((joined["w_start"] + joined["w_end"]) / 2) * (joined["I_end"] - joined["I_start"])
    joined["weight_original_units"] = ((joined["I_start"] + joined["I_end"]) / 2) * (joined["w_end"] - joined["w_start"])
    joined["net_original_units"] = joined["within_original_units"] + joined["weight_original_units"]
    joined["window_id"] = f"adjacent_{start}_{end}"
    joined["start_year"] = start
    joined["end_year"] = end
    joined["scenario"] = scenario
    joined["city_key"] = joined.index
    result = joined.reset_index(drop=True)
    start_intensity = float(joined["A_start"].sum() / joined["N_start"].sum())
    end_intensity = float(joined["A_end"].sum() / joined["N_end"].sum())
    within = float(joined["within_original_units"].sum())
    weight = float(joined["weight_original_units"].sum())
    aggregate = {
        "scenario": scenario,
        "window_id": f"adjacent_{start}_{end}",
        "start_year": start,
        "end_year": end,
        "support_type": "reselected_current_rule",
        "n_cities": int(len(joined)),
        "I_aggregate_start": start_intensity,
        "I_aggregate_end": end_intensity,
        "within_original_units": within,
        "weight_original_units": weight,
        "net_original_units": float(within + weight),
        "within_index_points": float(100 * within / start_intensity),
        "weight_index_points": float(100 * weight / start_intensity),
        "net_index_points": float(100 * (within + weight) / start_intensity),
        "I_percent_change": float(100 * (end_intensity / start_intensity - 1)),
        "identity_error": float(within + weight - (end_intensity - start_intensity)),
    }
    return result, aggregate


def _boundary_path() -> Path:
    path = DATA / "city_boundaries.geojson"
    if not path.is_file():
        raise FileNotFoundError(
            f"Expected public boundary file at {path.relative_to(ROOT)}"
        )
    return path


def _boundary_labels() -> dict[str, str]:
    try:
        features = json.loads(_boundary_path().read_text(encoding="utf-8")).get("features", [])
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    labels: dict[str, str] = {}
    for feature in features:
        props = feature.get("properties") or {}
        code = _norm_code(props.get("adcode", props.get("admin_code", props.get("city_adcode"))))
        label = props.get("name_en") or props.get("name_en_short") or props.get("name")
        if code and label:
            labels[code] = str(label)
    return labels


def _norm_code(value: object) -> str:
    if pd.isna(value):
        return ""
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return str(value)


def _region(province: object) -> str:
    value = str(province)
    if any(value.startswith(item) for item in EAST):
        return "East"
    if any(value.startswith(item) for item in CENTRAL):
        return "Central"
    if any(value.startswith(item) for item in NORTHEAST):
        return "Northeast"
    return "West"


def _spatial_table(panel: pd.DataFrame) -> pd.DataFrame:
    keys, columns = _members(panel, 2022, 2023, "original")
    sub = panel.loc[panel["city_key"].isin(keys) & panel["year"].isin([2022, 2023])].copy()
    first = sub.loc[sub["year"].eq(2022)].set_index("city_key")
    last = sub.loc[sub["year"].eq(2023)].set_index("city_key")
    joined = first[["city", "province", "admin_code", "A", "N", "I", "Q", "E", "W"]].merge(
        last[["A", "N", "I", "Q", "E", "W"]], left_index=True, right_index=True, suffixes=("_start", "_end"), how="inner"
    )
    result = joined.reset_index().rename(columns={"index": "city_key"})
    result["window_id"] = "adjacent_2022_2023"
    result["start_year"] = 2022
    result["end_year"] = 2023
    result["x_delta_lnN"] = np.log(result["N_end"] / result["N_start"])
    result["y_delta_lnA"] = np.log(result["A_end"] / result["A_start"])
    result["dI_delta_lnI"] = np.log(result["I_end"] / result["I_start"])
    result["growth_regime"] = np.where(result["x_delta_lnN"] > 0, np.where(result["y_delta_lnA"] > result["x_delta_lnN"], "faster_activity", np.where(result["y_delta_lnA"] > 0, "slower_activity", "contraction")), "other")
    result["region"] = result["province"].map(_region)
    result["map_geometry_key"] = result["admin_code"].map(_norm_code)
    return result


def _polygons(feature: dict) -> list[np.ndarray]:
    geometry = feature.get("geometry") or {}
    coordinates = geometry.get("coordinates", [])
    polygons = [coordinates] if geometry.get("type") == "Polygon" else coordinates if geometry.get("type") == "MultiPolygon" else []
    return [np.asarray(poly[0], dtype=float) for poly in polygons if poly and len(poly[0]) > 2]


def _render_fig11(city: pd.DataFrame, aggregate: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(160 * MM, 96 * MM))
    axes = [fig.add_axes([0.15, 0.19, 0.25, 0.62]), fig.add_axes([0.54, 0.19, 0.25, 0.62]), fig.add_axes([0.87, 0.19, 0.12, 0.62])]

    for ax, (window_id, letter, title) in zip(axes[:2], [("adjacent_2020_2021", "a", "2020–2021"), ("adjacent_2022_2023", "b", "2022–2023")]):
        rows = city.loc[(city["scenario"].eq("original")) & city["window_id"].eq(window_id)].copy()
        base = float(aggregate.loc[(aggregate["scenario"].eq("original")) & aggregate["window_id"].eq(window_id), "I_aggregate_start"].iloc[0])
        for component in ("within", "weight", "net"):
            rows[component] = rows[f"{component}_original_units"] / base * 100
        rows = rows.sort_values("net")
        top = pd.concat([rows.tail(5)[::-1], rows.head(5)[::-1]])
        rest = rows.drop(top.index)
        positive = rest.loc[rest["net"] > 0]
        negative = rest.loc[rest["net"] <= 0]
        labels = []
        values = []
        for frame in (rows.tail(5)[::-1],):
            labels.extend(frame["label"].tolist())
            values.extend(frame["net"].tolist())
        labels.extend([f"Other cities (+, {len(positive)})", f"Other cities (−, {len(negative)})"])
        values.extend([float(positive["net"].sum()), float(negative["net"].sum())])
        for frame in (rows.head(5)[::-1],):
            labels.extend(frame["label"].tolist())
            values.extend(frame["net"].tolist())
        display = rows.copy()
        display_rows = []
        for label, value in zip(labels, values):
            if label.startswith("Other cities"):
                subset = positive if "+" in label else negative
                display_rows.append((label, value, float(subset["within"].sum()), float(subset["weight"].sum())))
            else:
                hit = rows.loc[rows["label"].eq(label)].iloc[0]
                display_rows.append((label, value, float(hit["within"]), float(hit["weight"])))
        yy = np.arange(len(display_rows))[::-1]
        for y, (label, net, within, weight) in zip(yy, display_rows):
            ax.barh(y, net, color="#9ec5f4" if net > 0 else "#f6b49a", height=0.68, zorder=2)
            ax.scatter(within, y, marker="|", s=40, color=COLORS[0], zorder=4, linewidths=1.4)
            ax.scatter(weight, y, marker="|", s=40, color=COLORS[1], zorder=4, linewidths=1.4)
        ax.set_yticks(yy)
        ax.set_yticklabels(labels, fontsize=7)
        ax.axvline(0, color=INK, lw=0.6)
        ax.set_xlabel("Index points (window start = 100)")
        _style(ax, grid="x")
        _panel(ax, letter, f"{title}, {len(rows)} cities", x=-0.55)
    axes[1].legend(
        handles=[
            Patch(fc="#9ec5f4", label="Net contribution (+)"),
            Patch(fc="#f6b49a", label="Net contribution (−)"),
            Line2D([], [], marker="|", ls="", color=COLORS[0], ms=7, mew=1.4, label="Within-city term"),
            Line2D([], [], marker="|", ls="", color=COLORS[1], ms=7, mew=1.4, label="Facility-share term"),
            Line2D([], [], marker="D", ls="", color=INK, mec="white", ms=4.5, label="Net change (c)"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.3, 1.07),
        ncol=3,
        columnspacing=1.2,
        handlelength=1.0,
        frameon=False,
    )
    ax = axes[2]
    groups = []
    for window_id, label in (("adjacent_2020_2021", "20–21"), ("adjacent_2022_2023", "22–23")):
        for scenario in ("original", "A", "B"):
            row = aggregate.loc[(aggregate["scenario"].eq(scenario)) & aggregate["window_id"].eq(window_id)].iloc[0]
            groups.append((f"{scenario if scenario != 'original' else 'Orig.'} {label}", row["within_index_points"], row["weight_index_points"], row["net_index_points"]))
    xs = np.arange(len(groups)) + np.array([0, 0, 0, 0.6, 0.6, 0.6])
    ax.bar(xs - 0.2, [item[1] for item in groups], width=0.38, color=COLORS[0])
    ax.bar(xs + 0.2, [item[2] for item in groups], width=0.38, color=COLORS[1])
    ax.scatter(xs, [item[3] for item in groups], marker="D", s=16, color=INK, zorder=4, edgecolor="white", linewidth=0.5)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([item[0] for item in groups], rotation=90, fontsize=7)
    ax.set_ylabel("Index points")
    _style(ax)
    _panel(ax, "c", "Totals by series", x=-0.55)
    finish_figure(fig, "fig11")


def _render_fig12(spatial: pd.DataFrame) -> None:
    boundaries = json.loads(_boundary_path().read_text(encoding="utf-8"))
    limit = float(np.quantile(np.abs(spatial["dI_delta_lnI"]), 0.95))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#eb6834", "#d9d8d3", "#2a78d6"])
    norm = matplotlib.colors.Normalize(-limit, limit)
    values = dict(zip(spatial["map_geometry_key"].astype(str), spatial["dI_delta_lnI"]))
    fig = plt.figure(figsize=(160 * MM, 74 * MM))
    ax_map = fig.add_axes([0.0, 0.16, 0.56, 0.76])
    grey: list[Polygon] = []
    coloured: list[Polygon] = []
    colours: list[tuple] = []
    matched = 0
    for feature in boundaries.get("features", []):
        props = feature.get("properties") or {}
        key = _norm_code(props.get("adcode", props.get("admin_code", props.get("city_adcode"))))
        rings = _polygons(feature)
        if key in values:
            matched += 1
            for ring in rings:
                coloured.append(Polygon(ring, closed=True))
                colours.append(cmap(norm(np.clip(values[key], -limit, limit))))
        else:
            grey.extend(Polygon(ring, closed=True) for ring in rings)
    ax_map.add_collection(PatchCollection(grey, facecolor="white", edgecolor="#c9c8c3", linewidth=0.15))
    ax_map.add_collection(PatchCollection(coloured, facecolor=colours, edgecolor="white", linewidth=0.15))
    ax_map.set_xlim(73, 135.5)
    ax_map.set_ylim(17.5, 54)
    ax_map.set_aspect(1 / np.cos(np.deg2rad(36)))
    ax_map.axis("off")
    ax_map.set_title(f"a   Change in log intensity, {len(spatial)} cities", loc="left", color=INK, pad=4)
    cax = fig.add_axes([0.07, 0.13, 0.4, 0.03])
    cb = matplotlib.colorbar.ColorbarBase(cax, cmap=cmap, norm=norm, orientation="horizontal", extend="both")
    cb.outline.set_visible(False)
    cax.tick_params(length=2, colors=INK)
    cax.set_xlabel(f"Δ ln I, 2022–2023 (colour limited at ±{limit:.1f}; white: not compared)")
    ax = fig.add_axes([0.7, 0.2, 0.28, 0.66])
    rows = []
    for region in ("East", "Central", "West", "Northeast"):
        frame = spatial.loc[spatial["region"].eq(region)]
        net = 100 * ((frame["A_end"].sum() / frame["N_end"].sum()) / (frame["A_start"].sum() / frame["N_start"].sum()) - 1)
        rows.append((region, len(frame), int((frame["dI_delta_lnI"] < 0).sum()), net, 100 * frame["N_start"].sum() / spatial["N_start"].sum()))
    total = 100 * ((spatial["A_end"].sum() / spatial["N_end"].sum()) / (spatial["A_start"].sum() / spatial["N_start"].sum()) - 1)
    yy = np.arange(len(rows))[::-1]
    for y, (region, n, fallen, net, share) in zip(yy, rows):
        ax.barh(y, net, color="#eb6834" if net < 0 else "#2a78d6", height=0.6)
        ax.text(2 if net < 0 else net - 2, y, f"{net:+.1f}%".replace("-", "−"), ha="left" if net < 0 else "right", va="center", color=INK if net < 0 else "white")
    ax.axvline(total, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
    ax.text(total + 1, len(rows) - 0.45, f"All {len(spatial)} cities: {total:.1f}%".replace("-", "−"), ha="left", va="bottom", color=INK, zorder=3, bbox=dict(fc="white", ec="none", pad=0.6))
    ax.axvline(0, color=INK, lw=0.6)
    ax.set_yticks(yy)
    ax.set_yticklabels([f"{region}\n{fallen} of {n} cities fell\n{share:.0f}% of facilities" if share >= 1 else f"{region}\n{fallen} of {n} cities fell\n{share:.1f}% of facilities" for region, n, fallen, net, share in rows])
    ax.set_xlim(-45, 55)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlabel("Change in facility-weighted intensity (%)")
    _style(ax, grid="x")
    _panel(ax, "b", "By region", x=-0.62)
    finish_figure(fig, "fig12")


def main() -> None:
    panel = _read_panel()
    city_rows: list[pd.DataFrame] = []
    aggregate_rows: list[dict[str, object]] = []
    for start, end in ((2020, 2021), (2022, 2023)):
        for scenario in ("original", "A", "B"):
            city, aggregate = _decomposition(panel, start, end, scenario)
            city_rows.append(city)
            aggregate_rows.append(aggregate)
    city_data = pd.concat(city_rows, ignore_index=True)
    boundary_labels = _boundary_labels()
    city_data["label"] = city_data["admin_code"].map(lambda value: boundary_labels.get(_norm_code(value), ""))
    city_data.loc[city_data["label"].eq(""), "label"] = city_data.loc[city_data["label"].eq(""), "city"].fillna(city_data.loc[city_data["label"].eq(""), "city_key"]).astype(str)
    # Figure 11 uses the original-series city contributions only.
    city_data = city_data.loc[city_data["scenario"].eq("original")].copy()
    aggregate_data = pd.DataFrame(aggregate_rows)
    spatial = _spatial_table(panel)
    target11 = OUTPUT / "data" / "figures" / "fig11"
    target12 = OUTPUT / "data" / "figures" / "fig12"
    target11.mkdir(parents=True, exist_ok=True)
    target12.mkdir(parents=True, exist_ok=True)
    city_data.to_csv(target11 / "city_contributions.csv", index=False, encoding="utf-8-sig")
    aggregate_data.to_csv(target11 / "aggregate_contributions.csv", index=False, encoding="utf-8-sig")
    spatial.to_csv(target12 / "spatial_intensity_change.csv", index=False, encoding="utf-8-sig")
    _render_fig11(city_data, aggregate_data)
    _render_fig12(spatial)
    render_tables("table05", "tableS08")
    print(f"fig11: {len(city_data)} city contribution rows; fig12: {len(spatial)} mapped cities")


if __name__ == "__main__":
    main()
