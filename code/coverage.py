"""Rebuild Figure 2 from public inputs.

The committed numeric inputs are kept under ``data/figures/fig02``.  A normal
run writes recomputed copies under ``output/data/figures/fig02`` and sends the
rendered PNG to the shared output directory through
``code.common.finish_figure``.  No city-week records are required.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Patch, Polygon
import numpy as np
import pandas as pd

from common import DATA, OUTPUT, ROOT, finish_figure, render_tables


RUN_DIR = OUTPUT / "data" / "figures" / "fig02"
MM = 1 / 25.4
INK = "#000000"
GRID = "#e4e3df"
NEUTRAL = "#b9b8b2"
COLORS = {"N": "#2a78d6", "A": "#eb6834", "I": "#1baf7a"}
STATE_COLORS = {"pos": "#2a78d6", "zero": "#eda100", "none": "#e4e3df"}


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
    required = {"city_key", "city", "province", "year", "admin_code", "W", "Q", "A", "N", "I"}
    missing = sorted(required.difference(panel.columns))
    if missing:
        raise KeyError(f"annual_panel.csv is missing required columns: {missing}")
    for column in ("year", "admin_code", "W", "Q", "A", "N", "I"):
        panel[column] = pd.to_numeric(panel[column], errors="coerce")
    panel["state"] = np.where(panel["W"].gt(0), np.where(panel["Q"].gt(0), "pos", "zero"), "none")
    return panel


def _normalise_code(value: object) -> str:
    if pd.isna(value):
        return ""
    try:
        return str(int(float(value)))
    except (TypeError, ValueError):
        return str(value).strip()


def _boundary_path() -> Path:
    path = DATA / "city_boundaries.geojson"
    if not path.is_file():
        raise FileNotFoundError(
            f"Expected public boundary file at {path.relative_to(ROOT)}"
        )
    return path


def _distribution_rows(panel: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    specs = {
        "N": ("N", "facility_observable and N > 0", panel["W"].gt(0) & panel["N"].gt(0)),
        "A": ("A", "activity_positive and A > 0", panel["A"].gt(0)),
        "I": ("I", "activity_positive and A > 0 and N > 0", panel["A"].gt(0) & panel["N"].gt(0)),
    }
    for variable, (source_variable, condition, mask) in specs.items():
        for year, frame in panel.groupby("year", sort=True):
            valid = frame.loc[mask.loc[frame.index]].copy()
            if variable == "N":
                values = np.log(valid["N"].to_numpy(float))
            elif variable == "A":
                values = np.log(valid["A"].to_numpy(float))
            else:
                values = np.log((valid["A"] / valid["N"]).to_numpy(float))
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            q = np.quantile(values, [0.10, 0.25, 0.50, 0.75, 0.90])
            rows.append(
                {
                    "variable": variable,
                    "source_variable": source_variable,
                    "condition": condition,
                    "year": int(year),
                    "n": int(len(values)),
                    "city_n": int(valid["city_key"].nunique()),
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    "p10": float(q[0]),
                    "p25": float(q[1]),
                    "median": float(q[2]),
                    "p75": float(q[3]),
                    "p90": float(q[4]),
                    "minimum": float(np.min(values)),
                    "maximum": float(np.max(values)),
                    "zero_or_invalid_excluded_n": int(len(frame) - len(values)),
                }
            )
    return pd.DataFrame(rows)


def _geometry_polygons(feature: dict) -> list[np.ndarray]:
    geometry = feature.get("geometry") or {}
    coordinates = geometry.get("coordinates", [])
    if geometry.get("type") == "Polygon":
        polygons = [coordinates]
    elif geometry.get("type") == "MultiPolygon":
        polygons = coordinates
    else:
        return []
    output: list[np.ndarray] = []
    for polygon in polygons:
        if polygon and len(polygon[0]) > 2:
            output.append(np.asarray(polygon[0], dtype=float))
    return output


def _render(panel: pd.DataFrame, counts: pd.DataFrame, distributions: pd.DataFrame) -> None:
    import json as _json

    boundaries = _json.loads(_boundary_path().read_text(encoding="utf-8"))
    state_2023 = panel.loc[panel["year"].eq(2023)].set_index(panel.loc[panel["year"].eq(2023), "admin_code"].map(_normalise_code))["state"].to_dict()
    fig = plt.figure(figsize=(160 * MM, 134 * MM))
    ax_map = fig.add_axes([0.0, 0.47, 0.56, 0.50])
    ax_bar = fig.add_axes([0.65, 0.56, 0.33, 0.37])
    patches: dict[str, list[Polygon]] = {"out": [], "none": [], "zero": [], "pos": []}
    map_counts = {key: 0 for key in ("pos", "zero", "none")}
    for feature in boundaries.get("features", []):
        props = feature.get("properties") or {}
        code = _normalise_code(props.get("adcode", props.get("admin_code", props.get("city_adcode"))))
        state = state_2023.get(code, "out")
        if state in map_counts:
            map_counts[state] += 1
        for ring in _geometry_polygons(feature):
            patches[state].append(Polygon(ring, closed=True))
    for state, face in (("out", "white"), ("none", STATE_COLORS["none"]), ("zero", STATE_COLORS["zero"]), ("pos", STATE_COLORS["pos"])):
        ax_map.add_collection(
            PatchCollection(
                patches[state],
                facecolor=face,
                edgecolor="#b9b8b2" if state == "out" else "white",
                linewidth=0.15,
            )
        )
    ax_map.set_xlim(73, 135.5)
    ax_map.set_ylim(17.5, 54)
    ax_map.set_aspect(1 / np.cos(np.deg2rad(36)))
    ax_map.axis("off")
    ax_map.set_title("a   Observation state of registry cities, 2023", loc="left", color=INK, pad=4)
    ax_map.legend(
        handles=[
            Patch(fc=STATE_COLORS["pos"], label=f"Positive activity ({map_counts['pos']})"),
            Patch(fc=STATE_COLORS["zero"], label=f"Coded-zero activity ({map_counts['zero']})"),
            Patch(fc=STATE_COLORS["none"], label=f"No compatible week ({map_counts['none']})"),
            Patch(fc="white", ec=NEUTRAL, lw=0.5, label="Outside registry"),
        ],
        loc="lower left",
        bbox_to_anchor=(0.0, 0.0),
        handlelength=1.2,
        handleheight=0.9,
        frameon=False,
    )

    table = counts.pivot(index="year", columns="state", values="n").fillna(0).reindex(range(2016, 2024), fill_value=0)
    bottom = np.zeros(len(table))
    for state, label in (("pos", "Positive activity"), ("zero", "Coded-zero activity"), ("none", "No compatible week")):
        values = table.get(state, pd.Series(0, index=table.index)).to_numpy(float)
        ax_bar.bar(table.index, values, bottom=bottom, color=STATE_COLORS[state], width=0.72, edgecolor="white", linewidth=0.6, label=label)
        bottom += values
    ax_bar.set_xticks(list(range(2016, 2024)))
    ax_bar.set_xticklabels([str(y)[2:] for y in range(2016, 2024)])
    ax_bar.set_ylabel("Registry cities")
    ax_bar.set_xlabel("Year (20xx)")
    ax_bar.set_ylim(0, 334 * 1.02)
    _style(ax_bar)
    _panel(ax_bar, "b", "Cities by observation state", x=-0.18)

    years = list(range(2016, 2024))
    for k, (variable, title, subtitle) in enumerate(
        (("N", "c   Facilities, ln N", "cities with facility records"), ("A", "d   Activity, ln A", "cities with positive activity"), ("I", "e   Intensity, ln I", "cities with positive activity"))
    ):
        ax = fig.add_axes([0.065 + k * 0.33, 0.135, 0.255, 0.25])
        data = distributions.loc[distributions["variable"].eq(variable)].sort_values("year")
        ax.fill_between(data["year"], data["p10"], data["p90"], color=COLORS[variable], alpha=0.13, lw=0)
        ax.fill_between(data["year"], data["p25"], data["p75"], color=COLORS[variable], alpha=0.32, lw=0)
        ax.plot(data["year"], data["median"], color=COLORS[variable], lw=1.4, marker="o", ms=2.8)
        ax.set_xticks(years)
        ax.set_xticklabels([str(y)[2:] for y in years])
        ax.set_xlabel("Year (20xx)")
        if k == 0:
            ax.set_ylabel("Log value (units as released)")
        ax.set_title(title, loc="left", color=INK, pad=12, x=-0.12 if k == 0 else -0.05)
        ax.text(-0.12 if k == 0 else -0.05, 1.015, subtitle, transform=ax.transAxes, fontsize=7, color=INK, va="bottom")
        _style(ax)
    fig.legend(
        handles=[
            Patch(fc=NEUTRAL, alpha=0.3, label="10th–90th percentile"),
            Patch(fc=NEUTRAL, alpha=0.7, label="Interquartile range"),
            plt.Line2D([], [], color=INK, marker="o", ms=2.8, lw=1.4, label="Median"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.005),
        ncol=3,
        handlelength=1.4,
        frameon=False,
    )
    finish_figure(fig, "fig02")


def main() -> None:
    panel = _read_panel()
    counts = panel.groupby(["year", "state"], as_index=False).size().rename(columns={"size": "n"})
    state_2023 = panel.loc[panel["year"].eq(2023), ["city_key", "city", "province", "admin_code", "state"]].copy()
    distributions = _distribution_rows(panel)
    target = RUN_DIR
    target.mkdir(parents=True, exist_ok=True)
    counts.to_csv(target / "coverage_annual_counts.csv", index=False, encoding="utf-8-sig")
    state_2023.to_csv(target / "coverage_state_2023.csv", index=False, encoding="utf-8-sig")
    distributions.to_csv(target / "coverage_distributions.csv", index=False, encoding="utf-8-sig")
    _render(panel, counts, distributions)
    render_tables("table01", "table04", "tableS03")
    print(f"fig02: {len(state_2023)} cities in 2023, {len(distributions)} distribution rows")


if __name__ == "__main__":
    main()
