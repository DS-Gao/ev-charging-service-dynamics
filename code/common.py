"""Shared paths and output routines for the charging analyses."""

import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIGURES = DATA / "figures"
TABLES = DATA / "tables"
OUTPUT = ROOT / "output"


def finish_figure(figure, name):
    """Save a finished Matplotlib figure and release its canvas."""
    from matplotlib import pyplot as plt

    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / (name + ".png")
    figure.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def render_tables(*names):
    """Render the tabulated, published values without changing their precision."""
    from re import fullmatch

    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (ROOT / "figure_table_map.csv").open(encoding="utf-8-sig", newline="") as stream:
        titles = {
            row["data_file"]: row["title"] for row in csv.DictReader(stream)
        }
    for name in names:
        if not fullmatch(r"table(?:S)?[0-9]{2}", name):
            raise ValueError(f"Unknown table identifier {name!r}")
        path = TABLES / (name + ".csv")
        title = titles.get(path.relative_to(ROOT).as_posix(), name)
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            columns = next(reader)
            heading = "".join("<th scope='col'>" + escape(c) + "</th>" for c in columns)
            records = [
                "<tr>" + "".join("<td>" + escape(c) + "</td>" for c in row) + "</tr>"
                for row in reader
            ]
        page = [
            "<!doctype html><html lang='en'><meta charset='utf-8'>",
            "<meta name='viewport' content='width=device-width,initial-scale=1'>",
            "<title>" + escape(title) + "</title>",
            "<style>body{margin:2rem;font:16px/1.45 system-ui;color:#172328}"
            "table{border-collapse:collapse}th,td{text-align:left;padding:.38em .65em;"
            "border-bottom:1px solid #d2d8da;vertical-align:top}thead{background:#eef2f3}"
            "caption{text-align:left;font:600 1.35rem system-ui;padding-bottom:1rem}</style>",
            "<table><caption>" + escape(title) + "</caption><thead><tr>" + heading + "</tr></thead><tbody>",
            *records, "</tbody></table></html>",
        ]
        (OUTPUT / (name + ".html")).write_text("\n".join(page), encoding="utf-8")
