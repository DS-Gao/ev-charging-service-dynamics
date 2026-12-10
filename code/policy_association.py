"""Recompute or render the annual policy-association tables.

The default command runs two R helpers against the published
``data/policy_model_input.csv``:

* ``_policy_bootstrap.R`` estimates the S18 models and the non-staggered S19
  diagnostics (including the restricted wild bootstrap);
* ``_policy_timing.R`` estimates the Callaway--Sant'Anna and
  Borusyak--Jaravel--Spiess timing rows.

Both helpers write their machine-readable outputs under ``output/policy``.
The published Table S18 and S19 CSVs remain immutable reference tables. Use
``--tables-only`` to render those supplied tables without claiming to have
re-estimated any policy model.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

try:
    from .common import ROOT as COMMON_ROOT
    from .common import render_tables
except ImportError:
    from common import ROOT as COMMON_ROOT  # type: ignore
    from common import render_tables  # type: ignore


HERE = Path(__file__).resolve()
ROOT = COMMON_ROOT.resolve()
DATA = ROOT / "data"
OUTPUT = ROOT / "output"
POLICY_OUTPUT = OUTPUT / "policy"
TABLE_NAMES = ("tableS18", "tableS19")
HELPER_NAMES = ("_policy_bootstrap.R", "_policy_timing.R")

# The complete R path must make each of these aggregate results before this
# entry point records a successful re-estimation. No policy-clause text or
# city-week records are produced by this entry point.
EXPECTED_REESTIMATION_OUTPUTS = (
    "policy_baseline.csv",
    "policy_leave_one_R_switcher_out.csv",
    "policy_leave_one_R_switcher_summary.csv",
    "policy_network_age.csv",
    "policy_facility_age_ge2.csv",
    "policy_R_onset_placebo.csv",
    "policy_R_onset_placebo_audit.csv",
    "policy_R_wild_bootstrap.csv",
    "policy_S19_nonstaggered.csv",
    "policy_bootstrap_metadata.csv",
    "policy_timing_att.csv",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _resolve_rscript(requested: str | None) -> str:
    """Resolve an explicitly selected or PATH-provided Rscript executable."""

    candidate = requested or os.environ.get("RSCRIPT") or "Rscript"
    explicit = Path(candidate).expanduser()
    if explicit.is_file():
        return str(explicit.resolve())
    located = shutil.which(candidate)
    if located:
        return located
    raise FileNotFoundError(
        "Rscript was not found. Install R or pass --rscript /path/to/Rscript; "
        "--tables-only does not require R."
    )


def _helper_path(name: str) -> Path:
    path = HERE.with_name(name)
    if not path.is_file():
        raise FileNotFoundError(f"Missing policy-estimation helper: {path}")
    return path


def _write_record(name: str, payload: dict[str, Any]) -> Path:
    """Write status metadata only beneath the public output tree."""

    POLICY_OUTPUT.mkdir(parents=True, exist_ok=True)
    target = POLICY_OUTPUT / name
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return target


def _render_published_tables() -> list[str]:
    """Render bundled tables without interpreting that operation as estimation."""

    missing = [name for name in TABLE_NAMES if not (DATA / "tables" / f"{name}.csv").is_file()]
    if missing:
        raise FileNotFoundError(f"Missing published table CSV(s): {', '.join(missing)}")
    render_tables(*TABLE_NAMES)
    return [str((OUTPUT / f"{name}.html").relative_to(ROOT).as_posix()) for name in TABLE_NAMES]


def _run_helper(rscript: str, helper: Path, timeout: float | None) -> dict[str, Any]:
    """Run one estimator helper and return timing metadata after success."""

    command = [rscript, str(helper), str(POLICY_OUTPUT)]
    started = time.perf_counter()
    if helper.name == "_policy_bootstrap.R":
        import numpy as np

        with (DATA / "policy_model_input.csv").open(encoding="utf-8-sig", newline="") as stream:
            provinces = {row["province"] for row in csv.DictReader(stream)}
        # Each specification restarts the same stream. A smaller cluster
        # count needs the first 9,999 * G indices, reshaped in row order.
        rng = np.random.default_rng(20261118)
        indices = rng.integers(0, 6, size=(9999, len(provinces)))
        with TemporaryDirectory() as directory:
            draws = Path(directory) / "webb_indices.bin"
            draws.write_bytes(indices.astype(np.uint8).tobytes(order="C"))
            subprocess.run([*command, str(draws)], check=True, timeout=timeout)
    else:
        subprocess.run(command, check=True, timeout=timeout)
    return {
        "helper": helper.name,
        "elapsed_seconds": round(time.perf_counter() - started, 6),
        "command": [Path(command[0]).name, f"code/{helper.name}", "output/policy"],
    }


def _verify_reestimation_outputs() -> list[str]:
    missing = [name for name in EXPECTED_REESTIMATION_OUTPUTS if not (POLICY_OUTPUT / name).is_file()]
    if missing:
        raise RuntimeError(
            "A policy helper exited successfully but did not create expected output(s): "
            + ", ".join(missing)
        )
    return [str((POLICY_OUTPUT / name).relative_to(ROOT).as_posix()) for name in EXPECTED_REESTIMATION_OUTPUTS]


def run_tables_only() -> dict[str, Any]:
    """Render supplied tables and write an explicit non-estimation status."""

    started_at = utc_now()
    began = time.perf_counter()
    html_outputs = _render_published_tables()
    payload: dict[str, Any] = {
        "status": "tables_rendered_only",
        "mode": "tables-only",
        "estimation_ran": False,
        "started_at_utc": started_at,
        "elapsed_seconds": round(time.perf_counter() - began, 6),
        "published_table_inputs": [f"data/tables/{name}.csv" for name in TABLE_NAMES],
        "html_outputs": html_outputs,
        "note": "This mode reads supplied published CSVs and does not run either policy-estimation helper.",
    }
    _write_record("policy_run_metadata.json", payload)
    return payload


def run_full(rscript: str, timeout: float | None) -> dict[str, Any]:
    """Run both policy estimators, then render static reference-table HTML."""

    POLICY_OUTPUT.mkdir(parents=True, exist_ok=True)
    started_at = utc_now()
    began = time.perf_counter()
    completed: list[dict[str, Any]] = []
    try:
        for name in HELPER_NAMES:
            completed.append(_run_helper(rscript, _helper_path(name), timeout))
        csv_outputs = _verify_reestimation_outputs()
        html_outputs = _render_published_tables()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError, RuntimeError) as exc:
        failure = {
            "status": "failed",
            "mode": "full-reestimation",
            "estimation_ran": bool(completed),
            "started_at_utc": started_at,
            "elapsed_seconds": round(time.perf_counter() - began, 6),
            "completed_helpers": completed,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "note": "No successful re-estimation record was written. Use --tables-only only when static table rendering is intended.",
        }
        _write_record("policy_run_failure.json", failure)
        raise

    payload: dict[str, Any] = {
        "status": "reestimated",
        "mode": "full-reestimation",
        "estimation_ran": True,
        "started_at_utc": started_at,
        "elapsed_seconds": round(time.perf_counter() - began, 6),
        "rscript": Path(rscript).name,
        "helpers": completed,
        "csv_outputs": csv_outputs,
        "html_outputs": html_outputs,
        "published_table_inputs": [f"data/tables/{name}.csv" for name in TABLE_NAMES],
        "table_html_note": "HTML is rendered from supplied published table CSVs; re-estimation outputs are the separate CSV files listed above.",
        "r_dependencies": {
            "_policy_bootstrap.R": "base R stats with NumPy PCG64 Webb draws",
            "_policy_timing.R": ["data.table", "did", "didimputation"],
        },
    }
    _write_record("policy_run_metadata.json", payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Re-estimate the published annual policy diagnostics or render supplied Table S18/S19 CSVs."
    )
    parser.add_argument(
        "--tables-only",
        action="store_true",
        help="render supplied Table S18/S19 CSVs only; do not run any estimator",
    )
    parser.add_argument(
        "--rscript",
        help="Rscript executable for complete re-estimation (default: $RSCRIPT or Rscript on PATH)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        help="maximum seconds allowed for each R helper; omit for no helper timeout",
    )
    args = parser.parse_args(argv)
    if args.timeout is not None and args.timeout <= 0:
        parser.error("--timeout must be positive")

    if args.tables_only:
        result = run_tables_only()
    else:
        result = run_full(_resolve_rscript(args.rscript), args.timeout)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
