"""Command-line entry point for local use of policy rule set 1.

Inputs and outputs may use paths relative to a reader's cloned repository.
The runner protects the bundled clause-label table and rejects an output path
that aliases any supplied input file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rule_set_1_replay import (
    RuleInputError,
    project_adjudicated_attributes,
    read_csv,
    screen_candidates,
    write_candidate_screen,
    write_projection,
)


PUBLISHED_LABELS = Path(__file__).resolve().with_name("clause_labels.csv")


def local_path(value: Path, label: str, require_exists: bool) -> Path:
    """Resolve a local input or output path."""

    path = value.expanduser().resolve()
    if require_exists and not path.is_file():
        raise RuleInputError(f"{label} does not exist or is not a file.")
    if not require_exists and path.exists() and path.is_dir():
        raise RuleInputError(f"{label} must name a CSV file, not a directory.")
    return path


def output_path(value: Path, label: str, input_paths: list[Path]) -> Path:
    """Protect the bundled label table and never overwrite a local input."""

    path = local_path(value, label, require_exists=False)
    if path == PUBLISHED_LABELS:
        raise RuleInputError(f"{label} must not overwrite the bundled clause-label table.")
    if path in input_paths:
        raise RuleInputError("Choose an output file distinct from every input file.")
    return path


def _candidate_command(args: argparse.Namespace) -> dict[str, object]:
    input_path = local_path(args.input, "candidate input", require_exists=True)
    output = output_path(args.output, "candidate output", [input_path])
    fields, rows = read_csv(input_path)
    labels, summary = screen_candidates(fields, rows)
    write_candidate_screen(output, labels)
    return {"mode": "candidate", **summary}


def _project_command(args: argparse.Namespace) -> dict[str, object]:
    documents_path = local_path(args.documents, "documents input", require_exists=True)
    attributes_path = local_path(args.attributes, "attributes input", require_exists=True)
    numeric_path = local_path(
        args.numeric_conditions, "numeric-conditions input", require_exists=True
    )
    output = output_path(
        args.output, "projection output", [documents_path, attributes_path, numeric_path]
    )
    document_fields, documents = read_csv(documents_path)
    attribute_fields, attributes = read_csv(attributes_path)
    numeric_fields, numeric_conditions = read_csv(numeric_path)
    labels, summary = project_adjudicated_attributes(
        document_fields,
        documents,
        attribute_fields,
        attributes,
        numeric_fields,
        numeric_conditions,
    )
    write_projection(output, labels)
    return {"mode": "project", **summary}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run candidate screening or final projection for reader-owned local "
            "policy inputs. Candidate output is not a final published label."
        )
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    candidate = subparsers.add_parser(
        "candidate",
        help="screen local clause text for non-final R/S candidates",
    )
    candidate.add_argument("--input", type=Path, required=True)
    candidate.add_argument("--output", type=Path, required=True)
    candidate.set_defaults(command=_candidate_command)

    project = subparsers.add_parser(
        "project",
        help="project already-adjudicated local attributes to four labels",
    )
    project.add_argument("--documents", type=Path, required=True)
    project.add_argument("--attributes", type=Path, required=True)
    project.add_argument("--numeric-conditions", type=Path, required=True)
    project.add_argument("--output", type=Path, required=True)
    project.set_defaults(command=_project_command)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        summary = args.command(args)
    except (OSError, RuleInputError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
