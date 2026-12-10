"""Recalculate clause agreement and city coverage, then render the policy tables."""
import argparse
import csv

from common import OUTPUT, ROOT, render_tables


LABELS = {
    "information_supervision": "Information and supervision",
    "operation_maintenance": "Operation and maintenance",
    "continuous_operation_payment": "Continuing operation or payment",
    "measurable_subsidy": "Assessable or subsidy-linked",
    "R": "Broad information/supervision (R)",
    "S": "Broad operating service (S)",
}


def summarize(rows, label):
    """Take the intersection/union at clause level before counting distinct cities."""
    n = len(rows)
    left_count = right_count = agreement = 0
    left_cities, right_cities, both_cities = set(), set(), set()
    for row in rows:
        left, right = row["rulebook_" + label], row["keyword_" + label]
        if left not in {"0", "1"} or right not in {"0", "1"}:
            raise ValueError(f"Invalid {label} flag for {row['clause_id']}")
        city = row["city"]
        if left == "1":
            left_count += 1
            left_cities.add(city)
        if right == "1":
            right_count += 1
            right_cities.add(city)
        if left == right == "1":
            both_cities.add(city)
        agreement += left == right
    expected = (left_count * right_count + (n - left_count) * (n - right_count)) / n**2
    kappa = (agreement / n - expected) / (1 - expected) if expected != 1 else None
    return {
        "label": label, "rulebook_clauses": left_count, "keyword_clauses": right_count,
        "rulebook_cities": len(left_cities), "keyword_cities": len(right_cities),
        "intersection_cities": len(both_cities), "union_cities": len(left_cities | right_cities),
        "cohens_kappa": kappa,
    }


def run(render=True):
    with (ROOT / "policy_coding/clause_labels.csv").open(encoding="utf-8-sig", newline="") as data:
        rows = list(csv.DictReader(data))
    if not rows or len({r["clause_id"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct retained clauses")
    results = [summarize(rows, name) for name in LABELS]
    path = OUTPUT / "policy_coding" / "agreement.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    if render:
        render_tables("table06", "tableS09", "tableS10", "tableS11", "tableS12")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-render", action="store_true", help="Write the agreement CSV alone")
    run(render=not parser.parse_args().no_render)
