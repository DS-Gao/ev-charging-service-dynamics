"""Apply the keyword rules to the reader's own policy titles and exact clause texts."""
from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable


def clean(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def normalize(value: str) -> str:
    value = unicodedata.normalize("NFKC", clean(value))
    value = value.replace("\u3000", " ")
    return re.sub(r"\s+", " ", value).strip()


def compile_regex(pattern: str, flags: int = re.IGNORECASE | re.DOTALL) -> re.Pattern[str]:
    return re.compile(pattern, flags)


class RegexBank:
    """Match the charging-scope, action, condition and exclusion patterns."""

    def __init__(self, rules: dict[str, Any]):
        scope = rules["shared_scope"]
        self.scope_patterns = self._patterns(scope["charging_facility_regex"])
        r_rules = rules["R_information_supervision"]
        self.r_action_patterns = self._patterns(r_rules["action_regex"])
        self.r_task_patterns = self._patterns(r_rules["government_task_regex"])
        self.r_exclusion_patterns = self._patterns(r_rules["exclusion_regex"])
        s_rules = rules["S_operating_service_responsibility"]
        self.s_strong_patterns = self._patterns(s_rules["strong_service_regex"])
        self.s_modality_patterns = self._patterns(s_rules["modality_regex"])
        self.s_direct_patterns = self._patterns(s_rules["direct_service_regex"])
        self.s_encouragement_patterns = self._patterns(s_rules["encouragement_regex"])
        self.s_generic_patterns = self._patterns(s_rules["generic_only_regex"])
        self.s_exclusion_patterns = self._patterns(s_rules["exclusion_regex"])
        self.s_negative_patterns = self._patterns(s_rules["negative_performance_condition_regex"])
        categories = rules["function_categories"]
        self.continuity_patterns = self._patterns(categories["continuous_operation_payment"]["continuity_regex"])
        self.payment_patterns = self._patterns(categories["continuous_operation_payment"]["payment_regex"])
        self.assessable_patterns = self._patterns(categories["measurable_subsidy"]["assessable_regex"])
        self.subsidy_patterns = self._patterns(categories["measurable_subsidy"]["subsidy_regex"])
        self.s_subfunctions = {
            key: self._patterns(value) for key, value in s_rules["subfunctions"].items()
        }
    @staticmethod
    def _patterns(values: Iterable[str]) -> list[tuple[str, re.Pattern[str]]]:
        return [(str(index), compile_regex(value)) for index, value in enumerate(values)]

    @staticmethod
    def matches(text: str, patterns: list[tuple[str, re.Pattern[str]]]) -> list[dict[str, Any]]:
        """Return deduplicated exact captures from normalized matching text."""

        captures: list[dict[str, Any]] = []
        seen: set[tuple[int, int, str]] = set()
        for key, pattern in patterns:
            for match in pattern.finditer(text):
                excerpt = match.group(0).strip()
                if not excerpt:
                    continue
                signature = (match.start(), match.end(), excerpt)
                if signature in seen:
                    continue
                seen.add(signature)
                captures.append(
                    {
                        "pattern": key,
                        "text": excerpt[:300],
                        "start": match.start(),
                        "end": match.end(),
                    }
                )
        captures.sort(key=lambda item: (item["start"], item["end"], item["pattern"]))
        return captures

    def subfunction_captures(
        self,
        text: str,
        mapping: dict[str, list[tuple[str, re.Pattern[str]]]],
    ) -> dict[str, list[dict[str, Any]]]:
        return {key: self.matches(text, patterns) for key, patterns in mapping.items()}

    def classify(self, title: str, source_text: str) -> dict[str, int]:
        title_n = normalize(title)
        body_n = normalize(source_text)
        scope_caps = self.matches(body_n, self.scope_patterns)
        title_scope_caps = self.matches(title_n, self.scope_patterns)
        charging_body = bool(scope_caps)
        charging_context = charging_body or bool(title_scope_caps)

        r_actions = self.matches(body_n, self.r_action_patterns)
        r_tasks = self.matches(body_n, self.r_task_patterns)
        r_exclusions = self.matches(body_n, self.r_exclusion_patterns)
        r_scope_ok = charging_body or (
            bool(title_scope_caps)
            and any(re.search(r"平台|系统|网络|monitor|platform|system|network", item["text"], re.I) for item in r_actions + r_tasks)
        )
        # A completed/past-state or proof/material exclusion blocks R unless an
        # independent forward action is also captured in the same source span.
        past_or_proof = any(
            re.search(r"已|已经|完成|验收|证明|材料", item["text"]) for item in r_exclusions
        )
        r_positive = bool(r_scope_ok and (r_actions or r_tasks) and (not past_or_proof or len(r_actions + r_tasks) > 1))
        s_strong = self.matches(body_n, self.s_strong_patterns)
        s_modality = self.matches(body_n, self.s_modality_patterns)
        s_direct = self.matches(body_n, self.s_direct_patterns)
        s_encouragement = self.matches(body_n, self.s_encouragement_patterns)
        s_generic = self.matches(body_n, self.s_generic_patterns)
        s_exclusions = self.matches(body_n, self.s_exclusion_patterns)
        s_negative = self.matches(body_n, self.s_negative_patterns)
        s_scope_ok = charging_body
        excluded_only = bool(s_exclusions) and not any(
            re.search(r"充电|charging|充换电", item["text"], re.I) for item in s_exclusions
        )
        generic_only = bool(s_generic) and not s_strong
        pure_encouragement = bool(s_encouragement) and not s_modality and not s_negative
        # Numeric availability/continuity conditions are service evidence even
        # when a direct modal verb is not adjacent in the same source span.
        quantified_service = any(re.search(r"在线率|可用率|完好率|正常运行|正常运营|availability|uptime", item["text"], re.I) for item in s_strong)
        s_positive = bool(
            s_scope_ok
            and s_strong
            and (s_modality or s_direct or quantified_service)
            and not generic_only
            and not excluded_only
            and not pure_encouragement
        )
        s_subs = self.subfunction_captures(body_n, self.s_subfunctions)
        continuity = self.matches(body_n, self.continuity_patterns)
        payment = self.matches(body_n, self.payment_patterns)
        # Payment is part of this function only when it is a body-level charging
        # condition, not merely a generic policy-finance word in the title.
        payment_tied = bool(payment and charging_body)
        continuity_positive = bool(charging_context and (continuity or payment_tied))
        assessable = bool(charging_context and self.matches(body_n, self.assessable_patterns))
        subsidy_linked = bool(charging_context and self.matches(body_n, self.subsidy_patterns))
        information_supervision = r_positive
        operation_maintenance = bool(s_positive and any(s_subs[key] for key in (
            "maintenance_operations",
            "fault_repair_response",
            "emergency_continuity",
            "availability_or_normal_operation",
            "public_service_access",
        )))
        measurable_subsidy = bool(assessable or subsidy_linked)
        categories = {
            "information_supervision": information_supervision,
            "operation_maintenance": operation_maintenance,
            "continuous_operation_payment": continuity_positive,
            "measurable_subsidy": measurable_subsidy,
        }
        return {key: int(flag) for key, flag in {**categories, "R": r_positive, "S": s_positive}.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV with clause_id, policy_title and text")
    parser.add_argument("--output", type=Path, required=True, help="CSV of identifiers and binary labels")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Choose a separate output file.")
    rules_path = Path(__file__).with_name("keyword_definition.json")
    bank = RegexBank(json.loads(rules_path.read_text(encoding="utf-8")))
    labels = []
    ids = set()
    with args.input.open(encoding="utf-8-sig", newline="") as data:
        reader = csv.DictReader(data)
        if not {"clause_id", "policy_title", "text"}.issubset(reader.fieldnames or ()):
            parser.error("The input needs clause_id, policy_title and text.")
        for line, row in enumerate(reader, 2):
            key = clean(row["clause_id"])
            if not key or key in ids or not clean(row["text"]):
                parser.error(f"Row {line} needs a unique identifier and exact clause text.")
            ids.add(key)
            labels.append({"clause_id": key, **bank.classify(row["policy_title"], row["text"])})
    columns = ("clause_id", "information_supervision", "operation_maintenance",
               "continuous_operation_payment", "measurable_subsidy", "R", "S")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as data:
        writer = csv.DictWriter(data, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(labels)


if __name__ == "__main__":
    main()
