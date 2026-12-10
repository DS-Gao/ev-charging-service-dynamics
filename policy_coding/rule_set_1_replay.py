"""Public local-only implementation for the first policy rule set.

There are two intentionally separate operations.  Candidate screening applies
lexical and metadata checks to reader-owned clause text and produces non-final
R/S candidates.  Final projection maps reader-supplied, contextually
adjudicated attributes to four non-exclusive function labels.

No writer in this module copies source text, context, source paths, or review
material to an output file.
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Mapping, Sequence


RULEBOOK_PATH = Path(__file__).with_name("rulebook_definition.json")


class RuleInputError(ValueError):
    """Raised when a local input does not meet the public input contract."""


def load_rulebook(path: Path = RULEBOOK_PATH) -> dict[str, object]:
    """Load and minimally validate the adjacent public rule definition."""

    try:
        with path.open("r", encoding="utf-8") as handle:
            rulebook = json.load(handle)
    except FileNotFoundError as exc:
        raise RuleInputError("The public rulebook definition is missing.") from exc
    except json.JSONDecodeError as exc:
        raise RuleInputError("The public rulebook definition is not valid JSON.") from exc
    if not isinstance(rulebook, dict):
        raise RuleInputError("The public rulebook definition must be a JSON object.")
    for key in ("candidate_screen", "adjudicated_projection"):
        if not isinstance(rulebook.get(key), dict):
            raise RuleInputError(f"The public rulebook is missing {key}.")
    return rulebook


RULEBOOK = load_rulebook()
CANDIDATE_RULES = RULEBOOK["candidate_screen"]
PROJECTION_RULES = RULEBOOK["adjudicated_projection"]
assert isinstance(CANDIDATE_RULES, dict)
assert isinstance(PROJECTION_RULES, dict)

WINDOW_START = int(PROJECTION_RULES["release_window"]["start_year"])
WINDOW_END = int(PROJECTION_RULES["release_window"]["end_year"])
FUNCTIONS = (
    "information_supervision",
    "operation_maintenance",
    "continuous_operation_payment",
    "measurable_subsidy",
)

CANDIDATE_REQUIRED_COLUMNS = tuple(CANDIDATE_RULES["required_columns"])
CANDIDATE_OUTPUT_COLUMNS = tuple(CANDIDATE_RULES["output_columns"])
DOCUMENT_COLUMNS = tuple(PROJECTION_RULES["required_document_columns"])
ATTRIBUTE_COLUMNS = tuple(PROJECTION_RULES["required_attribute_columns"])
NUMERIC_COLUMNS = tuple(PROJECTION_RULES["required_numeric_condition_columns"])
PROJECTION_OUTPUT_COLUMNS = tuple(PROJECTION_RULES["output_columns"])
OUTPUT_COLUMNS = PROJECTION_OUTPUT_COLUMNS


def read_csv(path: Path) -> tuple[tuple[str, ...], list[dict[str, str]]]:
    """Read a reader-owned CSV with a header and no duplicate columns."""

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise RuleInputError("CSV has no header.")
        fields = tuple(reader.fieldnames)
        if len(fields) != len(set(fields)):
            raise RuleInputError("CSV has duplicate column names.")
        rows: list[dict[str, str]] = []
        for number, row in enumerate(reader, start=2):
            if None in row:
                raise RuleInputError(f"CSV has too many values at row {number}.")
            rows.append({str(key): "" if value is None else str(value) for key, value in row.items()})
    return fields, rows


def _require_columns(
    fields: Iterable[str], required: Iterable[str], label: str
) -> None:
    missing = sorted(set(required).difference(fields))
    if missing:
        raise RuleInputError(f"{label} is missing required columns: {missing}")


def _validate_rows(rows: Iterable[Mapping[str, str]], key: str, label: str) -> None:
    for position, row in enumerate(rows, start=2):
        if not _text(row.get(key)):
            raise RuleInputError(f"{label} has a blank {key} at CSV row {position}.")


def _text(value: object) -> str:
    return "" if value is None else str(value).strip()


def _normalized_text(value: object) -> str:
    return re.sub(r"\s+", "", _text(value))


def _number(value: object) -> float | None:
    try:
        number = float(_text(value))
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _year(value: object) -> str:
    number = _number(value)
    if number is None:
        return _text(value)
    return str(int(number)) if number.is_integer() else str(number)


def _bool(value: object) -> bool:
    return _text(value).lower() in {"1", "1.0", "true", "yes", "y"}


def _role_flag(value: object) -> bool:
    return _text(value) in {"1", "1.0", "True", "true"}


def _matches(pattern: str, text: str) -> bool:
    return bool(re.search(pattern, text, flags=re.IGNORECASE))


def _matches_any(patterns: Sequence[object], text: str) -> bool:
    return any(_matches(str(pattern), text) for pattern in patterns)


def _unique(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(item for item in items if item))


def _in_window(value: object) -> bool:
    number = _number(value)
    return number is not None and WINDOW_START <= number <= WINDOW_END


def _candidate_patterns() -> dict[str, object]:
    patterns = CANDIDATE_RULES.get("patterns")
    if not isinstance(patterns, dict):
        raise RuleInputError("Candidate screen patterns are malformed.")
    return patterns


def _candidate_actions(role: str) -> list[dict[str, str]]:
    actions = CANDIDATE_RULES.get("actions")
    if not isinstance(actions, dict) or not isinstance(actions.get(role), list):
        raise RuleInputError(f"Candidate screen is missing {role} action rules.")
    parsed: list[dict[str, str]] = []
    for item in actions[role]:
        if not isinstance(item, dict):
            raise RuleInputError(f"Candidate {role} action rule is malformed.")
        token, pattern = item.get("token"), item.get("pattern")
        if not isinstance(token, str) or not isinstance(pattern, str):
            raise RuleInputError(f"Candidate {role} action rule is malformed.")
        parsed.append({"token": token, "pattern": pattern})
    return parsed


def _matched_action_tokens(role: str, text: str) -> list[str]:
    return _unique(
        action["token"]
        for action in _candidate_actions(role)
        if _matches(action["pattern"], text)
    )


def _remove_tokens(tokens: Iterable[str], removed: Iterable[str]) -> list[str]:
    removed_set = set(removed)
    return [token for token in tokens if token not in removed_set]


def _candidate_scope_status(row: Mapping[str, str]) -> str:
    if _bool(row.get("scope_eligible")) and _bool(row.get("timing_eligible")) and _in_window(
        row.get("later_year")
    ):
        return "within_adjudicated_release_scope"
    return "outside_adjudicated_release_scope"


def _screen_candidate_row(row: Mapping[str, str]) -> dict[str, str]:
    """Create non-final R/S signals without row-specific overrides or review."""

    patterns = _candidate_patterns()
    text = _normalized_text(row.get("clause_text"))
    has_facility = _matches_any(patterns["facility"], text)
    has_grid = _matches_any(patterns["grid"], text)
    has_vehicle = _matches_any(patterns["vehicle"], text)
    has_manufacturing = _matches_any(patterns["manufacturing"], text)
    has_administrative = _matches_any(patterns["administrative"], text)
    has_encouragement = _matches_any(patterns["encouragement"], text)
    has_modal = _matches_any(patterns["modal"], text)
    r_actions = _matched_action_tokens("R", text)
    s_actions = _matched_action_tokens("S", text)
    flags: list[str] = []

    government_text = re.sub(r"经济开发区|开发区", "", text)
    r_government = _matches(str(patterns["r_government_scope"]), text) and _matches(
        str(patterns["r_government_action"]), government_text
    )
    s_condition = _matches(str(patterns["s_condition"]), text) and _matches(
        str(patterns["s_hard_condition"]), text
    )
    negative_condition = _matches(str(patterns["negative_condition"]), text)
    explicit_public_access = _matches(str(patterns["public_access"]), text)
    hard_service = _matches(str(patterns["hard_service"]), text)

    facility_service_detail = _matches(
        r"充电设施.{0,20}(维护|维修|运维|故障|修复|应急)|运营企业.{0,20}(维护|维修|运维|故障|修复|应急)",
        text,
    )
    if _matches(r"维护费|服务费", text) and not _matches(r"(维护费|服务费).{0,8}(以外|之外)", text):
        s_actions = _remove_tokens(s_actions, {"maintenance_operations"})
        flags.append("fee_term_not_maintenance")
    if _matches(
        r"车辆维修|车辆维护|车辆保养|车辆抢修|电池回收|车辆故障|故障诊断|车辆.{0,8}应急|新能源汽车运行",
        text,
    ) and not facility_service_detail:
        s_actions = _remove_tokens(
            s_actions,
            {"maintenance_operations", "fault_repair_response", "emergency_continuity"},
        )
        flags.append("vehicle_service_not_charging_service")
    if _matches(r"新能源车?维修服务站|车辆维修服务站|汽车维修", text) and not facility_service_detail:
        s_actions = _remove_tokens(
            s_actions,
            {"maintenance_operations", "fault_repair_response", "emergency_continuity"},
        )
        flags.append("vehicle_repair_site_not_charging_service")
    if _matches(r"用途.{0,30}车辆类型|车辆类型.{0,40}运营单位|年度.{0,40}累计", text) and not _matches(
        r"充电设施.{0,20}(维护|维修|运维|故障|修复|应急|开放)|运营企业.{0,20}(维护|维修|运维|故障|修复|应急|开放)",
        text,
    ):
        s_actions = []
        flags.append("inventory_or_table_not_service_duty")
    if "availability_or_normal_operation" in s_actions and not _matches(
        r"在线率|可用率|完好率|充电设施.{0,20}(正常|稳定|连续)(运行|运营)|(?:正常|稳定|连续)(运行|运营).{0,20}充电设施|正常安全运行",
        text,
    ):
        s_actions = _remove_tokens(s_actions, {"availability_or_normal_operation"})
        flags.append("generic_operation_reference")
    if "service_qualification" in s_actions and not _matches(
        r"专职运行维护人员|运维管理力量|规范服务流程|运营企业.{0,20}(服务保障|服务流程)|运营单位.{0,20}(服务保障|服务流程)",
        text,
    ):
        s_actions = _remove_tokens(s_actions, {"service_qualification"})
        flags.append("generic_service_reference")

    r = has_facility and bool(r_actions or r_government)
    if has_grid and not _matches(
        r"运营数据|运行信息|充电数据|充电设施.*平台|平台.*充电设施|充电设施.*监控|充电设施.*监测",
        text,
    ):
        r = False
        flags.append("grid_or_connection_only")
    if has_vehicle and not _matches(r"充电设施|充换电设施|充电站|充电桩|运营数据|充电数据", text):
        r = False
        flags.append("vehicle_monitoring_not_charging_scope")
    if _matches(r"公交GPS|视频监控|车辆监控|监控车辆", text) and not _matches(
        r"充电设施.{0,18}(监控|监测|平台|数据)|充电站.{0,18}(监控|监测|平台|数据)|运营数据|充电数据",
        text,
    ):
        r = False
        flags.append("vehicle_monitoring_not_charging_scope")
    if has_manufacturing and not _matches(
        r"运营数据|充电设施.*平台|充电设施.*监控|充电设施.*监测", text
    ):
        r = False
        flags.append("manufacturing_or_research_scope")
    if has_manufacturing and _matches(r"证明|登记|车辆|用户", text) and not _matches(
        r"充电设施.{0,18}(平台|监控|监测|数据)", text
    ):
        r = False
        flags.append("manufacturing_or_research_scope")
    if _matches(r"(?:支持|引导).{0,60}(?:研发|技术攻关|专利|系统开发|开发与建设)", text) and _matches(
        r"车辆智能管理|车辆监控|动力电池|关键零部件|专利", text
    ) and not _matches(
        r"(?:接入|上传|报送|推送).{0,40}(?:平台|系统|数据|信息)|(?:实时监测|实时监控).{0,40}充电设施",
        text,
    ):
        r = False
        flags.append("manufacturing_or_research_scope")
    r_administrative_action = _matches(
        r"接入|纳入|上传|推送|报送信息|实时监控|实时监测|数据.{0,8}(上传|推送|共享|报送)|信息互联",
        text,
    ) and not _matches(r"数据采集协议", text)
    if has_administrative and not r_administrative_action:
        r = False
        flags.append("administrative_material_or_inventory")
    if _matches(r"证明文件|相关证明|证明材料|材料清单|报表|明细表", text) and not (
        has_modal and _matches(r"接入|纳入|上传|推送|报送", text)
    ):
        r = False
        flags.append("administrative_material_or_inventory")
    if _matches(r"主要设备(?:为|包括)|设备清单|配置设备", text) and not _matches(
        r"建设|建立|接入|纳入|上传|报送|实时监控|实时监测|数据.{0,16}(上传|报送|采集|共享)|信息互联",
        text,
    ):
        r = False
        flags.append("equipment_inventory_not_duty")
    past_platform_state = _matches(
        r"(?:已|已经|通过验收).{0,60}(接入|纳入).{0,40}(平台|系统)", text
    ) or _matches(r"证明.{0,80}(?:已|已经).{0,30}(接入|纳入).{0,30}(平台|系统)", text)
    prospective_duty = _matches(
        r"承诺|负责|不得|(?:需|应当|必须|须).{0,80}(接入|纳入|报送|上传|推送|共享|监测|平台)",
        text,
    )
    if past_platform_state and not prospective_duty:
        r = False
        flags.append("past_platform_status_not_duty")
    if has_encouragement and not (
        has_modal or _matches(r"具备|不得|符合|接入|纳入|保证|持续|实时", text)
    ) and not r_government:
        r = False
        flags.append("nonbinding_encouragement_or_plan")
    if r and set(r_actions) == {"information_interoperability"} and not _matches(
        r"平台|系统|信息|数据|接入|共享|上传|报送|采集", text
    ):
        r = False
        flags.append("generic_interoperability_plan")
    if r and _matches(r"补贴|补助|奖励|资金|支持方式", text) and not _matches(
        r"(?:必须|须|应当|(?<![应用适相响])应(?=当|由|对|负责|保障|确保|及时|建立|具备|按照|满足|提供|开放|进行|承担|配备|采取|做好|加强|开展|符合|维护|维修|修复|保证|保持)|负责|承诺).{0,80}(接入|纳入|上传|推送|实时|监测)|(?:接入|纳入).{0,30}(不予|取消).{0,20}(补贴|补助)",
        text,
    ):
        r = False
        flags.append("subsidy_reference_without_duty")
    if r and _matches(r"力争|逐步(?:形成|建成)|基本建成|建设目标|规划目标", text) and not _matches(
        r"必须|须|应当|(?<![应用适相响])应(?=当|由|对|负责|保障|确保|及时|建立|具备|按照|满足|提供|开放|进行|承担|配备|采取|做好|加强|开展|符合|接入|纳入|维护|维修|修复|保证|保持)|负责|运营企业|运营单位|主管部门|政府|接入.{0,16}(平台|系统)|上传|报送|实时监测|数据.{0,16}(上传|报送|采集|共享)",
        text,
    ):
        r = False
        flags.append("nonbinding_encouragement_or_plan")
    if _matches(r"(建设|改造|扩容).{0,18}(充电设施|配电|电网|接电|接入能力)", text) and not r_actions:
        r = False
        flags.append("physical_connection_not_information_duty")

    definition_only = _matches(r"本办法所称|本文件所称|即为|即指|是指|指在", text) and not _matches(
        r"负责|承担|承诺|应当|必须|须|具备|不得|不予", text
    )
    s_core = bool(
        _matches(
            r"运行维护|运维|维护|维修|检修|保养|修复|抢修|故障|离线桩|僵尸桩|应急保障|应急能力|应急救援|应急处置|在线率|可用率|完好率|正常运行|正常运营|稳定运营|连续稳定运营|专职运行维护人员|运维管理力量|规范服务流程|服务保障",
            text,
        )
        or explicit_public_access
    )
    s = has_facility and bool(s_actions) and s_core and not definition_only and (
        has_modal
        or s_condition
        or negative_condition
        or _matches(r"负责|承担|承诺|运营企业|运营单位|运营主体|不予补助|不得申请|取消.*资格", text)
        or (
            explicit_public_access
            and not _matches(r"规划目标|发展目标|建设目标|基本建成|逐步|力争|鼓励|倡导|支持", text)
        )
    )
    if definition_only:
        s = False
        flags.append("definition_only")
    if has_grid and not _matches(r"充电设施运营企业|充电设施运营单位|运营企业|运营单位|公共充电服务", text):
        s = False
        flags.append("grid_or_connection_only")
    if has_vehicle and not _matches(r"充电设施|充换电设施|充电站|充电桩|运营企业|运营单位", text):
        s = False
        flags.append("vehicle_monitoring_not_charging_scope")
    if _matches(r"公交GPS|视频监控|车辆监控|监控车辆", text) and not _matches(
        r"充电设施.{0,18}(运维|维护|维修|故障|应急|在线率|正常运行|开放)|充电站.{0,18}(运维|维护|维修|故障|应急|在线率|正常运行|开放)|运营企业|运营单位",
        text,
    ):
        s = False
        flags.append("vehicle_monitoring_not_charging_scope")
    if has_manufacturing:
        s = False
        flags.append("manufacturing_or_research_scope")
    if has_administrative and not (hard_service and s_condition):
        s = False
        flags.append("administrative_material_or_inventory")
    if _matches(str(patterns["private_use"]), text) and not _matches(
        r"对外|公共|运营企业|运营单位|公共充电服务", text
    ):
        s = False
        flags.append("private_residential_use")
    if _matches(str(patterns["generic_service"]), text) and not hard_service:
        s = False
        flags.append("generic_management_or_service")
    if _matches(r"运营补贴|运营补助", text) and not (hard_service and (s_condition or has_modal)):
        s = False
        flags.append("subsidy_reference_without_service_condition")
    explicit_service_obligation = _matches(
        r"必须|须|应当|(?<![应用适相响])应(?=当|由|对|负责|保障|确保|及时|建立|具备|按照|满足|提供|开放|进行|承担|配备|采取|做好|加强|开展|符合|接入|纳入|维护|维修|修复|保证|保持)|负责.{0,16}(维护|维修|运维|故障|修复|应急|运营|开放|服务)|承担.{0,16}(维护|维修|运维|故障|修复|应急|运营|开放|服务)|具备.{0,16}(能力|人员|体系)|不得|不予|取消|不低于|正常运营|正常运行",
        text,
    )
    if has_encouragement and not (s_condition or negative_condition or explicit_service_obligation):
        s = False
        flags.append("nonbinding_encouragement_or_plan")
    if _matches(r"积极争取|争取.*补助|支持.*建设|鼓励.*开放", text) and not _matches(
        r"必须|须|应当|(?<![应用适相响])应(?=当|由|对|负责|保障|确保|及时|建立|具备|按照|满足|提供|开放|进行|承担|配备|采取|做好|加强|开展|符合|接入|纳入|维护|维修|修复|保证|保持)|不得|不予|取消|不低于|具备|符合",
        text,
    ):
        s = False
        flags.append("nonbinding_encouragement_or_plan")
    if _matches(r"新能源汽车.{0,12}正常运营|车辆.{0,12}正常运营", text) and (
        not _matches(r"运营企业|运营单位", text) or _matches(r"建设.{0,15}正常运营", text)
    ):
        s = False
        flags.append("vehicle_operation_not_charging_service")
    if _matches(r"保养场|维修厂|维修服务中心", text) and not _matches(
        r"运营企业|运营单位|充电设施.{0,16}(维护|维修|运维)", text
    ):
        s = False
        flags.append("vehicle_repair_site_not_charging_service")
    if _matches(r"标准|规范|网络|体系|能力", text) and "maintenance_operations" in s_actions and not _matches(
        r"运营企业|运营单位|负责|应当|必须|须|充电设施.{0,12}(维护|维修|运维)", text
    ):
        s = False
        flags.append("generic_management_or_service")
    if _matches(r"平台|系统", text) and "maintenance_operations" in s_actions and not _matches(
        r"充电设施.{0,20}(维护|维修|运维)|运营企业.{0,20}(维护|维修|运维)|运营单位.{0,20}(维护|维修|运维)",
        text,
    ):
        s = False
        flags.append("platform_maintenance_not_facility_duty")

    scope_status = _candidate_scope_status(row)
    statuses = CANDIDATE_RULES["statuses"]
    assert isinstance(statuses, dict)
    if not r and not s:
        status = str(statuses["no_signal"])
        flags.append("no_qualifying_R_or_S_signal")
    elif scope_status != "within_adjudicated_release_scope":
        status = str(statuses["outside_scope"])
    elif _text(row.get("context")):
        status = str(statuses["requires_contextual_adjudication"])
    else:
        status = str(statuses["requires_contextual_adjudication_missing_context"])

    active_actions = _unique((r_actions if r else []) + (s_actions if s else []))
    requirement_type = "R+S" if r and s else ("R_only" if r else ("S_only" if s else "none"))
    return {
        "clause_id": _text(row.get("clause_id")),
        "gid": _text(row.get("gid")),
        "city_key": _text(row.get("city_key")),
        "later_year": _year(row.get("later_year")),
        "candidate_R": "1" if r else "0",
        "candidate_S": "1" if s else "0",
        "candidate_requirement_type": requirement_type,
        "candidate_action_tokens": ";".join(active_actions),
        "candidate_exclusion_flags": ";".join(_unique(flags)),
        "context_available": "1" if _text(row.get("context")) else "0",
        "candidate_scope_status": scope_status,
        "candidate_status": status,
    }


def screen_candidates(
    fields: Iterable[str], rows: list[dict[str, str]]
) -> tuple[list[dict[str, str]], dict[str, object]]:
    """Run the public candidate screen and mark every positive as non-final."""

    _require_columns(fields, CANDIDATE_REQUIRED_COLUMNS, "candidate CSV")
    _validate_rows(rows, "clause_id", "candidate CSV")
    _validate_rows(rows, "gid", "candidate CSV")
    ids = [_text(row["clause_id"]) for row in rows]
    if len(ids) != len(set(ids)):
        raise RuleInputError("Candidate CSV must contain unique clause_id values.")
    screened = [_screen_candidate_row(row) for row in rows]
    status_counts = Counter(row["candidate_status"] for row in screened)
    return screened, {
        "input_rows": len(rows),
        "output_rows": len(screened),
        "candidate_r_rows": sum(row["candidate_R"] == "1" for row in screened),
        "candidate_s_rows": sum(row["candidate_S"] == "1" for row in screened),
        "status_counts": dict(sorted(status_counts.items())),
        "boundary": "Candidate R/S signals require contextual adjudication and are not final published labels.",
    }


def candidate_project(
    fields: Iterable[str], rows: list[dict[str, str]]
) -> tuple[list[dict[str, str]], dict[str, object]]:
    """Compatibility alias for the candidate-screen operation."""

    return screen_candidates(fields, rows)


def _split_tokens(value: object) -> set[str]:
    return {
        token.strip()
        for token in re.split(str(PROJECTION_RULES["token_separator_pattern"]), _text(value))
        if token.strip()
    }


def _projection_definition(label: str) -> dict[str, object]:
    labels = PROJECTION_RULES["function_labels"]
    assert isinstance(labels, dict)
    definition = labels[label]
    if not isinstance(definition, dict):
        raise RuleInputError(f"Projection definition for {label} is malformed.")
    return definition


def _text_condition_flags(row: Mapping[str, str]) -> tuple[bool, bool]:
    """Apply the narrow no-numeric-condition fallbacks in the public rulebook."""

    duration = _projection_definition("continuous_operation_payment")
    measurable = _projection_definition("measurable_subsidy")
    text = "".join(
        (
            _text(row.get("quote")),
            _text(row.get("eligibility_condition")),
            _text(row.get("constraint_form")),
            _text(row.get("provision_form")),
        )
    )
    duration_or_payment = _matches_any(duration["text_fallback_terms"], text) or _matches(
        str(duration["text_fallback_regex"]), text
    )
    measurable_signal = _matches_any(measurable["text_fallback_terms"], text)
    return bool(duration_or_payment), bool(measurable_signal)


INFO_TOKENS = set(str(x) for x in _projection_definition("information_supervision")["tokens"])
MAINTENANCE_TOKENS = set(str(x) for x in _projection_definition("operation_maintenance")["tokens"])
DURATION_METRICS = set(str(x) for x in _projection_definition("continuous_operation_payment")["numeric_metrics"])
MEASURABLE_METRICS = set(str(x) for x in _projection_definition("measurable_subsidy")["numeric_metrics"])


def project_adjudicated_attributes(
    document_fields: Iterable[str],
    documents: list[dict[str, str]],
    attribute_fields: Iterable[str],
    attributes: list[dict[str, str]],
    numeric_fields: Iterable[str],
    numeric_conditions: list[dict[str, str]],
) -> tuple[list[dict[str, str]], dict[str, object]]:
    """Project reader-supplied adjudicated metadata to four function labels."""

    _require_columns(document_fields, DOCUMENT_COLUMNS, "documents CSV")
    _require_columns(attribute_fields, ATTRIBUTE_COLUMNS, "attributes CSV")
    _require_columns(numeric_fields, NUMERIC_COLUMNS, "numeric-conditions CSV")
    _validate_rows(documents, "gid", "documents CSV")
    _validate_rows(attributes, "gid", "attributes CSV")
    _validate_rows(attributes, "clause_id", "attributes CSV")
    _validate_rows(numeric_conditions, "gid", "numeric-conditions CSV")
    _validate_rows(numeric_conditions, "clause_id", "numeric-conditions CSV")

    document_gids = [_text(row["gid"]) for row in documents]
    if len(document_gids) != len(set(document_gids)):
        raise RuleInputError("Documents CSV must contain unique gid values.")
    eligible_gids = {
        _text(row["gid"])
        for row in documents
        if _bool(row["scope_eligible"]) and _in_window(row["later_year"])
    }
    retained_status = str(PROJECTION_RULES["retained_attribute_status"])
    retained = [
        row
        for row in attributes
        if _text(row["gid"]) in eligible_gids
        and _text(row["attribute_record_status"]) == retained_status
        and _in_window(row["later_year"])
    ]
    retained_ids = [_text(row["clause_id"]) for row in retained]
    if len(retained_ids) != len(set(retained_ids)):
        raise RuleInputError("Retained adjudicated attributes must have unique clause_id values.")

    metrics_by_clause: dict[str, list[str]] = defaultdict(list)
    numeric_used = 0
    for row in numeric_conditions:
        if _text(row["gid"]) in eligible_gids and _in_window(row["later_year"]):
            metrics_by_clause[_text(row["clause_id"])].append(_text(row["metric"]))
            numeric_used += 1

    projected: list[dict[str, str]] = []
    ordered = sorted(
        retained,
        key=lambda row: (
            _number(row["later_year"])
            if _number(row["later_year"]) is not None
            else math.inf,
            _text(row["city_key"]),
            _text(row["gid"]),
            _text(row["clause_id"]),
        ),
    )
    projection_status = str(PROJECTION_RULES["projection_status"])
    for row in ordered:
        clause_id = _text(row["clause_id"])
        tokens = _split_tokens(row["subfunction"]) | _split_tokens(row["action"])
        metrics = set(metrics_by_clause.get(clause_id, []))
        r_flag = _role_flag(row["R"])
        s_flag = _role_flag(row["S"])
        duration_numeric = bool(metrics & DURATION_METRICS)
        measurable_numeric = bool(metrics & MEASURABLE_METRICS)
        duration_text = measurable_text = False
        if not duration_numeric and not measurable_numeric:
            duration_text, measurable_text = _text_condition_flags(row)
        projected.append(
            {
                "clause_id": clause_id,
                "gid": _text(row["gid"]),
                "city_key": _text(row["city_key"]),
                "later_year": _year(row["later_year"]),
                "R": "1" if r_flag else "0",
                "S": "1" if s_flag else "0",
                "information_supervision": "1" if r_flag and bool(tokens & INFO_TOKENS) else "0",
                "operation_maintenance": "1" if s_flag and bool(tokens & MAINTENANCE_TOKENS) else "0",
                "continuous_operation_payment": "1" if duration_numeric or duration_text else "0",
                "measurable_subsidy": "1"
                if measurable_numeric
                or (
                    not duration_numeric
                    and not measurable_numeric
                    and measurable_text
                    and _bool(row["eligibility_condition"])
                )
                else "0",
                "projection_status": projection_status,
            }
        )

    return projected, {
        "eligible_document_gids": len(eligible_gids),
        "retained_attribute_rows": len(retained),
        "numeric_condition_rows_used": numeric_used,
        "output_rows": len(projected),
        "function_counts": {
            name: sum(row[name] == "1" for row in projected) for name in FUNCTIONS
        },
        "r_count": sum(row["R"] == "1" for row in projected),
        "s_count": sum(row["S"] == "1" for row in projected),
        "boundary": "Input attributes must already contain contextual and manual adjudications; this projection does not recreate them.",
    }


def project(
    document_fields: Iterable[str],
    documents: list[dict[str, str]],
    attribute_fields: Iterable[str],
    attributes: list[dict[str, str]],
    numeric_fields: Iterable[str],
    numeric_conditions: list[dict[str, str]],
) -> tuple[list[dict[str, str]], dict[str, object]]:
    """Compatibility alias for projection from adjudicated attributes."""

    return project_adjudicated_attributes(
        document_fields,
        documents,
        attribute_fields,
        attributes,
        numeric_fields,
        numeric_conditions,
    )


def _write_rows(
    path: Path, columns: Iterable[str], rows: Iterable[Mapping[str, str]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(columns)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: _text(row.get(column)) for column in fields})


def write_candidate_screen(path: Path, rows: Iterable[Mapping[str, str]]) -> None:
    """Write candidate labels and status only."""

    _write_rows(path, CANDIDATE_OUTPUT_COLUMNS, rows)


def write_projection(path: Path, rows: Iterable[Mapping[str, str]]) -> None:
    """Write projected labels and status only."""

    _write_rows(path, PROJECTION_OUTPUT_COLUMNS, rows)
