from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any


HIGH_RISK_TERMS = (
    "vote",
    "votes",
    "voted",
    "voter",
    "bond",
    "bonds",
    "edge",
    "edges",
    "relation",
    "relations",
    "count",
    "total",
    "containing",
    "with",
    "percentage",
    "percent",
    "legal status",
    "format",
    "cash withdrawal",
    "withdrawal",
    "list all",
)

SEMANTIC_REPAIR_TERMS = (
    "count",
    "total",
    "containing",
    "with",
    "bond",
    "bonds",
    "edge",
    "edges",
    "relation",
    "relations",
    "vote",
    "votes",
    "voted",
    "voter",
    "percentage",
    "percent",
    "legal status",
    "withdrawal",
    "list all",
)

ID_LIKE_COLUMNS = {
    "id",
    "trans_id",
    "transaction_id",
    "post_id",
    "atom_id",
    "card_id",
    "race_id",
    "school_id",
    "event_id",
    "member_id",
    "driver_id",
    "constructor_id",
}

INVALID_SCALAR_VALUES = {
    "",
    "undefined",
    "undef",
    "nan",
    "inf",
    "infinity",
    "null",
    "none",
}


@dataclass(frozen=True, slots=True)
class Candidate:
    attempt: int
    attempt_mode: str
    run_result: dict[str, Any]
    prediction_csv_path: Path | None
    summary: dict[str, Any]
    normalized_csv: str | None


def is_list_question(question: str) -> bool:
    lowered = question.lower()
    return any(
        marker in lowered
        for marker in (
            "list",
            "list all",
            "show",
            "show records",
            "show entities",
            "provide records",
            "provide entities",
            "which ",
            "who ",
            "what are ",
            "find all",
            "return all",
            "show all",
            "give all",
        )
    )


def is_scalar_question(question: str) -> bool:
    lowered = question.lower()
    scalar_markers = (
        "count",
        "how many",
        "total",
        "percentage",
        "percent",
        "average",
        "mean",
        "median",
        "maximum",
        "minimum",
        "max ",
        "min ",
        "sum ",
        "ratio",
        "rate",
        "number of",
    )
    return any(marker in lowered for marker in scalar_markers) and not is_list_question(question)


def allows_empty_answer(question: str) -> bool:
    lowered = question.lower()
    return any(marker in lowered for marker in ("no records", "without records", "none", "no matching"))


def explicitly_requests_multiple_fields(question: str) -> bool:
    lowered = question.lower()
    return any(
        marker in lowered
        for marker in (
            " and ",
            "with their",
            "including",
            "type and",
            "score and",
            "average and",
            "columns",
            "fields",
            "attributes",
            "first name and last name",
            "first_name and last_name",
            "name and",
            "id and",
            "along with",
            "together with",
        )
    )


def high_risk_question_reason(question: str) -> str | None:
    lowered = question.lower()
    for term in HIGH_RISK_TERMS:
        if " " in term:
            if term in lowered:
                return f"high-risk question term: {term}"
            continue
        if re.search(rf"\b{re.escape(term)}\b", lowered):
            return f"high-risk question term: {term}"
    return None


def semantic_repair_question_reason(question: str) -> str | None:
    lowered = question.lower()
    for term in SEMANTIC_REPAIR_TERMS:
        if " " in term:
            if term in lowered:
                return f"semantic repair question term: {term}"
            continue
        if re.search(rf"\b{re.escape(term)}\b", lowered):
            return f"semantic repair question term: {term}"
    return None


def should_use_semantic_repair(question: str, reasons: list[str]) -> bool:
    if semantic_repair_question_reason(question) is None:
        return False
    return any("high-risk question term:" in reason.lower() for reason in reasons)


def _read_prediction_csv(path: Path | None) -> tuple[list[str], list[list[str]], str | None]:
    if path is None or not path.exists():
        return [], [], None
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            return [], [], ""
        rows = [row for row in reader]

    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return header, rows, buffer.getvalue()


def _step_action(step: Any) -> str | None:
    if not isinstance(step, dict):
        return None
    action = step.get("action")
    return action if isinstance(action, str) else None


def _called_tool(step: Any, tool_name: str) -> bool:
    if not isinstance(step, dict):
        return False
    if step.get("action") == tool_name:
        return True
    observation = step.get("observation")
    return isinstance(observation, dict) and observation.get("tool") == tool_name


def summarize_candidate(
    *,
    attempt: int,
    attempt_mode: str = "normal",
    run_result: dict[str, Any],
    prediction_csv_path: Path | None,
    max_steps: int,
) -> Candidate:
    columns, rows, normalized_csv = _read_prediction_csv(prediction_csv_path)
    steps = run_result.get("steps", [])
    steps_count = len(steps) if isinstance(steps, list) else 0
    error_count = sum(1 for step in steps if _step_action(step) == "__error__") if isinstance(steps, list) else 0
    answer_called = any(_called_tool(step, "answer") for step in steps) if isinstance(steps, list) else False
    answer_csv_called = any(_called_tool(step, "answer_csv") for step in steps) if isinstance(steps, list) else False

    summary = {
        "attempt": attempt,
        "attempt_mode": attempt_mode,
        "exists": prediction_csv_path is not None and prediction_csv_path.exists(),
        "cols": len(columns),
        "rows": len(rows),
        "header": columns,
        "first_data_row": rows[0] if rows else None,
        "seconds": run_result.get("e2e_elapsed_seconds"),
        "steps": steps_count,
        "error_count": error_count,
        "answer_called": answer_called,
        "answer_csv_called": answer_csv_called,
        "succeeded": bool(run_result.get("succeeded")),
        "failure_reason": run_result.get("failure_reason"),
        "near_max_steps": steps_count >= max(1, max_steps - 2),
        "board_mode": run_result.get("board_mode"),
        "total_budget_seconds": run_result.get("total_budget_seconds"),
        "task_budget_seconds": run_result.get("task_budget_seconds"),
        "candidate_timeout_seconds": run_result.get("candidate_timeout_seconds"),
        "repair_timeout_seconds": run_result.get("repair_timeout_seconds"),
        "global_remaining_seconds_before_task": run_result.get("global_remaining_seconds_before_task"),
        "skipped_extra_attempt_reason": run_result.get("skipped_extra_attempt_reason"),
    }
    return Candidate(
        attempt=attempt,
        attempt_mode=attempt_mode,
        run_result=run_result,
        prediction_csv_path=prediction_csv_path,
        summary=summary,
        normalized_csv=normalized_csv,
    )


def trigger_reasons(question: str, candidate: Candidate, *, max_steps: int) -> list[str]:
    summary = candidate.summary
    reasons: list[str] = []
    if not summary["exists"]:
        reasons.append("missing prediction.csv")
    if summary["error_count"] > 0:
        reasons.append("trace contains __error__")
    if summary["steps"] >= max(1, max_steps - 2):
        reasons.append("steps near max_steps")
    if summary["exists"] and summary["cols"] == 0:
        reasons.append("prediction.csv has no columns")

    list_question = is_list_question(question)
    explicit_multi = explicitly_requests_multiple_fields(question)
    if summary["exists"] and list_question and summary["rows"] == 0:
        reasons.append("list question returned 0 rows")
    if summary["exists"] and list_question and summary["cols"] > 3:
        reasons.append("list question returned many columns")
    if summary["exists"] and summary["answer_csv_called"] and summary["cols"] > 3 and not explicit_multi:
        reasons.append("answer_csv returned many columns without explicit multi-field request")

    high_risk_reason = high_risk_question_reason(question)
    if high_risk_reason is not None:
        reasons.append(high_risk_reason)
    return reasons


def _is_empty(candidate: Candidate) -> bool:
    return candidate.summary["cols"] == 0 or candidate.summary["rows"] == 0


def _has_id_like_single_column(candidate: Candidate) -> bool:
    header = candidate.summary["header"]
    if len(header) != 1:
        return False
    normalized = re.sub(r"[^a-z0-9_]+", "_", str(header[0]).strip().lower()).strip("_")
    return normalized in ID_LIKE_COLUMNS or normalized.endswith("_id")


def _scalar_value(candidate: Candidate) -> str | None:
    if candidate.summary["cols"] != 1 or candidate.summary["rows"] != 1:
        return None
    first_row = candidate.summary.get("first_data_row")
    if not isinstance(first_row, list):
        return ""
    return str(first_row[0]) if first_row else ""


def _is_invalid_scalar(candidate: Candidate) -> bool:
    value = _scalar_value(candidate)
    if value is None:
        return False
    return value.strip().lower() in INVALID_SCALAR_VALUES


def _is_valid_scalar(candidate: Candidate) -> bool:
    value = _scalar_value(candidate)
    if value is None:
        return False
    return value.strip().lower() not in INVALID_SCALAR_VALUES


def _parse_scalar_number(value: str) -> Decimal | None:
    try:
        return Decimal(value.strip())
    except InvalidOperation:
        return None


def _scalar_numbers_equivalent(left: Decimal, right: Decimal) -> bool:
    if not left.is_finite() or not right.is_finite():
        return False
    tolerance = max(
        Decimal("0.000001"),
        Decimal("0.0001") * max(abs(left), abs(right), Decimal(1)),
    )
    return abs(left - right) <= tolerance


def _scalar_compare_key(value: str) -> tuple[str, Decimal | str]:
    stripped = value.strip()
    number = _parse_scalar_number(stripped)
    if number is not None:
        return ("number", number)
    return ("text", stripped.lower())


def _scalar_values_numerically_equivalent(left: str, right: str) -> bool:
    left_number = _parse_scalar_number(left)
    right_number = _parse_scalar_number(right)
    if left_number is None or right_number is None:
        return False
    return _scalar_numbers_equivalent(left_number, right_number)


def _scalar_values_differ(left: str, right: str) -> bool:
    if _scalar_values_numerically_equivalent(left, right):
        return False
    return _scalar_compare_key(left) != _scalar_compare_key(right)


def _is_clean_trace(candidate: Candidate) -> bool:
    return int(candidate.summary["error_count"]) == 0 and not bool(candidate.summary["near_max_steps"])


def _cleaner_than(left: Candidate, right: Candidate) -> bool:
    return _trace_quality(left) < _trace_quality(right)


def _is_semantic_repair_scalar_preference_candidate(candidate: Candidate) -> bool:
    error_count = int(candidate.summary["error_count"])
    return (
        candidate.attempt_mode == "semantic_repair"
        and candidate.summary["exists"]
        and candidate.summary["rows"] == 1
        and candidate.summary["cols"] == 1
        and not _is_invalid_scalar(candidate)
        and bool(candidate.summary["succeeded"])
        and not bool(candidate.summary["near_max_steps"])
        and (bool(candidate.summary["answer_called"]) or bool(candidate.summary["answer_csv_called"]))
        and error_count <= 5
    )


def _choose_semantic_repair_scalar_candidate(question: str, candidates: list[Candidate]) -> Candidate | None:
    if high_risk_question_reason(question) is None or semantic_repair_question_reason(question) is None:
        return None

    normal_scalars = [
        candidate
        for candidate in candidates
        if candidate.attempt_mode == "normal" and _is_valid_scalar(candidate)
    ]
    repair_scalars = [
        candidate
        for candidate in candidates
        if _is_semantic_repair_scalar_preference_candidate(candidate)
    ]
    for repair in sorted(repair_scalars, key=lambda item: item.attempt):
        repair_value = _scalar_value(repair)
        if repair_value is None:
            continue
        for normal in sorted(normal_scalars, key=lambda item: item.attempt):
            normal_value = _scalar_value(normal)
            if normal_value is None or not _scalar_values_differ(normal_value, repair_value):
                continue
            if int(normal.summary["error_count"]) > 0 or _cleaner_than(repair, normal):
                return repair
            return repair
    return None


def _choose_numerically_equivalent_scalar_candidate(candidates: list[Candidate]) -> Candidate | None:
    normal_scalars = [
        candidate
        for candidate in candidates
        if candidate.attempt_mode == "normal" and _is_valid_scalar(candidate)
    ]
    repair_scalars = [
        candidate
        for candidate in candidates
        if candidate.attempt_mode == "semantic_repair" and _is_valid_scalar(candidate)
    ]

    for repair in sorted(repair_scalars, key=lambda item: item.attempt):
        repair_value = _scalar_value(repair)
        if repair_value is None:
            continue
        repair_number = _parse_scalar_number(repair_value)
        if repair_number is None:
            continue
        for normal in sorted(normal_scalars, key=lambda item: item.attempt):
            normal_value = _scalar_value(normal)
            if normal_value is None:
                continue
            normal_number = _parse_scalar_number(normal_value)
            if normal_number is None:
                continue
            if _scalar_numbers_equivalent(normal_number, repair_number):
                better = _choose_by_trace_quality([normal, repair])
                if better is not None:
                    return better
                return sorted([normal, repair], key=lambda item: item.attempt)[0]
    return None


def _normalize_column_name(column: str) -> str:
    return re.sub(r"[^a-z0-9_]+", "_", column.strip().lower()).strip("_")


def _question_mentions_name_without_id(question: str) -> bool:
    lowered = question.lower()
    return re.search(r"\bname\b", lowered) is not None and re.search(r"\bid\b", lowered) is None


def choose_narrow_id_like_column(question: str, header: list[str]) -> str | None:
    if (
        not is_list_question(question)
        or explicitly_requests_multiple_fields(question)
        or _question_mentions_name_without_id(question)
        or len(header) <= 1
    ):
        return None

    preferred = (
        "trans_id",
        "transaction_id",
        "post_id",
        "atom_id",
        "card_id",
        "race_id",
        "school_id",
        "event_id",
        "member_id",
        "driver_id",
        "constructor_id",
        "id",
    )
    normalized_to_original = {_normalize_column_name(column): column for column in header}
    for column in preferred:
        if column in normalized_to_original:
            return normalized_to_original[column]
    return None


def _trace_quality(candidate: Candidate) -> tuple[int, int, int]:
    summary = candidate.summary
    return (
        int(summary["error_count"]),
        int(bool(summary["near_max_steps"])),
        int(summary["steps"]),
    )


def _choose_by_trace_quality(candidates: list[Candidate]) -> Candidate | None:
    if not candidates:
        return None
    ranked = sorted(candidates, key=lambda item: (_trace_quality(item), item.attempt))
    best = ranked[0]
    if len(ranked) == 1:
        return best
    return best if _trace_quality(best) < _trace_quality(ranked[1]) else None


def select_candidate(question: str, candidates: list[Candidate]) -> tuple[Candidate, str]:
    existing = [candidate for candidate in candidates if candidate.summary["exists"]]
    if len(existing) == 1:
        return existing[0], "only one candidate has prediction.csv"
    if not existing:
        return sorted(candidates, key=lambda item: item.attempt)[0], "no candidate has prediction.csv; kept earliest"

    non_empty = [candidate for candidate in existing if not _is_empty(candidate)]
    if non_empty and len(non_empty) < len(existing) and not allows_empty_answer(question):
        existing = non_empty
        if len(existing) == 1:
            return existing[0], "selected non-empty prediction over empty candidate"

    normalized_values = {candidate.normalized_csv for candidate in existing}
    if len(normalized_values) == 1:
        return sorted(existing, key=lambda item: item.attempt)[0], "normalized CSVs identical; kept earliest"

    if is_list_question(question):
        non_empty_list = [candidate for candidate in existing if not _is_empty(candidate)]
        if non_empty_list:
            existing = non_empty_list
        if not explicitly_requests_multiple_fields(question):
            id_like = [candidate for candidate in existing if _has_id_like_single_column(candidate)]
            if id_like:
                return sorted(id_like, key=lambda item: item.attempt)[0], "list question: selected id-like single-column candidate"
            min_cols = min(candidate.summary["cols"] for candidate in existing)
            narrower = [candidate for candidate in existing if candidate.summary["cols"] == min_cols]
            if len(narrower) < len(existing):
                return sorted(narrower, key=lambda item: item.attempt)[0], "list question: selected fewer-column candidate"

    if is_scalar_question(question):
        valid_scalars = [candidate for candidate in existing if _is_valid_scalar(candidate)]
        invalid_scalars = [candidate for candidate in existing if _is_invalid_scalar(candidate)]
        if valid_scalars and invalid_scalars:
            better = _choose_by_trace_quality(valid_scalars)
            if better is not None:
                return better, "scalar question: avoided invalid scalar candidate"
            return sorted(valid_scalars, key=lambda item: item.attempt)[0], (
                "scalar question: avoided invalid scalar candidate"
            )

        numerically_equivalent = _choose_numerically_equivalent_scalar_candidate(existing)
        if numerically_equivalent is not None:
            return numerically_equivalent, (
                "scalar question: numerically equivalent values; kept cleaner/earlier candidate"
            )

        semantic_repair = _choose_semantic_repair_scalar_candidate(question, existing)
        if semantic_repair is not None:
            if int(semantic_repair.summary["error_count"]) > 0:
                return semantic_repair, (
                    "semantic repair scalar candidate preferred for high-risk target-entity question; "
                    "semantic repair scalar candidate preferred despite minor trace errors"
                )
            return semantic_repair, (
                "semantic repair scalar candidate preferred for high-risk target-entity question"
            )

        better = _choose_by_trace_quality(existing)
        if better is not None:
            return better, "scalar question: selected cleaner, shorter trace"
        first_success = [
            candidate
            for candidate in sorted(existing, key=lambda item: item.attempt)
            if candidate.summary["succeeded"]
        ]
        if first_success:
            return first_success[0], "scalar question: ambiguous values; kept first successful candidate"

    return sorted(existing, key=lambda item: item.attempt)[0], "ambiguous candidates; kept first candidate"


def selection_payload(
    *,
    selected: Candidate,
    reason: str,
    trigger_reasons: list[str],
    candidates: list[Candidate],
    postprocess: dict[str, Any] | None = None,
    budget: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "selected_attempt": selected.attempt,
        "selected_attempt_mode": selected.attempt_mode,
        "reason": reason,
        "trigger_reasons": list(trigger_reasons),
        "candidates": [candidate.summary for candidate in sorted(candidates, key=lambda item: item.attempt)],
    }
    if budget is not None:
        payload.update(budget)
    if postprocess is not None:
        payload.update(postprocess)
    return payload
