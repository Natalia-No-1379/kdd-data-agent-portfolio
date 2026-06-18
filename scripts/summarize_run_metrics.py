#!/usr/bin/env python3
"""Local evaluator and diagnostics for public/demo tasks.

This script intentionally does not affect the official submission logic.  It is
only a local scorer when gold files are available under data/public/output.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
GOLD_ROOT = ROOT / "data" / "public" / "output"
INPUT_ROOT = ROOT / "data" / "public" / "input"
RUNS_ROOT = ROOT / "artifacts" / "runs"
NULLS = {"", "null", "none", "nan", "nat", "<na>", "na", "n/a"}
DIFFICULTIES = ("easy", "medium", "hard", "extreme")
LAMBDAS = (0.05, 0.1, 0.2)


def get_max_steps_threshold() -> int:
    raw = os.environ.get("DATA_AGENT_EVAL_MAX_STEPS_THRESHOLD")
    if raw is None:
        return 24
    try:
        value = int(raw)
    except ValueError:
        return 24
    return value if value > 0 else 24


MAX_STEPS_THRESHOLD = get_max_steps_threshold()

NUMBER_RE = re.compile(
    r"[-+]?(?:(?:\d{1,3}(?:,\d{3})+)|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?"
)
ISO_DT_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ][0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.\d+)?(?:Z|[+-][0-9]{2}:?[0-9]{2})$"
)
CURRENCY_OR_PERCENT_RE = re.compile(r"[%$€£¥₹]|(?:^|\s)(?:USD|EUR|GBP|CNY|JPY|RMB)\s*[-+]?\d", re.I)


@dataclass
class CsvData:
    path: Path
    status: str
    header: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    cols: list[tuple[str, ...]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    possible_percent_or_currency: bool = False
    error: str | None = None


@dataclass
class TraceInfo:
    trace_missing: bool = True
    succeeded: bool | None = None
    failure_reason: str | None = None
    e2e_elapsed_seconds: float | None = None
    steps_count: int | None = None
    error_actions: int = 0
    called_answer: bool = False
    called_answer_csv: bool = False
    trace_error: str | None = None


@dataclass
class TaskInfo:
    task_id: str
    difficulty: str = "unknown"
    question: str = ""


@dataclass
class TaskResult:
    task_id: str
    difficulty: str
    question: str
    score: float = 0.0
    scores_by_lam: dict[float, float] = field(default_factory=dict)
    matched: int = 0
    gold_cols: int = 0
    pred_cols: int = 0
    extra_cols: int = 0
    recall: float = 0.0
    penalty: float = 0.0
    status: str = "unknown"
    csv_warnings: list[str] = field(default_factory=list)
    possible_percent_or_currency: bool = False
    possible_name_relaxed_match: bool = False
    trace: TraceInfo = field(default_factory=TraceInfo)

    @property
    def is_missing(self) -> bool:
        return self.status == "missing_prediction"

    @property
    def max_steps_or_missing_related(self) -> bool:
        if self.is_missing:
            return True
        if self.trace.trace_missing:
            return True
        return (self.trace.steps_count or 0) >= MAX_STEPS_THRESHOLD


@dataclass
class RunEval:
    run_dir: Path
    task_results: list[TaskResult]

    @property
    def run_id(self) -> str:
        return self.run_dir.name


def natural_task_key(path_or_name: Path | str) -> tuple[int, str]:
    name = path_or_name.name if isinstance(path_or_name, Path) else path_or_name
    m = re.search(r"task_(\d+)", name)
    return (int(m.group(1)) if m else 10**9, name)


def fmt_float(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "NA"
    return f"{value:.{digits}f}"


def short_text(text: str, limit: int = 90) -> str:
    one_line = re.sub(r"\s+", " ", text or "").strip()
    if len(one_line) <= limit:
        return one_line
    return one_line[: max(0, limit - 3)].rstrip() + "..."


def normalize_cell(value: Any) -> tuple[str, bool]:
    """Normalize values for column signatures and flag special numeric-looking cells."""

    if value is None:
        return "", False

    s = str(value).strip().replace("\r", "").replace("\n", "")
    if s.lower() in NULLS:
        return "", False

    possible_percent_or_currency = bool(CURRENCY_OR_PERCENT_RE.search(s))
    if possible_percent_or_currency:
        return s, True

    # Only timezone-aware datetimes are normalized. Date-only or naive datetimes
    # are left untouched to avoid creating local assumptions.
    if ISO_DT_RE.fullmatch(s):
        dt_s = s.replace("Z", "+00:00")
        if re.search(r"[+-]\d{2}\d{2}$", dt_s):
            dt_s = dt_s[:-5] + dt_s[-5:-2] + ":" + dt_s[-2:]
        try:
            dt = datetime.fromisoformat(dt_s)
            if dt.tzinfo is not None:
                utc = dt.astimezone(timezone.utc).replace(microsecond=0)
                return utc.isoformat().replace("+00:00", "Z"), False
        except ValueError:
            pass

    if NUMBER_RE.fullmatch(s):
        try:
            d = Decimal(s.replace(",", ""))
            rounded = d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            return format(rounded, "f"), False
        except (InvalidOperation, ValueError):
            pass

    return s, False


def read_csv_data(path: Path) -> CsvData:
    if not path.exists():
        return CsvData(path=path, status="missing")

    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f, strict=True)
            raw_rows = list(reader)
    except UnicodeDecodeError as exc:
        return CsvData(path=path, status="unicode_error", error=str(exc))
    except csv.Error as exc:
        return CsvData(path=path, status="malformed_csv", error=str(exc))
    except OSError as exc:
        return CsvData(path=path, status="read_error", error=str(exc))

    if not raw_rows:
        return CsvData(path=path, status="empty_file")

    header = [str(x) for x in raw_rows[0]]
    warnings: list[str] = []
    if not header or all(str(x).strip() == "" for x in header):
        warnings.append("blank_header")

    max_width = max((len(row) for row in raw_rows), default=len(header))
    if max_width > len(header):
        warnings.append(f"extra_cells_preserved:{max_width - len(header)}")
        for idx in range(len(header), max_width):
            header.append(f"__extra_col_{idx - len(raw_rows[0]) + 1}")

    rows: list[list[str]] = []
    for row in raw_rows[1:]:
        padded = list(row) + [""] * (len(header) - len(row))
        if len(row) < len(header):
            warnings.append("short_row_padded")
        rows.append(padded[: len(header)])

    status = "ok"
    if not raw_rows[1:]:
        status = "header_only"
        if header and all(looks_like_data_cell(x) for x in header):
            status = "no_header_suspected"
    elif header and all(looks_like_data_cell(x) for x in header):
        status = "no_header_suspected"

    cols: list[tuple[str, ...]] = []
    possible_percent_or_currency = False
    for col_idx in range(len(header)):
        col: list[str] = []
        for row in rows:
            normalized, flagged = normalize_cell(row[col_idx] if col_idx < len(row) else "")
            possible_percent_or_currency = possible_percent_or_currency or flagged
            col.append(normalized)
        cols.append(tuple(sorted(col)))

    return CsvData(
        path=path,
        status=status,
        header=header,
        rows=rows,
        cols=cols,
        warnings=sorted(set(warnings)),
        possible_percent_or_currency=possible_percent_or_currency,
    )


def looks_like_data_cell(value: Any) -> bool:
    s = str(value).strip()
    if s.lower() in NULLS:
        return True
    if NUMBER_RE.fullmatch(s):
        return True
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[T ].*)?", s):
        return True
    return False


def score_columns(pred_cols: list[tuple[str, ...]], gold_cols: list[tuple[str, ...]], lam: float) -> dict[str, float | int]:
    if not pred_cols or not gold_cols:
        gold_n = len(gold_cols)
        pred_n = len(pred_cols)
        return {
            "score": 0.0,
            "matched": 0,
            "gold_cols": gold_n,
            "pred_cols": pred_n,
            "extra_cols": pred_n,
            "recall": 0.0,
            "penalty": lam if pred_n else 0.0,
        }

    pred_counter = Counter(pred_cols)
    gold_counter = Counter(gold_cols)
    matched = sum(min(gcount, pred_counter.get(sig, 0)) for sig, gcount in gold_counter.items())

    gold_n = len(gold_cols)
    pred_n = len(pred_cols)
    extra = max(pred_n - matched, 0)
    recall = matched / gold_n if gold_n else 0.0
    penalty = lam * (extra / pred_n) if pred_n else 0.0
    score = max(0.0, recall - penalty)
    return {
        "score": score,
        "matched": matched,
        "gold_cols": gold_n,
        "pred_cols": pred_n,
        "extra_cols": extra,
        "recall": recall,
        "penalty": penalty,
    }


def possible_name_relaxed_match(gold: CsvData, pred: CsvData) -> bool:
    """Detect likely first/last-name split-vs-joined mismatches without changing score."""

    if not gold.rows or not pred.rows:
        return False

    gold_sigs = set(gold.cols)
    pred_sigs = set(pred.cols)
    if joined_pair_matches(gold, pred_sigs):
        return True
    if joined_pair_matches(pred, gold_sigs):
        return True
    return False


def joined_pair_matches(source: CsvData, target_sigs: set[tuple[str, ...]]) -> bool:
    row_count = len(source.rows)
    if row_count == 0 or len(source.header) < 2:
        return False

    for left in range(len(source.header)):
        for right in range(len(source.header)):
            if left == right:
                continue
            joined: list[str] = []
            non_empty_pairs = 0
            for row in source.rows:
                a, _ = normalize_cell(row[left] if left < len(row) else "")
                b, _ = normalize_cell(row[right] if right < len(row) else "")
                if a and b:
                    non_empty_pairs += 1
                    joined.append(f"{a} {b}")
                else:
                    joined.append(a or b)

            if non_empty_pairs < max(2, math.ceil(row_count * 0.5)):
                continue
            if tuple(sorted(joined)) in target_sigs:
                return True
    return False


def read_task_info(task_id: str) -> TaskInfo:
    task_path = INPUT_ROOT / task_id / "task.json"
    try:
        with task_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        return TaskInfo(
            task_id=task_id,
            difficulty=str(data.get("difficulty") or "unknown"),
            question=str(data.get("question") or ""),
        )
    except (OSError, json.JSONDecodeError):
        return TaskInfo(task_id=task_id)


def read_trace_info(path: Path) -> TraceInfo:
    if not path.exists():
        return TraceInfo(trace_missing=True)

    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        return TraceInfo(trace_missing=False, trace_error=str(exc))

    steps = data.get("steps") if isinstance(data, dict) else []
    if not isinstance(steps, list):
        steps = []

    actions = [str(step.get("action", "")) for step in steps if isinstance(step, dict)]
    return TraceInfo(
        trace_missing=False,
        succeeded=data.get("succeeded") if isinstance(data, dict) else None,
        failure_reason=data.get("failure_reason") if isinstance(data, dict) else None,
        e2e_elapsed_seconds=to_float(data.get("e2e_elapsed_seconds")) if isinstance(data, dict) else None,
        steps_count=len(steps),
        error_actions=sum(1 for action in actions if action == "__error__"),
        called_answer=any(action == "answer" for action in actions),
        called_answer_csv=any(action == "answer_csv" for action in actions),
    )


def to_float(value: Any) -> float | None:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def gold_task_ids() -> list[str]:
    if not GOLD_ROOT.exists():
        return []
    return [p.parent.name for p in sorted(GOLD_ROOT.glob("task_*/gold.csv"), key=lambda p: natural_task_key(p.parent))]


def evaluate_run(run_dir: Path) -> RunEval:
    run_dir = run_dir.resolve()
    results: list[TaskResult] = []

    for task_id in gold_task_ids():
        info = read_task_info(task_id)
        pred_path = run_dir / task_id / "prediction.csv"
        gold_path = GOLD_ROOT / task_id / "gold.csv"
        trace = read_trace_info(run_dir / task_id / "trace.json")
        gold = read_csv_data(gold_path)

        if not pred_path.exists():
            result = TaskResult(
                task_id=task_id,
                difficulty=info.difficulty,
                question=info.question,
                status="missing_prediction",
                gold_cols=len(gold.cols),
                scores_by_lam={lam: 0.0 for lam in LAMBDAS},
                trace=trace,
            )
            results.append(result)
            continue

        pred = read_csv_data(pred_path)
        status = pred.status
        if pred.status in {"malformed_csv", "unicode_error", "read_error", "empty_file", "header_only", "no_header_suspected"}:
            score_base = score_columns(pred.cols, gold.cols, 0.1)
        else:
            score_base = score_columns(pred.cols, gold.cols, 0.1)

        scores_by_lam = {lam: float(score_columns(pred.cols, gold.cols, lam)["score"]) for lam in LAMBDAS}
        result = TaskResult(
            task_id=task_id,
            difficulty=info.difficulty,
            question=info.question,
            score=float(score_base["score"]),
            scores_by_lam=scores_by_lam,
            matched=int(score_base["matched"]),
            gold_cols=int(score_base["gold_cols"]),
            pred_cols=int(score_base["pred_cols"]),
            extra_cols=int(score_base["extra_cols"]),
            recall=float(score_base["recall"]),
            penalty=float(score_base["penalty"]),
            status=status,
            csv_warnings=pred.warnings,
            possible_percent_or_currency=pred.possible_percent_or_currency or gold.possible_percent_or_currency,
            possible_name_relaxed_match=possible_name_relaxed_match(gold, pred),
            trace=trace,
        )
        results.append(result)

    return RunEval(run_dir=run_dir, task_results=results)


def summarize(run_eval: RunEval) -> dict[str, Any]:
    results = run_eval.task_results
    scores = [r.score for r in results]
    seconds = [r.trace.e2e_elapsed_seconds for r in results if r.trace.e2e_elapsed_seconds is not None]
    by_diff: dict[str, str] = {}
    for diff in DIFFICULTIES:
        vals = [r.score for r in results if r.difficulty == diff]
        by_diff[diff] = fmt_float(sum(vals) / len(vals)) if vals else "NA"

    return {
        "run_id": run_eval.run_id,
        "tasks": len(results),
        "avg_score": sum(scores) / len(scores) if scores else 0.0,
        "avg_score_lam_0.05": avg_lam(results, 0.05),
        "avg_score_lam_0.1": avg_lam(results, 0.1),
        "avg_score_lam_0.2": avg_lam(results, 0.2),
        "prediction_csv_count": sum(1 for r in results if r.status != "missing_prediction"),
        "missing_count": sum(1 for r in results if r.is_missing),
        "malformed_count": sum(1 for r in results if r.status in {"malformed_csv", "unicode_error", "read_error"}),
        "zero_score_count": sum(1 for r in results if r.score <= 1e-12),
        "partial_score_count": sum(1 for r in results if 1e-12 < r.score < 1.0 - 1e-12),
        "perfect_count": sum(1 for r in results if r.score >= 1.0 - 1e-12),
        "by_difficulty": by_diff,
        "runtime": runtime_summary(seconds),
        "max_steps_or_missing_related_count": sum(1 for r in results if r.max_steps_or_missing_related),
        "total_error_actions": sum(r.trace.error_actions for r in results),
    }


def avg_lam(results: list[TaskResult], lam: float) -> float:
    vals = [r.scores_by_lam.get(lam, 0.0) for r in results]
    return sum(vals) / len(vals) if vals else 0.0


def runtime_summary(seconds: list[float]) -> dict[str, float | None]:
    if not seconds:
        return {"total": None, "p50": None, "p90": None, "max": None}
    ordered = sorted(seconds)
    return {
        "total": sum(ordered),
        "p50": percentile(ordered, 50),
        "p90": percentile(ordered, 90),
        "max": max(ordered),
    }


def percentile(ordered: list[float], pct: float) -> float:
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    idx = (len(ordered) - 1) * (pct / 100)
    lower = math.floor(idx)
    upper = math.ceil(idx)
    if lower == upper:
        return ordered[int(idx)]
    return ordered[lower] * (upper - idx) + ordered[upper] * (idx - lower)


def print_summary(run_eval: RunEval) -> None:
    s = summarize(run_eval)
    rt = s["runtime"]
    print("SUMMARY")
    print(f"run_id: {s['run_id']}")
    print(f"tasks: {s['tasks']}")
    print(f"avg_score: {fmt_float(s['avg_score'])}")
    print(
        "avg_score_lam_0.05 / 0.1 / 0.2: "
        f"{fmt_float(s['avg_score_lam_0.05'])} / {fmt_float(s['avg_score_lam_0.1'])} / {fmt_float(s['avg_score_lam_0.2'])}"
    )
    print(f"prediction_csv_count: {s['prediction_csv_count']}")
    print(f"missing_count: {s['missing_count']}")
    print(f"malformed_count: {s['malformed_count']}")
    print(f"zero_score_count: {s['zero_score_count']}")
    print(f"partial_score_count: {s['partial_score_count']}")
    print(f"perfect_count: {s['perfect_count']}")
    print(
        "by difficulty avg: "
        + ", ".join(f"{diff}={s['by_difficulty'].get(diff, 'NA')}" for diff in DIFFICULTIES)
    )
    print(
        "runtime seconds: "
        f"total={fmt_float(rt['total'], 2)} p50={fmt_float(rt['p50'], 2)} "
        f"p90={fmt_float(rt['p90'], 2)} max={fmt_float(rt['max'], 2)}"
    )
    print(f"max_steps_or_missing_related count: {s['max_steps_or_missing_related_count']}")
    print(f"total __error__ actions: {s['total_error_actions']}")


def print_bad_tasks(run_eval: RunEval) -> None:
    bad = [r for r in run_eval.task_results if r.is_missing or r.score < 1.0 - 1e-12]
    bad.sort(key=bad_task_key)

    print()
    print("BAD TASKS")
    if not bad:
        print("none")
        return

    header = (
        "task_id difficulty score matched/gold pred extra recall penalty status "
        "failure_reason seconds errors question_short"
    )
    print(header)
    for r in bad:
        failure = short_text(r.trace.failure_reason or ("trace_missing" if r.trace.trace_missing else ""), 45)
        seconds = fmt_float(r.trace.e2e_elapsed_seconds, 2)
        extras = []
        if r.possible_name_relaxed_match:
            extras.append("name_relaxed?")
        if r.possible_percent_or_currency:
            extras.append("percent/currency?")
        if r.csv_warnings:
            extras.extend(r.csv_warnings)
        status = r.status + (f"({','.join(extras)})" if extras else "")
        print(
            f"{r.task_id} {r.difficulty} {fmt_float(r.score)} "
            f"{r.matched}/{r.gold_cols} {r.pred_cols} {r.extra_cols} "
            f"{fmt_float(r.recall)} {fmt_float(r.penalty)} {status} "
            f"{failure or '-'} {seconds} {r.trace.error_actions} "
            f"{short_text(r.question)}"
        )


def bad_task_key(r: TaskResult) -> tuple[int, float, tuple[int, str]]:
    group = 0 if r.is_missing else 1 if r.score <= 1e-12 else 2
    return (group, r.score, natural_task_key(r.task_id))


def print_compare(current: RunEval, baseline: RunEval) -> None:
    cur = {r.task_id: r for r in current.task_results}
    base = {r.task_id: r for r in baseline.task_results}
    task_ids = sorted(set(cur) | set(base), key=natural_task_key)
    deltas = [(tid, cur[tid].score - base[tid].score) for tid in task_ids if tid in cur and tid in base]
    gains = sorted([x for x in deltas if x[1] > 1e-12], key=lambda x: x[1], reverse=True)[:10]
    losses = sorted([x for x in deltas if x[1] < -1e-12], key=lambda x: x[1])[:10]

    print()
    print("COMPARE")
    print(f"current: {current.run_id} baseline: {baseline.run_id}")
    print(f"avg_delta: {fmt_float(summarize(current)['avg_score'] - summarize(baseline)['avg_score'])}")

    print("biggest gains:")
    print_delta_rows(gains, cur, base)
    print("biggest losses:")
    print_delta_rows(losses, cur, base)

    missing_to_non = [tid for tid in task_ids if base[tid].is_missing and not cur[tid].is_missing]
    non_to_missing = [tid for tid in task_ids if not base[tid].is_missing and cur[tid].is_missing]
    print("missing -> non-missing:", ", ".join(missing_to_non) if missing_to_non else "none")
    print("non-missing -> missing:", ", ".join(non_to_missing) if non_to_missing else "none")

    print("difficulty avg delta:")
    for diff in DIFFICULTIES:
        cur_vals = [r.score for r in current.task_results if r.difficulty == diff]
        base_vals = [r.score for r in baseline.task_results if r.difficulty == diff]
        if cur_vals and base_vals:
            print(f"  {diff}: {fmt_float(sum(cur_vals) / len(cur_vals) - sum(base_vals) / len(base_vals))}")
        else:
            print(f"  {diff}: NA")

    current_issues = issue_set(current)
    baseline_issues = issue_set(baseline)
    new_issues = sorted(current_issues - baseline_issues, key=lambda x: natural_task_key(x.split(":", 1)[0]))
    print("new __error__ / max_steps issues:")
    if not new_issues:
        print("  none")
    else:
        for item in new_issues[:30]:
            print(f"  {item}")


def print_delta_rows(rows: list[tuple[str, float]], cur: dict[str, TaskResult], base: dict[str, TaskResult]) -> None:
    if not rows:
        print("  none")
        return
    for tid, delta in rows:
        r = cur[tid]
        b = base[tid]
        print(
            f"  {tid} {r.difficulty} delta={fmt_float(delta)} "
            f"{fmt_float(b.score)}->{fmt_float(r.score)} "
            f"current_status={r.status} baseline_status={b.status} "
            f"{short_text(r.question, 70)}"
        )


def issue_set(run_eval: RunEval) -> set[str]:
    issues: set[str] = set()
    for r in run_eval.task_results:
        if r.trace.error_actions:
            issues.add(f"{r.task_id}:__error__={r.trace.error_actions}")
        if (r.trace.steps_count or 0) >= MAX_STEPS_THRESHOLD:
            issues.add(f"{r.task_id}:max_steps_or_long_trace={r.trace.steps_count}")
        if r.trace.trace_missing and r.is_missing:
            issues.add(f"{r.task_id}:missing_prediction_and_trace")
    return issues


def recent_runs(n: int) -> list[Path]:
    if not RUNS_ROOT.exists():
        return []
    candidates = [p for p in RUNS_ROOT.iterdir() if p.is_dir() and p.name != "example_run_id"]
    candidates.sort(key=run_recency_key, reverse=True)
    return candidates[:n]


def run_recency_key(path: Path) -> tuple[datetime, float, str]:
    try:
        run_dt = datetime.strptime(path.name, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    except ValueError:
        run_dt = datetime.fromtimestamp(0, tz=timezone.utc)
    return (run_dt, path.stat().st_mtime, path.name)


def print_recent(n: int) -> None:
    runs = [evaluate_run(path) for path in recent_runs(n)]
    print("RECENT RUNS")
    if not runs:
        print("none")
        return

    print("run_id avg_score missing_count perfect_count runtime_total")
    for run in runs:
        s = summarize(run)
        print(
            f"{run.run_id} {fmt_float(s['avg_score'])} {s['missing_count']} "
            f"{s['perfect_count']} {fmt_float(s['runtime']['total'], 2)}"
        )

    print()
    print("UNSTABLE TASKS")
    task_ids = gold_task_ids()
    rows = []
    for tid in task_ids:
        vals = [next(r.score for r in run.task_results if r.task_id == tid) for run in runs]
        mean = sum(vals) / len(vals)
        std = statistics.pstdev(vals) if len(vals) > 1 else 0.0
        min_v = min(vals)
        max_v = max(vals)
        binary_flip = min_v <= 1e-12 and max_v >= 1.0 - 1e-12
        if std >= 0.15 or binary_flip:
            info = read_task_info(tid)
            rows.append((std, max_v - min_v, tid, mean, min_v, max_v, info))

    if not rows:
        print("none")
        return

    rows.sort(key=lambda x: (-x[0], natural_task_key(x[2])))
    print("task_id difficulty mean min max std question_short")
    for std, _span, tid, mean, min_v, max_v, info in rows:
        print(
            f"{tid} {info.difficulty} {fmt_float(mean)} {fmt_float(min_v)} "
            f"{fmt_float(max_v)} {fmt_float(std)} {short_text(info.question)}"
        )


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate and diagnose public demo runs.")
    parser.add_argument("run_dir", nargs="?", help="artifacts/runs/<run_id>")
    parser.add_argument("--compare", help="baseline run directory for per-task comparison")
    parser.add_argument("--recent", type=int, help="summarize the most recent N runs")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])

    if args.recent is not None:
        if args.recent <= 0:
            print("--recent must be positive", file=sys.stderr)
            return 2
        print_recent(args.recent)
        return 0

    if not args.run_dir:
        print("Usage: python scripts/eval_demo_plus.py artifacts/runs/<run_id>", file=sys.stderr)
        return 2

    current = evaluate_run(Path(args.run_dir))
    print_summary(current)
    print_bad_tasks(current)

    if args.compare:
        baseline = evaluate_run(Path(args.compare))
        print_compare(current, baseline)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
