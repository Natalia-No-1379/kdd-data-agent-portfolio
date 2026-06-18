from __future__ import annotations

import copy
import csv
import dataclasses
import json
import multiprocessing
import os
import shutil
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any

from data_agent_baseline.agents.model import OpenAIModelAdapter
from data_agent_baseline.agents.react import ReActAgent, ReActAgentConfig
from data_agent_baseline.agents.selection import (
    Candidate,
    choose_narrow_id_like_column,
    select_candidate,
    selection_payload,
    should_use_semantic_repair,
    summarize_candidate,
    trigger_reasons,
)
from data_agent_baseline.benchmark.schema import PublicTask
from data_agent_baseline.benchmark.dataset import DABenchPublicDataset
from data_agent_baseline.config import AppConfig
from data_agent_baseline.tools.registry import ToolRegistry, create_default_tool_registry


@dataclass(frozen=True, slots=True)
class TaskRunArtifacts:
    task_id: str
    task_output_dir: Path
    prediction_csv_path: Path | None
    trace_path: Path
    succeeded: bool
    failure_reason: str | None
    budget: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "task_id": self.task_id,
            "task_output_dir": str(self.task_output_dir),
            "prediction_csv_path": str(self.prediction_csv_path) if self.prediction_csv_path else None,
            "trace_path": str(self.trace_path),
            "succeeded": self.succeeded,
            "failure_reason": self.failure_reason,
        }
        if self.budget is not None:
            payload.update(self.budget)
        return payload


def create_run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def resolve_run_id(run_id: str | None = None) -> str:
    if run_id is None:
        return create_run_id()

    normalized = run_id.strip()
    if not normalized:
        raise ValueError("run_id must not be empty.")
    if normalized in {".", ".."} or "/" in normalized or "\\" in normalized:
        raise ValueError("run_id must be a single directory name, not a path.")
    return normalized


def create_run_output_dir(output_root: Path, *, run_id: str | None = None) -> tuple[str, Path]:
    effective_run_id = resolve_run_id(run_id)
    run_output_dir = output_root / effective_run_id
    run_output_dir.mkdir(parents=True, exist_ok=False)
    return effective_run_id, run_output_dir


def build_model_adapter(config: AppConfig):
    return OpenAIModelAdapter(
        model=config.agent.model,
        api_base=config.agent.api_base,
        api_key=config.agent.api_key,
        temperature=config.agent.temperature,
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def _write_csv(path: Path, columns: list[str], rows: list[list[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for row in rows:
            writer.writerow(row)


def _failure_run_result_payload(task_id: str, failure_reason: str) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "answer": None,
        "steps": [],
        "failure_reason": failure_reason,
        "succeeded": False,
    }


_MAX_TASK_ATTEMPTS = 2
_DEFAULT_SELECTIVE_CONSISTENCY_EXTRA_ATTEMPTS = 1
_DEFAULT_SELECTIVE_CONSISTENCY_MAX_EXTRA_TASKS = 50
_SEMANTIC_REPAIR_INSTRUCTION = """
[SEMANTIC REPAIR MODE - MANDATORY]
Before answering, you must explicitly compute and compare:
A. target_entity_count: count/list/aggregate the grammatical target entity after applying all target-level and parent/group-level filters.
B. parent_group_child_count: if there is a parent/group entity, count all children/items inside matching parent/group records.
If A and B differ, choose target_entity_count unless the question explicitly asks for all children/items in the matching parent/group.

For count/total/list A with/that have/containing B:
- The grammatical head after count/total/list is A, the target entity.
- Parent/group entities define filters unless the question explicitly says to count the parent/group itself or all children/items in it.
- Do not replace target_entity_count with parent_group_child_count.

For atoms/bonds/molecules:
- If the target entity is atom and an element condition is stated, the element condition filters atoms.
- If a molecule/bond condition is also stated, first filter molecules/bonds, then count only target atoms satisfying the atom-level condition inside that filtered set.
- Also compute the broader all-atoms-in-matching-molecules count only as a diagnostic, not as the final answer, unless explicitly asked.

For votes:
- For "user's votes", "his/her votes", or "votes of user X", prefer votes cast by that user.
- Use votes received on that user's posts only when the question says votes on/received by/upvotes of the user's posts.

In your Python diagnostic output, print target_entity_count and parent_group_child_count when applicable. The final answer should use target_entity_count when the target entity and parent/group count differ.
""".strip()
_TRANSIENT_FAILURE_MARKERS = (
    "timeout",
    "timed out",
    "rate limit",
    "connection error",
    "model request failed",
)
_ANSWER_ACTIONS = {"answer", "answer_csv"}
DATA_AGENT_BOARD_MODE = "DATA_AGENT_BOARD_MODE"
DATA_AGENT_A_TOTAL_BUDGET_SECONDS = "DATA_AGENT_A_TOTAL_BUDGET_SECONDS"
DATA_AGENT_A_MIN_REMAINING_SECONDS = "DATA_AGENT_A_MIN_REMAINING_SECONDS"
DATA_AGENT_A_TASK_SOFT_TIMEOUT_SECONDS = "DATA_AGENT_A_TASK_SOFT_TIMEOUT_SECONDS"
DATA_AGENT_A_CANDIDATE_SOFT_TIMEOUT_SECONDS = "DATA_AGENT_A_CANDIDATE_SOFT_TIMEOUT_SECONDS"
DATA_AGENT_A_REPAIR_SOFT_TIMEOUT_SECONDS = "DATA_AGENT_A_REPAIR_SOFT_TIMEOUT_SECONDS"
DATA_AGENT_B_TOTAL_BUDGET_SECONDS = "DATA_AGENT_B_TOTAL_BUDGET_SECONDS"
DATA_AGENT_B_MIN_REMAINING_SECONDS = "DATA_AGENT_B_MIN_REMAINING_SECONDS"
DATA_AGENT_B_TASK_SOFT_TIMEOUT_SECONDS = "DATA_AGENT_B_TASK_SOFT_TIMEOUT_SECONDS"
DATA_AGENT_B_CANDIDATE_SOFT_TIMEOUT_SECONDS = "DATA_AGENT_B_CANDIDATE_SOFT_TIMEOUT_SECONDS"
DATA_AGENT_B_REPAIR_SOFT_TIMEOUT_SECONDS = "DATA_AGENT_B_REPAIR_SOFT_TIMEOUT_SECONDS"
DATA_AGENT_ENFORCE_SOFT_TIMEOUT_IN_RUN_TASK = "DATA_AGENT_ENFORCE_SOFT_TIMEOUT_IN_RUN_TASK"


@dataclass(frozen=True, slots=True)
class _BoardBudgetConfig:
    requested_board_mode: str
    board_mode: str
    task_count: int | None
    total_budget_seconds: int | None
    min_remaining_seconds: int | None
    task_soft_timeout_seconds: int | None
    candidate_soft_timeout_seconds: int | None
    repair_soft_timeout_seconds: int | None
    soft_timeouts_enforced: bool
    single_task_debug: bool


class _RuntimeBudget:
    def __init__(self, config: _BoardBudgetConfig) -> None:
        self.config = config
        self.started_at = perf_counter()

    def elapsed_seconds(self) -> float:
        return perf_counter() - self.started_at

    def global_remaining_seconds(self) -> float | None:
        if not self.config.soft_timeouts_enforced or self.config.total_budget_seconds is None:
            return None
        return max(0.0, float(self.config.total_budget_seconds) - self.elapsed_seconds())


@dataclass(slots=True)
class _TaskBudgetState:
    runtime_budget: _RuntimeBudget
    started_at: float
    global_remaining_seconds_before_task: float | None
    task_budget_seconds: float | None
    candidate_timeout_seconds: float | None = None
    repair_timeout_seconds: float | None = None
    skipped_extra_attempt_reason: str | None = None


class _SelectiveConsistencyLimiter:
    def __init__(self, max_extra_tasks: int | None) -> None:
        self.max_extra_tasks = max_extra_tasks
        self._used_extra_tasks = 0
        self._lock = Lock()

    def reserve(self) -> bool:
        if self.max_extra_tasks is None:
            return True
        with self._lock:
            if self._used_extra_tasks >= self.max_extra_tasks:
                return False
            self._used_extra_tasks += 1
            return True


def _env_flag(name: str, *, default: bool) -> bool:
    raw_value = os.environ.get(name)
    if raw_value is None:
        return default
    return raw_value.strip().lower() not in {"0", "false", "no", "off"}


def _env_int(name: str, *, default: int, minimum: int = 0) -> int:
    raw_value = os.environ.get(name)
    if raw_value is None or not raw_value.strip():
        return default
    try:
        return max(minimum, int(raw_value))
    except ValueError:
        return default


def _env_optional_int(name: str, *, minimum: int = 0) -> int | None:
    raw_value = os.environ.get(name)
    if raw_value is None or not raw_value.strip():
        return None
    try:
        return max(minimum, int(raw_value))
    except ValueError:
        return None


def _env_board_mode() -> str:
    raw_value = os.environ.get(DATA_AGENT_BOARD_MODE, "a")
    normalized = raw_value.strip().lower()
    return normalized if normalized in {"auto", "a", "b"} else "a"


def _board_budget_defaults(board_mode: str) -> dict[str, int]:
    if board_mode == "b":
        return {
            "total_budget_seconds": _env_int(DATA_AGENT_B_TOTAL_BUDGET_SECONDS, default=41400, minimum=1),
            "min_remaining_seconds": _env_int(DATA_AGENT_B_MIN_REMAINING_SECONDS, default=600, minimum=0),
            "task_soft_timeout_seconds": _env_int(DATA_AGENT_B_TASK_SOFT_TIMEOUT_SECONDS, default=240, minimum=1),
            "candidate_soft_timeout_seconds": _env_int(
                DATA_AGENT_B_CANDIDATE_SOFT_TIMEOUT_SECONDS,
                default=150,
                minimum=1,
            ),
            "repair_soft_timeout_seconds": _env_int(DATA_AGENT_B_REPAIR_SOFT_TIMEOUT_SECONDS, default=120, minimum=1),
        }
    return {
        "total_budget_seconds": _env_int(DATA_AGENT_A_TOTAL_BUDGET_SECONDS, default=6900, minimum=1),
        "min_remaining_seconds": _env_int(DATA_AGENT_A_MIN_REMAINING_SECONDS, default=300, minimum=0),
        "task_soft_timeout_seconds": _env_int(DATA_AGENT_A_TASK_SOFT_TIMEOUT_SECONDS, default=360, minimum=1),
        "candidate_soft_timeout_seconds": _env_int(DATA_AGENT_A_CANDIDATE_SOFT_TIMEOUT_SECONDS, default=210, minimum=1),
        "repair_soft_timeout_seconds": _env_int(DATA_AGENT_A_REPAIR_SOFT_TIMEOUT_SECONDS, default=150, minimum=1),
    }


def _resolve_board_budget_config(*, task_count: int | None, single_task: bool) -> _BoardBudgetConfig:
    requested_board_mode = _env_board_mode()
    enforce_single_task = _env_flag(DATA_AGENT_ENFORCE_SOFT_TIMEOUT_IN_RUN_TASK, default=False)

    if single_task and not enforce_single_task:
        board_mode = requested_board_mode if requested_board_mode in {"a", "b"} else "single_task_debug"
        return _BoardBudgetConfig(
            requested_board_mode=requested_board_mode,
            board_mode=board_mode,
            task_count=task_count,
            total_budget_seconds=None,
            min_remaining_seconds=None,
            task_soft_timeout_seconds=None,
            candidate_soft_timeout_seconds=None,
            repair_soft_timeout_seconds=None,
            soft_timeouts_enforced=False,
            single_task_debug=True,
        )

    if requested_board_mode == "auto":
        board_mode = "a" if task_count is None or task_count <= 100 else "b"
    else:
        board_mode = requested_board_mode
    defaults = _board_budget_defaults(board_mode)
    return _BoardBudgetConfig(
        requested_board_mode=requested_board_mode,
        board_mode=board_mode,
        task_count=task_count,
        total_budget_seconds=defaults["total_budget_seconds"],
        min_remaining_seconds=defaults["min_remaining_seconds"],
        task_soft_timeout_seconds=defaults["task_soft_timeout_seconds"],
        candidate_soft_timeout_seconds=defaults["candidate_soft_timeout_seconds"],
        repair_soft_timeout_seconds=defaults["repair_soft_timeout_seconds"],
        soft_timeouts_enforced=True,
        single_task_debug=single_task,
    )


def _create_runtime_budget(*, task_count: int | None, single_task: bool) -> _RuntimeBudget:
    return _RuntimeBudget(_resolve_board_budget_config(task_count=task_count, single_task=single_task))


def _round_seconds(value: float | int | None) -> float | None:
    if value is None:
        return None
    return round(float(value), 3)


def _base_budget_metadata(runtime_budget: _RuntimeBudget) -> dict[str, Any]:
    config = runtime_budget.config
    return {
        "board_mode": config.board_mode,
        "requested_board_mode": config.requested_board_mode,
        "board_task_count": config.task_count,
        "soft_timeouts_enforced": config.soft_timeouts_enforced,
        "single_task_debug": config.single_task_debug,
        "total_budget_seconds": config.total_budget_seconds,
        "min_remaining_seconds": config.min_remaining_seconds,
        "task_soft_timeout_seconds": config.task_soft_timeout_seconds,
        "candidate_soft_timeout_seconds": config.candidate_soft_timeout_seconds,
        "repair_soft_timeout_seconds": config.repair_soft_timeout_seconds,
    }


def _runtime_budget_summary(runtime_budget: _RuntimeBudget) -> dict[str, Any]:
    payload = _base_budget_metadata(runtime_budget)
    payload.update(
        {
            "global_elapsed_seconds": _round_seconds(runtime_budget.elapsed_seconds()),
            "global_remaining_seconds": _round_seconds(runtime_budget.global_remaining_seconds()),
        }
    )
    return payload


def _start_task_budget(runtime_budget: _RuntimeBudget) -> _TaskBudgetState:
    global_remaining_seconds_before_task = runtime_budget.global_remaining_seconds()
    task_budget_seconds: float | None = None
    task_soft_timeout = runtime_budget.config.task_soft_timeout_seconds
    if runtime_budget.config.soft_timeouts_enforced and task_soft_timeout is not None:
        task_budget_seconds = float(task_soft_timeout)
        if global_remaining_seconds_before_task is not None:
            task_budget_seconds = min(task_budget_seconds, global_remaining_seconds_before_task)
    return _TaskBudgetState(
        runtime_budget=runtime_budget,
        started_at=perf_counter(),
        global_remaining_seconds_before_task=global_remaining_seconds_before_task,
        task_budget_seconds=task_budget_seconds,
    )


def _remaining_task_budget_seconds(task_budget: _TaskBudgetState) -> float | None:
    if task_budget.task_budget_seconds is None:
        return None
    return max(0.0, task_budget.task_budget_seconds - (perf_counter() - task_budget.started_at))


def _attempt_timeout_seconds(
    *,
    config: AppConfig,
    task_budget: _TaskBudgetState,
    attempt_mode: str,
) -> float | None:
    budget_config = task_budget.runtime_budget.config
    if not budget_config.soft_timeouts_enforced:
        return None

    mode_soft_timeout = (
        budget_config.repair_soft_timeout_seconds
        if attempt_mode == "semantic_repair"
        else budget_config.candidate_soft_timeout_seconds
    )
    limits = [float(mode_soft_timeout)] if mode_soft_timeout is not None else []

    if config.run.task_timeout_seconds > 0:
        limits.append(float(config.run.task_timeout_seconds))

    remaining_task_budget = _remaining_task_budget_seconds(task_budget)
    if remaining_task_budget is not None:
        limits.append(remaining_task_budget)

    global_remaining = task_budget.runtime_budget.global_remaining_seconds()
    if global_remaining is not None:
        limits.append(global_remaining)

    return max(0.0, min(limits)) if limits else None


def _task_budget_metadata(task_budget: _TaskBudgetState) -> dict[str, Any]:
    payload = _base_budget_metadata(task_budget.runtime_budget)
    payload.update(
        {
            "task_budget_seconds": _round_seconds(task_budget.task_budget_seconds),
            "candidate_timeout_seconds": _round_seconds(task_budget.candidate_timeout_seconds),
            "repair_timeout_seconds": _round_seconds(task_budget.repair_timeout_seconds),
            "global_remaining_seconds_before_task": _round_seconds(
                task_budget.global_remaining_seconds_before_task
            ),
            "global_remaining_seconds": _round_seconds(task_budget.runtime_budget.global_remaining_seconds()),
            "skipped_extra_attempt_reason": task_budget.skipped_extra_attempt_reason,
        }
    )
    return payload


def _attempt_budget_metadata(
    *,
    task_budget: _TaskBudgetState,
    attempt_mode: str,
    timeout_seconds: float | None,
) -> dict[str, Any]:
    payload = _task_budget_metadata(task_budget)
    if attempt_mode == "semantic_repair":
        payload["repair_timeout_seconds"] = _round_seconds(timeout_seconds)
    else:
        payload["candidate_timeout_seconds"] = _round_seconds(timeout_seconds)
    payload["remaining_task_budget_seconds_before_attempt"] = _round_seconds(
        _remaining_task_budget_seconds(task_budget)
    )
    return payload


def _annotate_run_result_budget(run_result: dict[str, Any], budget_metadata: dict[str, Any]) -> dict[str, Any]:
    run_result.update(budget_metadata)
    return run_result


def _budget_exhausted_result(task_id: str, reason: str) -> dict[str, Any]:
    run_result = _failure_run_result_payload(task_id, reason)
    run_result["e2e_elapsed_seconds"] = 0.0
    return run_result


def _semantic_repair_budget_skip_reason(task_budget: _TaskBudgetState) -> str | None:
    budget_config = task_budget.runtime_budget.config
    if not budget_config.soft_timeouts_enforced:
        return None

    remaining_task_budget = _remaining_task_budget_seconds(task_budget)
    if remaining_task_budget is not None and remaining_task_budget <= 0:
        return "task budget exhausted after normal attempt"

    global_remaining = task_budget.runtime_budget.global_remaining_seconds()
    min_remaining = budget_config.min_remaining_seconds
    if global_remaining is not None and min_remaining is not None and global_remaining <= min_remaining:
        return "global remaining <= min_remaining"

    return None


def _selective_consistency_enabled() -> bool:
    return _env_flag("DATA_AGENT_SELECTIVE_CONSISTENCY", default=True)


def _selective_consistency_extra_attempts() -> int:
    return _env_int(
        "DATA_AGENT_SELECTIVE_CONSISTENCY_EXTRA_ATTEMPTS",
        default=_DEFAULT_SELECTIVE_CONSISTENCY_EXTRA_ATTEMPTS,
        minimum=0,
    )


def _dataclass_field_names(value: Any) -> set[str]:
    if not dataclasses.is_dataclass(value):
        return set()
    return {field.name for field in dataclasses.fields(value)}


def _task_with_question(task: PublicTask, question: str) -> PublicTask:
    if dataclasses.is_dataclass(task):
        task_fields = _dataclass_field_names(task)
        record = getattr(task, "record", None)
        if "record" in task_fields and dataclasses.is_dataclass(record):
            record_fields = _dataclass_field_names(record)
            if "question" in record_fields:
                return dataclasses.replace(
                    task,
                    record=dataclasses.replace(record, question=question),
                )
        if "question" in task_fields:
            return dataclasses.replace(task, question=question)

    task_copy = copy.copy(task)
    try:
        setattr(task_copy, "question", question)
        return task_copy
    except (AttributeError, TypeError):
        record = getattr(task_copy, "record", None)
        if record is None:
            raise
        record_copy = copy.copy(record)
        setattr(record_copy, "question", question)
        setattr(task_copy, "record", record_copy)
        return task_copy


def _task_with_semantic_repair_prompt(task: PublicTask) -> PublicTask:
    question = task.question
    if "[SEMANTIC REPAIR MODE" in question:
        return task
    return _task_with_question(task, f"{question}\n\n{_SEMANTIC_REPAIR_INSTRUCTION}")


def _step_called_answer(step: Any) -> bool:
    if not isinstance(step, dict):
        return False
    if step.get("action") in _ANSWER_ACTIONS:
        return True
    observation = step.get("observation")
    return isinstance(observation, dict) and observation.get("tool") in _ANSWER_ACTIONS


def _has_transient_failure(run_result: dict[str, Any]) -> bool:
    text_parts = [str(run_result.get("failure_reason") or "")]
    for step in run_result.get("steps", []):
        if isinstance(step, dict):
            observation = step.get("observation")
            if isinstance(observation, dict):
                text_parts.extend(str(value) for value in observation.values())

    combined = " ".join(text_parts).lower()
    return any(marker in combined for marker in _TRANSIENT_FAILURE_MARKERS)


def _retry_reason(run_result: dict[str, Any]) -> str | None:
    answer = run_result.get("answer")
    if not isinstance(answer, dict):
        return "missing answer"
    if "columns" not in answer or "rows" not in answer:
        return "answer missing columns or rows"
    if not answer.get("columns"):
        return "answer has empty columns"
    if not any(_step_called_answer(step) for step in run_result.get("steps", [])):
        return "agent did not call answer"
    if _has_transient_failure(run_result):
        return "transient failure"
    return None


def _run_single_task_core(
    *,
    task_id: str,
    config: AppConfig,
    model=None,
    tools: ToolRegistry | None = None,
    task: PublicTask | None = None,
) -> dict[str, Any]:
    if task is None:
        public_dataset = DABenchPublicDataset(config.dataset.root_path)
        task = public_dataset.get_task(task_id)

    agent = ReActAgent(
        model=model or build_model_adapter(config),
        tools=tools or create_default_tool_registry(),
        config=ReActAgentConfig(max_steps=config.agent.max_steps),
    )
    run_result = agent.run(task)
    return run_result.to_dict()


def _run_single_task_in_subprocess(
    task_id: str,
    config: AppConfig,
    queue: multiprocessing.Queue[Any],
    task: PublicTask | None = None,
) -> None:
    try:
        queue.put(
            {
                "ok": True,
                "run_result": _run_single_task_core(task_id=task_id, config=config, task=task),
            }
        )
    except BaseException as exc:  # noqa: BLE001
        queue.put(
            {
                "ok": False,
                "error": str(exc),
            }
        )


def _run_single_task_with_timeout(
    *,
    task_id: str,
    config: AppConfig,
    task: PublicTask | None = None,
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
    effective_timeout_seconds = (
        float(config.run.task_timeout_seconds) if timeout_seconds is None else float(timeout_seconds)
    )
    if effective_timeout_seconds <= 0:
        if timeout_seconds is not None:
            return _failure_run_result_payload(task_id, "Task timed out before it could start.")
        return _run_single_task_core(task_id=task_id, config=config, task=task)

    queue: multiprocessing.Queue[Any] = multiprocessing.Queue()
    process = multiprocessing.Process(
        target=_run_single_task_in_subprocess,
        args=(task_id, config, queue, task),
    )
    process.start()
    process.join(effective_timeout_seconds)

    if process.is_alive():
        process.terminate()
        process.join(timeout=1.0)
        if process.is_alive():
            process.kill()
            process.join()
        timeout_display = _round_seconds(effective_timeout_seconds)
        return _failure_run_result_payload(task_id, f"Task timed out after {timeout_display} seconds.")

    if queue.empty():
        exit_code = process.exitcode
        if exit_code not in (None, 0):
            return _failure_run_result_payload(
                task_id,
                f"Task exited unexpectedly with exit code {exit_code}.",
            )
        return _failure_run_result_payload(task_id, "Task exited without returning a result.")

    result = queue.get()
    if result.get("ok"):
        return dict(result["run_result"])
    return _failure_run_result_payload(task_id, f"Task failed with uncaught error: {result['error']}")


def _run_task_with_retries(
    *,
    task_id: str,
    config: AppConfig,
    model=None,
    tools: ToolRegistry | None = None,
    task: PublicTask | None = None,
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
    started_at = perf_counter()
    run_result: dict[str, Any] | None = None
    deadline = started_at + timeout_seconds if timeout_seconds is not None else None

    if timeout_seconds is not None and timeout_seconds <= 0:
        run_result = _failure_run_result_payload(task_id, "Candidate budget exhausted before attempt.")
        run_result["e2e_elapsed_seconds"] = round(perf_counter() - started_at, 3)
        return run_result

    for attempt in range(_MAX_TASK_ATTEMPTS):
        retry_timeout_seconds: float | None = None
        if deadline is not None:
            retry_timeout_seconds = max(0.0, deadline - perf_counter())
            if retry_timeout_seconds <= 0:
                if run_result is None:
                    run_result = _failure_run_result_payload(
                        task_id,
                        "Candidate budget exhausted before retry.",
                    )
                break
        try:
            if model is None and tools is None:
                run_result = _run_single_task_with_timeout(
                    task_id=task_id,
                    config=config,
                    task=task,
                    timeout_seconds=retry_timeout_seconds,
                )
            else:
                run_result = _run_single_task_core(
                    task_id=task_id,
                    config=config,
                    model=model,
                    tools=tools,
                    task=task,
                )
        except Exception as exc:
            run_result = _failure_run_result_payload(task_id, f"Attempt {attempt + 1} failed: {exc}")
        if attempt == _MAX_TASK_ATTEMPTS - 1 or _retry_reason(run_result) is None:
            break
        if deadline is not None and deadline - perf_counter() <= 0:
            break

    if run_result is None:
        run_result = _failure_run_result_payload(task_id, "Task did not return a result.")
    run_result["e2e_elapsed_seconds"] = round(perf_counter() - started_at, 3)
    return run_result


def _write_run_result_outputs(output_dir: Path, run_result: dict[str, Any]) -> tuple[Path, Path | None]:
    output_dir.mkdir(parents=True, exist_ok=True)
    trace_path = output_dir / "trace.json"
    _write_json(trace_path, run_result)

    prediction_csv_path: Path | None = None
    answer = run_result.get("answer")
    if isinstance(answer, dict):
        prediction_csv_path = output_dir / "prediction.csv"
        _write_csv(
            prediction_csv_path,
            list(answer.get("columns", [])),
            [list(row) for row in answer.get("rows", [])],
        )
    return trace_path, prediction_csv_path


def _write_task_outputs(
    task_id: str,
    run_output_dir: Path,
    run_result: dict[str, Any],
    *,
    budget: dict[str, Any] | None = None,
) -> TaskRunArtifacts:
    task_output_dir = run_output_dir / task_id
    trace_path, prediction_csv_path = _write_run_result_outputs(task_output_dir, run_result)

    return TaskRunArtifacts(
        task_id=task_id,
        task_output_dir=task_output_dir,
        prediction_csv_path=prediction_csv_path,
        trace_path=trace_path,
        succeeded=bool(run_result.get("succeeded")),
        failure_reason=run_result.get("failure_reason"),
        budget=budget,
    )


def _write_candidate_outputs(
    *,
    task_output_dir: Path,
    attempt: int,
    attempt_mode: str = "normal",
    run_result: dict[str, Any],
    max_steps: int,
) -> Candidate:
    attempt_dir = task_output_dir / f"attempt_{attempt}"
    _, prediction_csv_path = _write_run_result_outputs(attempt_dir, run_result)
    return summarize_candidate(
        attempt=attempt,
        attempt_mode=attempt_mode,
        run_result=run_result,
        prediction_csv_path=prediction_csv_path,
        max_steps=max_steps,
    )


def _publish_selected_candidate(task_output_dir: Path, selected: Candidate) -> tuple[Path, Path | None]:
    attempt_dir = task_output_dir / f"attempt_{selected.attempt}"
    trace_path = task_output_dir / "trace.json"
    shutil.copyfile(attempt_dir / "trace.json", trace_path)

    prediction_csv_path = task_output_dir / "prediction.csv"
    if selected.prediction_csv_path is not None and selected.prediction_csv_path.exists():
        shutil.copyfile(selected.prediction_csv_path, prediction_csv_path)
        return trace_path, prediction_csv_path
    if prediction_csv_path.exists():
        prediction_csv_path.unlink()
    return trace_path, None


def _narrow_prediction_to_id_like_column(question: str, prediction_csv_path: Path | None) -> dict[str, Any] | None:
    if prediction_csv_path is None or not prediction_csv_path.exists():
        return None

    with prediction_csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration:
            return None
        rows = [row for row in reader]

    narrowed_column = choose_narrow_id_like_column(question, header)
    if narrowed_column is None:
        return None

    column_index = header.index(narrowed_column)
    narrowed_rows = [[row[column_index] if column_index < len(row) else ""] for row in rows]
    _write_csv(prediction_csv_path, [narrowed_column], narrowed_rows)
    return {
        "postprocess": "narrowed_to_id_like_column",
        "narrowed_column": narrowed_column,
        "original_cols": header,
    }


def run_single_task(
    *,
    task_id: str,
    config: AppConfig,
    run_output_dir: Path,
    model=None,
    tools: ToolRegistry | None = None,
    consistency_limiter: _SelectiveConsistencyLimiter | None = None,
    runtime_budget: _RuntimeBudget | None = None,
) -> TaskRunArtifacts:
    runtime_budget = runtime_budget or _create_runtime_budget(task_count=None, single_task=True)
    task_budget = _start_task_budget(runtime_budget)

    def run_budgeted_attempt(
        *,
        attempt_mode: str,
        task_override: PublicTask | None = None,
    ) -> dict[str, Any]:
        timeout_seconds = _attempt_timeout_seconds(
            config=config,
            task_budget=task_budget,
            attempt_mode=attempt_mode,
        )
        if attempt_mode == "semantic_repair":
            task_budget.repair_timeout_seconds = timeout_seconds
        elif task_budget.candidate_timeout_seconds is None:
            task_budget.candidate_timeout_seconds = timeout_seconds

        budget_metadata = _attempt_budget_metadata(
            task_budget=task_budget,
            attempt_mode=attempt_mode,
            timeout_seconds=timeout_seconds,
        )
        if timeout_seconds is not None and timeout_seconds <= 0:
            run_result = _budget_exhausted_result(task_id, f"{attempt_mode} budget exhausted before attempt.")
        else:
            run_result = _run_task_with_retries(
                task_id=task_id,
                config=config,
                model=model,
                tools=tools,
                task=task_override,
                timeout_seconds=timeout_seconds,
            )
        return _annotate_run_result_budget(run_result, budget_metadata)

    if not _selective_consistency_enabled():
        run_result = run_budgeted_attempt(attempt_mode="normal")
        return _write_task_outputs(
            task_id,
            run_output_dir,
            run_result,
            budget=_task_budget_metadata(task_budget),
        )

    task_output_dir = run_output_dir / task_id
    task_output_dir.mkdir(parents=True, exist_ok=True)
    public_dataset = DABenchPublicDataset(config.dataset.root_path)
    task = public_dataset.get_task(task_id)

    candidates: list[Candidate] = []
    first_result = run_budgeted_attempt(attempt_mode="normal", task_override=task)
    first_candidate = _write_candidate_outputs(
        task_output_dir=task_output_dir,
        attempt=1,
        run_result=first_result,
        max_steps=config.agent.max_steps,
    )
    candidates.append(first_candidate)

    consistency_reasons = trigger_reasons(
        task.question,
        first_candidate,
        max_steps=config.agent.max_steps,
    )
    extra_attempts = _selective_consistency_extra_attempts()
    should_run_extra = False
    skipped_extra_attempt_reason: str | None = None
    extra_attempt_mode = "normal"
    if consistency_reasons:
        if extra_attempts <= 0:
            skipped_extra_attempt_reason = "extra attempts configured as 0"
        else:
            extra_attempt_mode = (
                "semantic_repair"
                if should_use_semantic_repair(task.question, consistency_reasons)
                else "normal"
            )
            budget_skip_reason: str | None = None
            if extra_attempt_mode == "semantic_repair":
                budget_skip_reason = _semantic_repair_budget_skip_reason(task_budget)
            elif task_budget.runtime_budget.config.soft_timeouts_enforced:
                remaining_task_budget = _remaining_task_budget_seconds(task_budget)
                if remaining_task_budget is not None and remaining_task_budget <= 0:
                    budget_skip_reason = "task budget exhausted after normal attempt"

            if budget_skip_reason is not None:
                skipped_extra_attempt_reason = budget_skip_reason
            elif consistency_limiter is not None and not consistency_limiter.reserve():
                skipped_extra_attempt_reason = "extra attempt limit reached"
            else:
                should_run_extra = True

    if should_run_extra:
        extra_task = _task_with_semantic_repair_prompt(task) if extra_attempt_mode == "semantic_repair" else None
        print(
            f"selective consistency triggered for {task_id}: "
            f"{'; '.join(consistency_reasons)}; attempt_mode={extra_attempt_mode}"
        )
        for extra_index in range(extra_attempts):
            attempt = extra_index + 2
            if extra_attempt_mode == "semantic_repair":
                skipped_extra_attempt_reason = _semantic_repair_budget_skip_reason(task_budget)
            elif task_budget.runtime_budget.config.soft_timeouts_enforced:
                remaining_task_budget = _remaining_task_budget_seconds(task_budget)
                if remaining_task_budget is not None and remaining_task_budget <= 0:
                    skipped_extra_attempt_reason = "task budget exhausted before extra attempt"
            if skipped_extra_attempt_reason is not None:
                break

            timeout_seconds = _attempt_timeout_seconds(
                config=config,
                task_budget=task_budget,
                attempt_mode=extra_attempt_mode,
            )
            if timeout_seconds is not None and timeout_seconds <= 0:
                skipped_extra_attempt_reason = f"{extra_attempt_mode} timeout budget exhausted"
                break

            run_result = run_budgeted_attempt(attempt_mode=extra_attempt_mode, task_override=extra_task)
            candidates.append(
                _write_candidate_outputs(
                    task_output_dir=task_output_dir,
                    attempt=attempt,
                    attempt_mode=extra_attempt_mode,
                    run_result=run_result,
                    max_steps=config.agent.max_steps,
                )
            )
    if skipped_extra_attempt_reason is not None:
        task_budget.skipped_extra_attempt_reason = skipped_extra_attempt_reason

    if not should_run_extra and consistency_reasons:
        print(
            f"selective consistency skipped for {task_id}: "
            f"{skipped_extra_attempt_reason}; {'; '.join(consistency_reasons)}"
        )

    selected, selection_reason = select_candidate(task.question, candidates)
    trace_path, prediction_csv_path = _publish_selected_candidate(task_output_dir, selected)
    postprocess = _narrow_prediction_to_id_like_column(task.question, prediction_csv_path)
    task_budget_payload = _task_budget_metadata(task_budget)
    if consistency_reasons or postprocess is not None:
        _write_json(
            task_output_dir / "selection.json",
            selection_payload(
                selected=selected,
                reason=selection_reason,
                trigger_reasons=consistency_reasons,
                candidates=candidates,
                postprocess=postprocess,
                budget=task_budget_payload,
            ),
        )
        print(f"selected attempt {selected.attempt} for {task_id}: {selection_reason}")

    return TaskRunArtifacts(
        task_id=task_id,
        task_output_dir=task_output_dir,
        prediction_csv_path=prediction_csv_path,
        trace_path=trace_path,
        succeeded=bool(selected.run_result.get("succeeded")),
        failure_reason=selected.run_result.get("failure_reason"),
        budget=task_budget_payload,
    )


def _create_selective_consistency_limiter() -> _SelectiveConsistencyLimiter:
    max_extra_tasks = _env_optional_int("DATA_AGENT_SELECTIVE_CONSISTENCY_MAX_EXTRA_TASKS", minimum=0)
    if max_extra_tasks is None:
        max_extra_tasks = _DEFAULT_SELECTIVE_CONSISTENCY_MAX_EXTRA_TASKS
    return _SelectiveConsistencyLimiter(max_extra_tasks)


def run_benchmark(
    *,
    config: AppConfig,
    model=None,
    tools: ToolRegistry | None = None,
    limit: int | None = None,
    progress_callback: Callable[[TaskRunArtifacts], None] | None = None,
) -> tuple[Path, list[TaskRunArtifacts]]:
    effective_run_id, run_output_dir = create_run_output_dir(config.run.output_dir, run_id=config.run.run_id)

    dataset = DABenchPublicDataset(config.dataset.root_path)
    tasks = dataset.iter_tasks()
    if limit is not None:
        tasks = tasks[:limit]

    effective_workers = config.run.max_workers
    if effective_workers < 1:
        raise ValueError("max_workers must be at least 1.")
    if model is not None or tools is not None:
        effective_workers = 1

    task_ids = [task.task_id for task in tasks]
    runtime_budget = _create_runtime_budget(task_count=len(task_ids), single_task=False)
    consistency_limiter = _create_selective_consistency_limiter()

    task_artifacts: list[TaskRunArtifacts]
    if effective_workers == 1:
        shared_model = model
        shared_tools = tools
        task_artifacts = []
        for task_id in task_ids:
            artifact = run_single_task(
                task_id=task_id,
                config=config,
                run_output_dir=run_output_dir,
                model=shared_model,
                tools=shared_tools,
                consistency_limiter=consistency_limiter,
                runtime_budget=runtime_budget,
            )
            task_artifacts.append(artifact)
            if progress_callback is not None:
                progress_callback(artifact)
    else:
        with ThreadPoolExecutor(max_workers=effective_workers) as executor:
            future_to_index = {
                executor.submit(
                    run_single_task,
                    task_id=task_id,
                    config=config,
                    run_output_dir=run_output_dir,
                    consistency_limiter=consistency_limiter,
                    runtime_budget=runtime_budget,
                ): index
                for index, task_id in enumerate(task_ids)
            }
            indexed_artifacts: list[TaskRunArtifacts | None] = [None] * len(task_ids)
            for future in as_completed(future_to_index):
                artifact = future.result()
                indexed_artifacts[future_to_index[future]] = artifact
                if progress_callback is not None:
                    progress_callback(artifact)
            task_artifacts = [artifact for artifact in indexed_artifacts if artifact is not None]

    summary_path = run_output_dir / "summary.json"
    _write_json(
        summary_path,
        {
            "run_id": effective_run_id,
            "task_count": len(task_artifacts),
            "succeeded_task_count": sum(1 for artifact in task_artifacts if artifact.succeeded),
            "max_workers": effective_workers,
            "runtime_budget": _runtime_budget_summary(runtime_budget),
            "tasks": [artifact.to_dict() for artifact in task_artifacts],
        },
    )
    return run_output_dir, task_artifacts
