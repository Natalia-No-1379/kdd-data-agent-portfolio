from __future__ import annotations

import json
import re
from dataclasses import dataclass

from data_agent_baseline.agents.model import ModelAdapter, ModelMessage, ModelStep
from data_agent_baseline.agents.prompt import (
    REACT_SYSTEM_PROMPT,
    build_observation_prompt,
    build_system_prompt,
    build_task_prompt,
)
from data_agent_baseline.agents.runtime import AgentRunResult, AgentRuntimeState, StepRecord
from data_agent_baseline.benchmark.schema import PublicTask
from data_agent_baseline.tools.registry import ToolRegistry


@dataclass(frozen=True, slots=True)
class ReActAgentConfig:
    max_steps: int = 16


def _strip_json_fence(raw_response: str) -> str:
    text = raw_response.strip()
    fence_match = re.search(r"```json\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if fence_match is not None:
        return fence_match.group(1).strip()
    generic_fence_match = re.search(r"```\s*(.*?)\s*```", text, flags=re.DOTALL)
    if generic_fence_match is not None:
        return generic_fence_match.group(1).strip()
    return text


def _iter_fenced_blocks(raw_response: str) -> list[tuple[str, str]]:
    fenced = []
    pattern = re.compile(r"```(?P<info>[^\n`]*)\n?(?P<body>.*?)```", flags=re.DOTALL)
    for match in pattern.finditer(raw_response):
        info = match.group("info").strip().lower()
        language = info.split()[0] if info else ""
        fenced.append((language, match.group("body").strip()))
    return fenced


def _load_single_json_object(text: str) -> dict[str, object]:
    payload, end = json.JSONDecoder().raw_decode(text)
    remainder = text[end:].strip()
    if remainder:
        cleaned_remainder = re.sub(r"(?:\\[nrt])+", "", remainder).strip()
        if cleaned_remainder:
            raise ValueError("Model response must contain only one JSON object.")
    if not isinstance(payload, dict):
        raise ValueError("Model response must be a JSON object.")
    return payload


def _is_valid_action_payload(
    payload: object,
    valid_actions: set[str] | None = None,
) -> bool:
    if not isinstance(payload, dict):
        return False

    action = payload.get("action")
    if not isinstance(action, str) or not action:
        return False
    if valid_actions is not None and action not in valid_actions:
        return False

    thought = payload.get("thought", "")
    if not isinstance(thought, str):
        return False

    action_input = payload.get("action_input")
    if isinstance(action_input, dict):
        return True
    return action in {"execute_python", "answer_csv"} and isinstance(action_input, str)


def _parse_action_payload_candidate(
    text: str,
    valid_actions: set[str] | None = None,
) -> dict[str, object] | None:
    try:
        payload = _load_single_json_object(text.strip())
    except (json.JSONDecodeError, ValueError):
        return None
    if not _is_valid_action_payload(payload, valid_actions):
        return None
    return payload


def _recover_action_payload_from_response(
    raw_response: str,
    valid_actions: set[str] | None = None,
) -> dict[str, object] | None:
    fenced_blocks = _iter_fenced_blocks(raw_response)

    json_fenced_candidates = [
        payload
        for language, body in fenced_blocks
        if language == "json"
        for payload in [_parse_action_payload_candidate(body, valid_actions)]
        if payload is not None
    ]
    if json_fenced_candidates:
        return json_fenced_candidates[-1]

    fenced_candidates = [
        payload
        for _, body in fenced_blocks
        for payload in [_parse_action_payload_candidate(body, valid_actions)]
        if payload is not None
    ]
    if fenced_candidates:
        return fenced_candidates[-1]

    decoder = json.JSONDecoder()
    scanned_candidates: list[dict[str, object]] = []
    for match in re.finditer(r"{", raw_response):
        try:
            payload, _ = decoder.raw_decode(raw_response[match.start() :])
        except json.JSONDecodeError:
            continue
        if _is_valid_action_payload(payload, valid_actions):
            scanned_candidates.append(payload)
    if scanned_candidates:
        return scanned_candidates[-1]
    return None


def _extract_action_input_string(text: str) -> str | None:
    match = re.search(r'"action_input"\s*:\s*"', text)
    if match is None:
        return None

    chars: list[str] = []
    index = match.end()
    while index < len(text):
        char = text[index]
        if char == "\\":
            if index + 1 >= len(text):
                return None
            chars.append(char)
            chars.append(text[index + 1])
            index += 2
            continue
        if char == '"':
            remainder = text[index + 1 :]
            if re.match(r'\s*(?:}|,\s*"[A-Za-z_][A-Za-z0-9_]*"\s*:)', remainder, flags=re.DOTALL):
                extracted = "".join(chars)
                try:
                    return json.loads(f'"{extracted}"')
                except json.JSONDecodeError:
                    return extracted
        chars.append(char)
        index += 1
    return None


def _parse_execute_python_string_fallback(raw_response: str) -> dict[str, object] | None:
    if re.search(r'"action"\s*:\s*"execute_python"', raw_response) is None:
        return None
    if re.search(r'"action_input"\s*:\s*"', raw_response) is None:
        return None

    code = _extract_action_input_string(raw_response)
    if code is None:
        return None
    return {
        "thought": "",
        "action": "execute_python",
        "action_input": {"code": code},
    }


def _normalize_tool_action_input(action: str, action_input: object) -> dict[str, object]:
    if isinstance(action_input, dict):
        return action_input
    if action == "execute_python" and isinstance(action_input, str):
        return {"code": action_input}
    if action == "answer_csv" and isinstance(action_input, str):
        return {"path": action_input}
    raise ValueError("action_input must be a JSON object.")


def parse_model_step(raw_response: str, valid_actions: set[str] | None = None) -> ModelStep:
    normalized = _strip_json_fence(raw_response)
    try:
        payload = _load_single_json_object(normalized)
    except (json.JSONDecodeError, ValueError) as exc:
        payload = _recover_action_payload_from_response(raw_response, valid_actions)
        if payload is None:
            payload = _parse_execute_python_string_fallback(normalized)
        if payload is None:
            raise exc

    thought = payload.get("thought", "")
    action = payload.get("action")
    action_input = payload.get("action_input", {})
    if not isinstance(thought, str):
        raise ValueError("thought must be a string.")
    if not isinstance(action, str) or not action:
        raise ValueError("action must be a non-empty string.")
    if valid_actions is not None and action not in valid_actions:
        raise ValueError(f"Unknown tool: {action}")
    if not isinstance(action_input, dict) and not (
        action in {"execute_python", "answer_csv"} and isinstance(action_input, str)
    ):
        raise ValueError("action_input must be a JSON object.")

    return ModelStep(
        thought=thought,
        action=action,
        action_input=action_input,
        raw_response=raw_response,
    )


class ReActAgent:
    def __init__(
        self,
        *,
        model: ModelAdapter,
        tools: ToolRegistry,
        config: ReActAgentConfig | None = None,
        system_prompt: str | None = None,
    ) -> None:
        self.model = model
        self.tools = tools
        self.config = config or ReActAgentConfig()
        self.system_prompt = system_prompt or REACT_SYSTEM_PROMPT

    def _build_messages(self, task: PublicTask, state: AgentRuntimeState) -> list[ModelMessage]:
        system_content = build_system_prompt(
            self.tools.describe_for_prompt(),
            system_prompt=self.system_prompt,
        )
        messages = [ModelMessage(role="system", content=system_content)]
        messages.append(ModelMessage(role="user", content=build_task_prompt(task)))
        for step in state.steps:
            messages.append(ModelMessage(role="assistant", content=step.raw_response))
            messages.append(
                ModelMessage(role="user", content=build_observation_prompt(step.observation))
            )
        return messages

    def run(self, task: PublicTask) -> AgentRunResult:
        state = AgentRuntimeState()
        for step_index in range(1, self.config.max_steps + 1):
            raw_response = self.model.complete(self._build_messages(task, state))
            try:
                model_step = parse_model_step(raw_response, valid_actions=set(self.tools.handlers))
                action_input = _normalize_tool_action_input(
                    model_step.action,
                    model_step.action_input,
                )
                tool_result = self.tools.execute(task, model_step.action, action_input)
                observation = {
                    "ok": tool_result.ok,
                    "tool": model_step.action,
                    "content": tool_result.content,
                }
                step_record = StepRecord(
                    step_index=step_index,
                    thought=model_step.thought,
                    action=model_step.action,
                    action_input=action_input,
                    raw_response=raw_response,
                    observation=observation,
                    ok=tool_result.ok,
                )
                state.steps.append(step_record)
                if tool_result.is_terminal:
                    state.answer = tool_result.answer
                    break
            except Exception as exc:
                observation = {
                    "ok": False,
                    "error": str(exc),
                }
                state.steps.append(
                    StepRecord(
                        step_index=step_index,
                        thought="",
                        action="__error__",
                        action_input={},
                        raw_response=raw_response,
                        observation=observation,
                        ok=False,
                    )
                )

        if state.answer is None and state.failure_reason is None:
            state.failure_reason = "Agent did not submit an answer within max_steps."

        return AgentRunResult(
            task_id=task.task_id,
            answer=state.answer,
            steps=list(state.steps),
            failure_reason=state.failure_reason,
        )
