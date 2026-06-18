from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Protocol

from openai import APIError, OpenAI

_DEFAULT_MODEL_RETRY_BACKOFF_SECONDS = (15.0, 45.0, 90.0)
_TRANSIENT_MODEL_ERROR_MARKERS = (
    "NotEnoughCvError",
    "one_api_error",
    "xunfei response error",
    "rate limit",
    "429",
    "500",
    "502",
    "503",
    "504",
    "timeout",
    "temporarily unavailable",
    "connection reset",
)
_TRANSIENT_MODEL_STATUS_CODES = {429, 500, 502, 503, 504}


def _model_retry_backoff_seconds() -> list[float]:
    raw_backoff = os.environ.get("DATA_AGENT_MODEL_RETRY_BACKOFF_SECONDS")
    if not raw_backoff:
        return list(_DEFAULT_MODEL_RETRY_BACKOFF_SECONDS)

    backoff_seconds: list[float] = []
    for item in raw_backoff.split(","):
        item = item.strip()
        if not item:
            continue
        try:
            seconds = float(item)
        except ValueError:
            return list(_DEFAULT_MODEL_RETRY_BACKOFF_SECONDS)
        if seconds < 0:
            return list(_DEFAULT_MODEL_RETRY_BACKOFF_SECONDS)
        backoff_seconds.append(seconds)
    return (backoff_seconds or list(_DEFAULT_MODEL_RETRY_BACKOFF_SECONDS))[:3]


def _is_transient_model_error(exc: APIError) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code in _TRANSIENT_MODEL_STATUS_CODES:
        return True

    message = f"{type(exc).__name__}: {exc}".lower()
    return any(marker.lower() in message for marker in _TRANSIENT_MODEL_ERROR_MARKERS)


@dataclass(frozen=True, slots=True)
class ModelMessage:
    role: str
    content: str


@dataclass(frozen=True, slots=True)
class ModelStep:
    thought: str
    action: str
    action_input: dict[str, Any]
    raw_response: str


class ModelAdapter(Protocol):
    def complete(self, messages: list[ModelMessage]) -> str:
        raise NotImplementedError


class OpenAIModelAdapter:
    def __init__(
        self,
        *,
        model: str,
        api_base: str,
        api_key: str,
        temperature: float,
    ) -> None:
        self.model = model
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.temperature = temperature

    def complete(self, messages: list[ModelMessage]) -> str:
        if not self.api_key:
            raise RuntimeError("Missing model API key in config.agent.api_key.")

        client = OpenAI(
            api_key=self.api_key,
            base_url=self.api_base,
        )

        backoff_seconds = _model_retry_backoff_seconds()
        for attempt_index in range(len(backoff_seconds) + 1):
            try:
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": message.role, "content": message.content} for message in messages],
                    temperature=self.temperature
                )
                break
            except APIError as exc:
                if attempt_index >= len(backoff_seconds) or not _is_transient_model_error(exc):
                    raise RuntimeError(f"Model request failed: {exc}") from exc

                sleep_seconds = backoff_seconds[attempt_index]
                print(
                    "Transient model error retry "
                    f"attempt {attempt_index + 1}/{len(backoff_seconds)}; "
                    f"sleeping {sleep_seconds:g}s: {exc}",
                    flush=True,
                )
                time.sleep(sleep_seconds)

        choices = response.choices or []
        if not choices:
            raise RuntimeError("Model response missing choices.")
        content = choices[0].message.content
        if not isinstance(content, str):
            raise RuntimeError("Model response missing text content.")
        return content


class ScriptedModelAdapter:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    def complete(self, messages: list[ModelMessage]) -> str:
        del messages
        if not self._responses:
            raise RuntimeError("No scripted model responses remaining.")
        return self._responses.pop(0)
