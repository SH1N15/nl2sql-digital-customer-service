from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock
from typing import Any, Protocol

from openai import APIConnectionError, APITimeoutError, InternalServerError, OpenAI, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from nl2sql.config import Settings


@dataclass(frozen=True)
class BackendResponse:
    text: str
    latency_seconds: float
    response_id: str | None = None


class ModelBackend(Protocol):
    @property
    def identity(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    @property
    def reasoning_effort(self) -> str: ...

    def generate(self, *, instructions: str, prompt: str) -> BackendResponse: ...


class RequestPacer:
    """Serialize request starts to respect provider RPM limits."""

    def __init__(self, min_interval_seconds: float) -> None:
        self._min_interval_seconds = min_interval_seconds
        self._next_request_at = 0.0
        self._lock = Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.perf_counter()
            delay = max(0.0, self._next_request_at - now)
            if delay:
                time.sleep(delay)
            self._next_request_at = time.perf_counter() + self._min_interval_seconds


class ApiAttemptLogger:
    """Append one privacy-safe record for every actual provider request attempt."""

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._lock = Lock()

    def record(
        self,
        *,
        provider: str,
        model: str,
        wire_api: str,
        outcome: str,
        latency_seconds: float,
        response_id: str | None = None,
        error_type: str | None = None,
        status_code: int | None = None,
    ) -> None:
        if self._path is None:
            return
        payload = {
            "timestamp": datetime.now(UTC).isoformat(),
            "provider": provider,
            "model": model,
            "wire_api": wire_api,
            "outcome": outcome,
            "latency_seconds": latency_seconds,
            "response_id": response_id,
            "error_type": error_type,
            "status_code": status_code,
        }
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


class OpenAIResponsesBackend:
    """Responses API backend for OpenAI-compatible relay endpoints."""

    def __init__(self, settings: Settings) -> None:
        if settings.wire_api != "responses":
            raise ValueError(f"Unsupported wire API: {settings.wire_api}")
        self._settings = settings
        self._pacer = RequestPacer(settings.min_request_interval_seconds)
        self._attempt_logger = ApiAttemptLogger(
            settings.artifacts_dir / "logs" / "api-attempts.jsonl"
            if settings.log_api_attempts
            else None
        )
        self._client = OpenAI(
            api_key=settings.client_api_key,
            base_url=settings.base_url,
            timeout=settings.timeout_seconds,
            max_retries=0,
        )

    @property
    def identity(self) -> str:
        return self._settings.provider_identity

    @property
    def model_name(self) -> str:
        return self._settings.model

    @property
    def reasoning_effort(self) -> str:
        return self._settings.reasoning_effort

    @retry(
        retry=retry_if_exception_type(
            (APIConnectionError, APITimeoutError, InternalServerError, RateLimitError)
        ),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def generate(self, *, instructions: str, prompt: str) -> BackendResponse:
        self._pacer.wait()
        started = time.perf_counter()
        try:
            response = self._client.responses.create(
                model=self._settings.model,
                instructions=instructions,
                input=prompt,
                reasoning={"effort": self._settings.reasoning_effort},  # type: ignore[arg-type]
                store=self._settings.store,
            )
        except Exception as exc:
            self._attempt_logger.record(
                provider=self.identity,
                model=self.model_name,
                wire_api="responses",
                outcome="error",
                latency_seconds=time.perf_counter() - started,
                error_type=type(exc).__name__,
                status_code=getattr(exc, "status_code", None),
            )
            raise
        latency = time.perf_counter() - started
        self._attempt_logger.record(
            provider=self.identity,
            model=self.model_name,
            wire_api="responses",
            outcome="success",
            latency_seconds=latency,
            response_id=getattr(response, "id", None),
        )
        text = _response_text(response)
        if not text.strip():
            raise ValueError("Responses API returned no output text")
        return BackendResponse(
            text=text,
            latency_seconds=latency,
            response_id=getattr(response, "id", None),
        )


class OpenAIChatCompletionsBackend:
    """Chat Completions backend for a local OpenAI-compatible model server."""

    def __init__(
        self,
        settings: Settings,
        *,
        response_format: dict[str, Any] | None = None,
    ) -> None:
        if settings.wire_api != "chat_completions":
            raise ValueError(f"Unsupported wire API: {settings.wire_api}")
        self._settings = settings
        self._response_format = response_format
        self._pacer = RequestPacer(settings.min_request_interval_seconds)
        self._attempt_logger = ApiAttemptLogger(
            settings.artifacts_dir / "logs" / "api-attempts.jsonl"
            if settings.log_api_attempts
            else None
        )
        self._client = OpenAI(
            api_key=settings.client_api_key,
            base_url=settings.base_url,
            timeout=settings.timeout_seconds,
            max_retries=0,
        )

    @property
    def identity(self) -> str:
        return self._settings.provider_identity

    @property
    def model_name(self) -> str:
        return self._settings.model

    @property
    def reasoning_effort(self) -> str:
        return "none"

    @retry(
        retry=retry_if_exception_type(
            (APIConnectionError, APITimeoutError, InternalServerError, RateLimitError)
        ),
        wait=wait_exponential(multiplier=1, min=1, max=20),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def generate(self, *, instructions: str, prompt: str) -> BackendResponse:
        self._pacer.wait()
        started = time.perf_counter()
        try:
            request = {
                "model": self._settings.model,
                "messages": [
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": prompt},
                ],
                "temperature": self._settings.temperature,
                "max_tokens": self._settings.max_output_tokens,
            }
            if self._response_format is not None:
                request["response_format"] = self._response_format
            if self._settings.top_p is not None:
                request["top_p"] = self._settings.top_p
            if self._settings.presence_penalty is not None:
                request["presence_penalty"] = self._settings.presence_penalty
            extra_body = {}
            if self._settings.top_k is not None:
                extra_body["top_k"] = self._settings.top_k
            if self._settings.min_p is not None:
                extra_body["min_p"] = self._settings.min_p
            if self._settings.repetition_penalty is not None:
                extra_body["repetition_penalty"] = self._settings.repetition_penalty
            if self._settings.chat_template_enable_thinking is not None:
                if self._settings.thinking_parameter == "enable_thinking":
                    extra_body["enable_thinking"] = self._settings.chat_template_enable_thinking
                else:
                    extra_body["chat_template_kwargs"] = {
                        "enable_thinking": self._settings.chat_template_enable_thinking
                    }
            if extra_body:
                request["extra_body"] = extra_body
            response = self._client.chat.completions.create(**request)
        except Exception as exc:
            self._attempt_logger.record(
                provider=self.identity,
                model=self.model_name,
                wire_api="chat_completions",
                outcome="error",
                latency_seconds=time.perf_counter() - started,
                error_type=type(exc).__name__,
                status_code=getattr(exc, "status_code", None),
            )
            raise
        latency = time.perf_counter() - started
        self._attempt_logger.record(
            provider=self.identity,
            model=self.model_name,
            wire_api="chat_completions",
            outcome="success",
            latency_seconds=latency,
            response_id=getattr(response, "id", None),
        )
        text = response.choices[0].message.content if response.choices else None
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Chat Completions API returned no output text")
        return BackendResponse(
            text=text,
            latency_seconds=latency,
            response_id=getattr(response, "id", None),
        )


def create_backend(
    settings: Settings,
    *,
    chat_response_format: dict[str, Any] | None = None,
) -> ModelBackend:
    """Create the configured model backend without changing pipeline behavior."""

    if settings.wire_api == "responses":
        return OpenAIResponsesBackend(settings)
    if settings.wire_api == "chat_completions":
        return OpenAIChatCompletionsBackend(
            settings,
            response_format=chat_response_format,
        )
    raise ValueError(f"Unsupported wire API: {settings.wire_api}")


def _response_text(response: object) -> str:
    direct = getattr(response, "output_text", None)
    if isinstance(direct, str) and direct:
        return direct

    fragments: list[str] = []
    for output_item in getattr(response, "output", []) or []:
        for content_item in getattr(output_item, "content", []) or []:
            text = getattr(content_item, "text", None)
            if isinstance(text, str):
                fragments.append(text)
    return "\n".join(fragments)
