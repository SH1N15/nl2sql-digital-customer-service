from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ReasoningEffort = Literal["low", "medium", "high", "xhigh", "max", "ultra"]
WireApi = Literal["responses", "chat_completions"]
PromptStrategy = Literal[
    "baseline",
    "retrieved",
    "retrieved-strict",
    "retrieved-grounded",
    "retrieved-structured",
    "retrieved-linked",
    "retrieved-compact-linked",
    "semantic-plan",
]
AnswerStyle = Literal["fast", "natural"]
ThinkingParameter = Literal["chat_template_kwargs", "enable_thinking"]


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or a local .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    provider: str = Field(default="vllm-local", validation_alias="LLM_PROVIDER")
    base_url: str = Field(validation_alias="LLM_BASE_URL")
    api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("LLM_API_KEY", "OPENAI_API_KEY")
    )
    model: str = Field(
        default="Qwen2.5-7B-CustomerService-v5", validation_alias="LLM_MODEL"
    )
    reasoning_effort: ReasoningEffort = Field(
        default="max", validation_alias="LLM_REASONING_EFFORT"
    )
    wire_api: WireApi = Field(default="responses", validation_alias="LLM_WIRE_API")
    require_local: bool = Field(default=False, validation_alias="LLM_REQUIRE_LOCAL")
    store: bool = Field(default=False, validation_alias="LLM_STORE")
    timeout_seconds: float = Field(default=120.0, validation_alias="LLM_TIMEOUT_SECONDS")
    temperature: float = Field(default=0.0, ge=0.0, le=2.0, validation_alias="LLM_TEMPERATURE")
    top_p: float | None = Field(default=None, gt=0.0, le=1.0, validation_alias="LLM_TOP_P")
    top_k: int | None = Field(default=None, ge=1, le=1000, validation_alias="LLM_TOP_K")
    min_p: float | None = Field(default=None, ge=0.0, le=1.0, validation_alias="LLM_MIN_P")
    presence_penalty: float | None = Field(
        default=None, ge=-2.0, le=2.0, validation_alias="LLM_PRESENCE_PENALTY"
    )
    repetition_penalty: float | None = Field(
        default=None, gt=0.0, le=2.0, validation_alias="LLM_REPETITION_PENALTY"
    )
    max_output_tokens: int = Field(
        default=192, ge=64, le=8192, validation_alias="LLM_MAX_OUTPUT_TOKENS"
    )
    min_request_interval_seconds: float = Field(
        default=0.0,
        ge=0.0,
        le=120.0,
        validation_alias="LLM_MIN_REQUEST_INTERVAL_SECONDS",
    )
    log_api_attempts: bool = Field(
        default=False,
        validation_alias="LLM_LOG_API_ATTEMPTS",
    )
    chat_template_enable_thinking: bool | None = Field(
        default=None,
        validation_alias="LLM_CHAT_TEMPLATE_ENABLE_THINKING",
    )
    thinking_parameter: ThinkingParameter = Field(
        default="chat_template_kwargs", validation_alias="LLM_THINKING_PARAMETER"
    )
    prompt_strategy: PromptStrategy = Field(
        default="retrieved-compact-linked", validation_alias="PROMPT_STRATEGY"
    )
    few_shot_k: int = Field(default=2, ge=0, le=8, validation_alias="FEW_SHOT_K")

    data_dir: Path = Field(default=Path("datasets/development"), validation_alias="DATA_DIR")
    artifacts_dir: Path = Field(default=Path("artifacts"), validation_alias="ARTIFACTS_DIR")
    sql_dialect: Literal["sqlite"] = "sqlite"

    @field_validator("api_key")
    @classmethod
    def api_key_must_not_be_empty(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and not value.get_secret_value().strip():
            raise ValueError("LLM_API_KEY must not be empty")
        return value

    @model_validator(mode="after")
    def validate_endpoint_and_credentials(self) -> Settings:
        from urllib.parse import urlparse

        hostname = (urlparse(self.base_url).hostname or "").lower()
        local_hosts = {"localhost", "127.0.0.1", "::1"}
        if self.require_local and hostname not in local_hosts:
            raise ValueError("LLM_REQUIRE_LOCAL=true requires a localhost or loopback LLM_BASE_URL")
        if self.api_key is None and hostname not in local_hosts:
            raise ValueError("LLM_API_KEY is required for non-local endpoints")
        return self

    @property
    def client_api_key(self) -> str:
        """Return a harmless placeholder for local servers that ignore authentication."""

        if self.api_key is None:
            return "local-no-auth"
        return self.api_key.get_secret_value()

    @property
    def provider_identity(self) -> str:
        """Stable cache identity that excludes credentials."""

        return f"{self.provider}:{self.base_url.rstrip('/')}"


class AnswerSettings(BaseSettings):
    """Independent local model settings for optional Evidence-only answer rewriting."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    enabled: bool = Field(default=False, validation_alias="ANSWER_ENABLED")
    base_url: str | None = Field(default=None, validation_alias="ANSWER_BASE_URL")
    api_key: SecretStr | None = Field(default=None, validation_alias="ANSWER_API_KEY")
    model: str = Field(default="Qwen/Qwen3.5-0.8B", validation_alias="ANSWER_MODEL")
    require_local: bool = Field(default=True, validation_alias="ANSWER_REQUIRE_LOCAL")
    timeout_seconds: float = Field(
        default=8.0, gt=0.0, le=120.0, validation_alias="ANSWER_TIMEOUT_SECONDS"
    )
    temperature: float = Field(default=1.0, ge=0.0, le=2.0, validation_alias="ANSWER_TEMPERATURE")
    top_p: float = Field(default=1.0, gt=0.0, le=1.0, validation_alias="ANSWER_TOP_P")
    top_k: int = Field(default=20, ge=1, le=1000, validation_alias="ANSWER_TOP_K")
    min_p: float = Field(default=0.0, ge=0.0, le=1.0, validation_alias="ANSWER_MIN_P")
    presence_penalty: float = Field(
        default=2.0, ge=-2.0, le=2.0, validation_alias="ANSWER_PRESENCE_PENALTY"
    )
    repetition_penalty: float = Field(
        default=1.0, gt=0.0, le=2.0, validation_alias="ANSWER_REPETITION_PENALTY"
    )
    max_output_tokens: int = Field(
        default=192, ge=64, le=512, validation_alias="ANSWER_MAX_OUTPUT_TOKENS"
    )
    chat_template_enable_thinking: bool = Field(
        default=False,
        validation_alias="ANSWER_CHAT_TEMPLATE_ENABLE_THINKING",
    )
    thinking_parameter: ThinkingParameter = Field(
        default="enable_thinking", validation_alias="ANSWER_THINKING_PARAMETER"
    )

    @field_validator("api_key")
    @classmethod
    def answer_api_key_must_not_be_empty(cls, value: SecretStr | None) -> SecretStr | None:
        if value is not None and not value.get_secret_value().strip():
            raise ValueError("ANSWER_API_KEY must not be empty")
        return value

    @model_validator(mode="after")
    def validate_answer_endpoint(self) -> AnswerSettings:
        from urllib.parse import urlparse

        if not self.enabled:
            return self
        if self.base_url is None or not self.base_url.strip():
            raise ValueError("ANSWER_BASE_URL is required when ANSWER_ENABLED=true")
        hostname = (urlparse(self.base_url).hostname or "").lower()
        local_hosts = {"localhost", "127.0.0.1", "::1"}
        if self.require_local and hostname not in local_hosts:
            raise ValueError(
                "ANSWER_REQUIRE_LOCAL=true requires a localhost or loopback ANSWER_BASE_URL"
            )
        if self.api_key is None and hostname not in local_hosts:
            raise ValueError("ANSWER_API_KEY is required for non-local endpoints")
        return self

    def backend_settings(self, *, artifacts_dir: Path) -> Settings:
        if not self.enabled or self.base_url is None:
            raise ValueError("answer model is not enabled")
        return Settings(
            provider="answer-local",
            base_url=self.base_url,
            api_key=self.api_key,
            model=self.model,
            reasoning_effort="low",
            wire_api="chat_completions",
            require_local=self.require_local,
            store=False,
            timeout_seconds=self.timeout_seconds,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            min_p=self.min_p,
            presence_penalty=self.presence_penalty,
            repetition_penalty=self.repetition_penalty,
            max_output_tokens=self.max_output_tokens,
            min_request_interval_seconds=0.0,
            log_api_attempts=True,
            chat_template_enable_thinking=self.chat_template_enable_thinking,
            thinking_parameter=self.thinking_parameter,
            artifacts_dir=artifacts_dir,
        )
