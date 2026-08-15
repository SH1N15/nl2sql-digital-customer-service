from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ValidationExample(StrictModel):
    id: str
    query: str
    sql: str
    table: str
    type: int
    used: int


class CompetitionQuestion(StrictModel):
    id: str
    query: str


class ColumnSchema(StrictModel):
    name: str
    declared_type: str
    nullable: bool
    sample_values: list[Any] = Field(default_factory=list)


class TableSchema(StrictModel):
    name: str
    row_count: int
    columns: list[ColumnSchema]


class SchemaCatalog(StrictModel):
    dialect: str = "sqlite"
    ddl: str
    tables: list[TableSchema]
    joins: dict[str, list[str]] = Field(default_factory=dict)
    table_aliases: dict[str, list[str]] = Field(default_factory=dict)
    field_aliases: dict[str, dict[str, list[str]]] = Field(default_factory=dict)
    component_columns: dict[str, list[str]] = Field(default_factory=dict)
    semantic_columns: dict[str, list[str]] = Field(default_factory=dict)

    @property
    def table_map(self) -> dict[str, TableSchema]:
        return {table.name: table for table in self.tables}


class SqlValidation(StrictModel):
    valid: bool
    parse_ok: bool
    readonly: bool
    identifiers_ok: bool
    execution_ok: bool | None = None
    normalized_sql: str | None = None
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class GenerationResult(StrictModel):
    id: str
    query: str
    predicted_sql: str
    latency_seconds: float
    provider: str
    model: str
    reasoning_effort: str
    prompt_version: str
    cache_key: str
    validation: SqlValidation
    generation_error: str | None = None
    # Raw model output is retained for local diagnosis.  It is deliberately
    # optional so checkpoints produced before R2 diagnostics remain readable.
    raw_text: str | None = None
    input_tokens: int | None = None
    generated_tokens: int | None = None
    prompt_sha256: str | None = None
    allowed_tables: list[str] = Field(default_factory=list)
    repair_attempted: bool = False
    repair_succeeded: bool = False
    repair_raw_text: str | None = None
    repair_method: str | None = None
    postprocess_reasons: list[str] = Field(default_factory=list)


class SubmissionItem(StrictModel):
    id: str
    query: str
    predicted_sql: str
    lantancy: str

    @field_validator("predicted_sql")
    @classmethod
    def sql_must_not_be_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("predicted_sql must not be empty")
        return value.strip()

    @field_validator("lantancy")
    @classmethod
    def latency_must_be_non_negative_seconds(cls, value: str) -> str:
        if not re.fullmatch(r"(?:0|[1-9]\d*)(?:\.\d+)?s", value):
            raise ValueError("lantancy must be a non-negative number followed by 's'")
        return value


class Submission(StrictModel):
    team_id: str
    results: list[SubmissionItem]
