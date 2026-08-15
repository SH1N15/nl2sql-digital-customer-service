from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

from nl2sql.generation.prompts import PromptBuilder
from nl2sql.models import ValidationExample

_DDL_SECTION_HEADINGS = (
    "Authoritative schema for the selected tables:\n",
    "Database DDL:\n",
)
_DDL_SECTION_TERMINATORS = (
    "\n\nRanked schema links:",
    "\n\nRetrieved development examples:",
    "\n\nRelevant values found in the sample database:",
    "\n\nNatural-language question:",
)


def _prompt_schema(user_prompt: str) -> dict[str, set[str]]:
    ddl = ""
    for heading in _DDL_SECTION_HEADINGS:
        if heading not in user_prompt:
            continue
        ddl = user_prompt.split(heading, 1)[1]
        break
    if not ddl:
        raise ValueError("SFT user prompt does not contain a recognized DDL section")
    terminator_positions = [
        ddl.index(marker) for marker in _DDL_SECTION_TERMINATORS if marker in ddl
    ]
    if terminator_positions:
        ddl = ddl[: min(terminator_positions)]

    schema: dict[str, set[str]] = {}
    try:
        statements = sqlglot.parse(ddl.strip(), read="sqlite")
    except sqlglot.errors.SqlglotError as exc:
        raise ValueError(f"Invalid prompt DDL: {exc}") from exc
    for statement in statements:
        if not isinstance(statement, exp.Create):
            continue
        declaration = statement.this
        if not isinstance(declaration, exp.Schema):
            continue
        table_name = declaration.this.name
        schema[table_name] = {
            column.this.name
            for column in declaration.expressions
            if isinstance(column, exp.ColumnDef)
        }
    if not schema:
        raise ValueError("SFT user prompt DDL does not declare any tables")
    return schema


def _validate_sql_uses_prompt_schema(
    expression: exp.Expression,
    user_prompt: str,
) -> None:
    schema = _prompt_schema(user_prompt)
    cte_names = {cte.alias_or_name for cte in expression.find_all(exp.CTE)}
    referenced_tables = {
        table.name for table in expression.find_all(exp.Table) if table.name not in cte_names
    }
    missing_tables = sorted(referenced_tables - schema.keys())
    if missing_tables:
        raise ValueError(
            "assistant SQL uses tables missing from prompt DDL: " + ", ".join(missing_tables)
        )

    table_aliases = {
        table.alias_or_name: table.name
        for table in expression.find_all(exp.Table)
        if table.name in schema
    }
    available_columns = set().union(*schema.values())
    projection_aliases = {
        item.alias for item in expression.expressions if getattr(item, "alias", "")
    }
    missing_columns: set[str] = set()
    for column in expression.find_all(exp.Column):
        if column.name == "*":
            continue
        if column.table:
            table_name = table_aliases.get(column.table, column.table)
            if table_name in schema and column.name not in schema[table_name]:
                missing_columns.add(f"{table_name}.{column.name}")
        elif column.name not in available_columns and column.name not in projection_aliases:
            missing_columns.add(column.name)
    if missing_columns:
        raise ValueError(
            "assistant SQL uses columns missing from prompt DDL: "
            + ", ".join(sorted(missing_columns))
        )


def build_sft_record(
    example: ValidationExample,
    prompt_builder: PromptBuilder,
) -> dict[str, Any]:
    build_for_sql = getattr(prompt_builder, "build_for_sql", None)
    if callable(build_for_sql):
        system, user = build_for_sql(example.query, example.sql)
    else:
        system, user = prompt_builder.build(example.query)
    return {
        "id": example.id,
        "type": example.type,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": example.sql.strip()},
        ],
    }


def write_sft_records(
    path: Path,
    examples: list[ValidationExample],
    prompt_builder: PromptBuilder,
    *,
    record_metadata: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    records = [build_sft_record(example, prompt_builder) for example in examples]
    if record_metadata:
        for record in records:
            metadata = record_metadata.get(str(record["id"]), {})
            protected = {"id", "type", "messages"} & metadata.keys()
            if protected:
                raise ValueError(
                    "SFT record metadata cannot replace protected fields: "
                    + ", ".join(sorted(protected))
                )
            record.update(metadata)
    payload = "".join(
        json.dumps(
            record,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + "\n"
        for record in records
    )
    path.write_text(payload, encoding="utf-8", newline="\n")
    return {
        "path": str(path),
        "count": len(examples),
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "ids": [example.id for example in examples],
        "total_message_characters": sum(
            len(message["content"]) for record in records for message in record["messages"]
        ),
        "max_record_characters": max(
            (sum(len(message["content"]) for message in record["messages"]) for record in records),
            default=0,
        ),
    }


def validate_sft_export(output_dir: Path) -> dict[str, int]:
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    split_ids: dict[str, set[str]] = {}
    total = 0
    for split in ("train", "validation"):
        summary = manifest[split]
        path = output_dir / f"{split}.jsonl"
        raw = path.read_bytes()
        actual_hash = hashlib.sha256(raw).hexdigest()
        if actual_hash != summary["sha256"]:
            raise ValueError(f"{split} SHA256 does not match manifest")

        ids: list[str] = []
        for line_number, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
            record = json.loads(line)
            identifier = str(record.get("id", ""))
            messages = record.get("messages")
            if not identifier or not isinstance(messages, list) or len(messages) != 3:
                raise ValueError(f"Invalid {split} record at line {line_number}")
            if [message.get("role") for message in messages] != [
                "system",
                "user",
                "assistant",
            ]:
                raise ValueError(f"Invalid role order in {split} line {line_number}")
            if any(not str(message.get("content", "")).strip() for message in messages):
                raise ValueError(f"Empty message in {split} line {line_number}")
            try:
                expression = sqlglot.parse_one(messages[-1]["content"], read="sqlite")
            except sqlglot.errors.SqlglotError as exc:
                raise ValueError(
                    f"Invalid assistant SQL in {split} line {line_number}: {exc}"
                ) from exc
            if not isinstance(expression, exp.Query):
                raise ValueError(f"Non-query assistant SQL in {split} line {line_number}")
            try:
                _validate_sql_uses_prompt_schema(expression, messages[1]["content"])
            except ValueError as exc:
                raise ValueError(
                    f"Prompt/schema mismatch in {split} line {line_number} (id={identifier}): {exc}"
                ) from exc
            ids.append(identifier)

        if len(ids) != summary["count"] or ids != summary["ids"]:
            raise ValueError(f"{split} count or ID order does not match manifest")
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate IDs in {split}")
        split_ids[split] = set(ids)
        total += len(ids)

    if split_ids["train"] & split_ids["validation"]:
        raise ValueError("Training and validation IDs overlap")
    return {
        "train": len(split_ids["train"]),
        "validation": len(split_ids["validation"]),
        "total": total,
    }
