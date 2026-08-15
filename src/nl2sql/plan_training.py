from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nl2sql.generation.prompts import SemanticPlanPromptBuilder
from nl2sql.models import SchemaCatalog, ValidationExample
from nl2sql.query_plan import QueryPlan, QueryPlanCompiler, parse_query_plan
from nl2sql.semantic import SemanticCatalog
from nl2sql.verification.sql import SqlVerifier


def write_semantic_plan_sft(
    output_dir: Path,
    *,
    train_examples: list[ValidationExample],
    validation_examples: list[ValidationExample],
    plans: dict[str, QueryPlan],
    prompt_builder: SemanticPlanPromptBuilder,
    semantic_catalog: SemanticCatalog,
    train_sources: Mapping[str, str] | None = None,
    train_source_ids: Mapping[str, str] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    train = _write_split(
        output_dir / "train.jsonl",
        train_examples,
        plans,
        prompt_builder,
        sources=train_sources,
        source_ids=train_source_ids,
    )
    validation = _write_split(
        output_dir / "validation.jsonl",
        validation_examples,
        plans,
        prompt_builder,
    )
    if set(train["ids"]) & set(validation["ids"]):
        raise ValueError("semantic-plan train and validation IDs overlap")
    manifest = {
        "version": "semantic-plan-sft-v1",
        "contract": "query-plan-v1",
        "prompt_version": prompt_builder.version,
        "semantic_catalog_version": semantic_catalog.version,
        "source_schema_sha256": semantic_catalog.source_schema_sha256,
        "train": train,
        "validation": validation,
    }
    if provenance is not None:
        manifest["provenance"] = dict(provenance)
    _write_json_atomic(output_dir / "manifest.json", manifest)
    return manifest


def validate_semantic_plan_sft(
    output_dir: Path,
    *,
    semantic_catalog: SemanticCatalog,
    source_catalog: SchemaCatalog,
) -> dict[str, int]:
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("contract") != "query-plan-v1":
        raise ValueError("semantic-plan manifest has the wrong contract")
    if manifest.get("source_schema_sha256") != semantic_catalog.source_schema_sha256:
        raise ValueError("semantic-plan manifest schema hash does not match")

    compiler = QueryPlanCompiler(semantic_catalog)
    verifier = SqlVerifier(source_catalog)
    split_ids: dict[str, set[str]] = {}
    train_source_counts: Counter[str] = Counter()
    content_fingerprints: set[str] = set()
    for split in ("train", "validation"):
        path = output_dir / f"{split}.jsonl"
        payload = path.read_bytes()
        summary = manifest[split]
        if hashlib.sha256(payload).hexdigest() != summary["sha256"]:
            raise ValueError(f"{split} SHA256 does not match manifest")
        ids: list[str] = []
        for line_number, line in enumerate(payload.decode("utf-8").splitlines(), start=1):
            record = json.loads(line)
            identifier = str(record.get("id", ""))
            messages = record.get("messages")
            if not identifier or not isinstance(messages, list) or len(messages) != 3:
                raise ValueError(f"invalid {split} record at line {line_number}")
            if [message.get("role") for message in messages] != [
                "system",
                "user",
                "assistant",
            ]:
                raise ValueError(f"invalid role order in {split} line {line_number}")
            if any(
                not isinstance(message.get("content"), str) or not message["content"].strip()
                for message in messages
            ):
                raise ValueError(f"empty message in {split} line {line_number}")
            source = record.get("source")
            source_id = record.get("source_id")
            if split == "train" and "source_counts" in summary:
                if not isinstance(source, str) or not source.strip():
                    raise ValueError(f"missing source in {split} line {line_number}")
                if not isinstance(source_id, str) or not source_id.strip():
                    raise ValueError(f"missing source_id in {split} line {line_number}")
                train_source_counts[source] += 1
            content_fingerprint = _content_fingerprint(messages)
            if content_fingerprint in content_fingerprints:
                raise ValueError(
                    f"duplicate semantic-plan message content at {split} line {line_number}"
                )
            content_fingerprints.add(content_fingerprint)
            plan = parse_query_plan(messages[-1]["content"])
            compiled = compiler.compile(plan)
            validation = verifier.validate(compiled, execute=False)
            if not validation.valid:
                raise ValueError(
                    f"invalid compiled plan in {split} line {line_number}: {validation.errors}"
                )
            ids.append(identifier)
        if ids != summary["ids"] or len(ids) != summary["count"]:
            raise ValueError(f"{split} count or ID order does not match manifest")
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate IDs in {split}")
        split_ids[split] = set(ids)
        if split == "train" and "source_counts" in summary:
            expected_counts = {
                str(key): int(value) for key, value in summary["source_counts"].items()
            }
            if dict(sorted(train_source_counts.items())) != dict(sorted(expected_counts.items())):
                raise ValueError("train source counts do not match manifest")
    if split_ids["train"] & split_ids["validation"]:
        raise ValueError("semantic-plan train and validation IDs overlap")
    return {
        "train": len(split_ids["train"]),
        "validation": len(split_ids["validation"]),
        "total": len(split_ids["train"] | split_ids["validation"]),
    }


def _write_split(
    path: Path,
    examples: list[ValidationExample],
    plans: dict[str, QueryPlan],
    prompt_builder: SemanticPlanPromptBuilder,
    *,
    sources: Mapping[str, str] | None = None,
    source_ids: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for example in examples:
        plan = plans.get(example.id)
        if plan is None:
            raise ValueError(f"missing converted QueryPlan for official ID {example.id}")
        system, user = prompt_builder.build(example.query)
        assistant = json.dumps(
            plan.model_dump(mode="json", exclude_defaults=True, exclude_none=True),
            ensure_ascii=False,
            separators=(",", ":"),
        )
        record: dict[str, Any] = {
            "id": example.id,
            "type": example.type,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
        }
        if sources is not None:
            source = sources.get(example.id)
            if source is None:
                raise ValueError(f"missing source for semantic-plan ID {example.id}")
            source_id = (
                source_ids.get(example.id, example.id) if source_ids is not None else example.id
            )
            record["source"] = source
            record["source_id"] = source_id
        records.append(record)
    content_fingerprints = [_content_fingerprint(record["messages"]) for record in records]
    if len(content_fingerprints) != len(set(content_fingerprints)):
        raise ValueError(f"duplicate semantic-plan message content in {path}")
    payload = "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n" for record in records
    )
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(payload, encoding="utf-8", newline="\n")
    temporary.replace(path)
    character_counts = [
        sum(len(message["content"]) for message in record["messages"]) for record in records
    ]
    summary = {
        "path": str(path),
        "count": len(records),
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
        "ids": [record["id"] for record in records],
        "mean_message_characters": (
            sum(character_counts) / len(character_counts) if character_counts else 0.0
        ),
        "max_message_characters": max(character_counts, default=0),
    }
    if sources is not None:
        summary["source_counts"] = dict(
            sorted(Counter(str(record["source"]) for record in records).items())
        )
        summary["content_fingerprint_sha256"] = hashlib.sha256(
            "\n".join(content_fingerprints).encode("utf-8")
        ).hexdigest()
    return summary


def _content_fingerprint(messages: list[dict[str, Any]]) -> str:
    payload = json.dumps(
        messages,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
