from __future__ import annotations

import hashlib
import json
import random
import re
from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp

from nl2sql.generation.prompts import PromptBuilder
from nl2sql.models import SchemaCatalog, ValidationExample
from nl2sql.training import build_sft_record, validate_sft_export
from nl2sql.verification.sql import SqlVerifier

V5_DATASET_VERSION = "qwen25-direct-sql-v5"
_QUESTION_MARKER = "Natural-language question:\n"
_SPACE = re.compile(r"\s+")


class V5TrainingDataError(ValueError):
    pass


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise V5TrainingDataError(f"missing manifest: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise V5TrainingDataError(f"manifest must be a JSON object: {path}")
    return payload


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise V5TrainingDataError(f"missing JSONL input: {path}")
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise V5TrainingDataError(f"invalid JSON at {path}:{line_number}") from exc
        if not isinstance(record, dict):
            raise V5TrainingDataError(f"expected object at {path}:{line_number}")
        records.append(record)
    return records


def _write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    payload = "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n" for record in records
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8", newline="\n")


def _validate_message_record(record: Mapping[str, Any], *, source: Path) -> str:
    identifier = str(record.get("id", "")).strip()
    messages = record.get("messages")
    if not identifier or not isinstance(messages, list) or len(messages) != 3:
        raise V5TrainingDataError(f"invalid SFT record in {source}: {identifier}")
    if [item.get("role") for item in messages if isinstance(item, dict)] != [
        "system",
        "user",
        "assistant",
    ]:
        raise V5TrainingDataError(f"invalid SFT role order in {source}: {identifier}")
    if any(
        not isinstance(item, dict) or not str(item.get("content", "")).strip() for item in messages
    ):
        raise V5TrainingDataError(f"empty SFT message in {source}: {identifier}")
    return identifier


def _record_question(record: Mapping[str, Any]) -> str:
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return ""
    user = str(messages[1].get("content", ""))
    if _QUESTION_MARKER in user:
        tail = user.rsplit(_QUESTION_MARKER, 1)[1]
        return tail.split("\n\nOutput only", 1)[0].strip()
    return user.strip()


def _question_key(question: str) -> str:
    return _SPACE.sub("", question).casefold()


def _summary(path: Path, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    character_counts = [
        sum(len(str(message.get("content", ""))) for message in record["messages"])
        for record in records
    ]
    return {
        "path": str(path),
        "count": len(records),
        "sha256": _sha256_file(path),
        "ids": [str(record["id"]) for record in records],
        "total_message_characters": sum(character_counts),
        "max_record_characters": max(character_counts, default=0),
    }


def _assert_file_summary(
    path: Path,
    summary: Mapping[str, Any],
    *,
    label: str,
) -> None:
    expected_hash = str(summary.get("sha256", ""))
    expected_count = int(summary.get("count", -1))
    if not expected_hash or expected_hash != _sha256_file(path):
        raise V5TrainingDataError(f"{label} SHA256 does not match its manifest")
    if expected_count != len(_read_jsonl(path)):
        raise V5TrainingDataError(f"{label} count does not match its manifest")


def _table_signature(sql: str) -> tuple[str, ...]:
    try:
        expression = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError as exc:
        raise V5TrainingDataError(f"enumerated SQL cannot be parsed: {exc}") from exc
    cte_names = {cte.alias_or_name for cte in expression.find_all(exp.CTE)}
    return tuple(
        sorted(
            {table.name for table in expression.find_all(exp.Table) if table.name not in cte_names}
        )
    )


def _select_balanced_enumerated(
    records: Sequence[Mapping[str, Any]],
    *,
    per_template: int,
    seed: int,
    blocked_questions: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, int]]:
    if per_template < 1:
        raise V5TrainingDataError("per_template must be positive")
    grouped: dict[str, dict[tuple[str, ...], list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    seen_questions = set(blocked_questions)
    for source_record in records:
        record = dict(source_record)
        template = str(record.get("template_id", "")).strip()
        question = str(record.get("question", "")).strip()
        sql = str(record.get("sql", "")).strip()
        if not template or not question or not sql:
            raise V5TrainingDataError("enumerated record is missing template/question/sql")
        key = _question_key(question)
        if key in seen_questions:
            continue
        seen_questions.add(key)
        grouped[template][_table_signature(sql)].append(record)

    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    template_counts: Counter[str] = Counter()
    signature_counts: Counter[str] = Counter()
    for template in sorted(grouped):
        buckets: list[tuple[tuple[str, ...], deque[dict[str, Any]]]] = []
        for signature, bucket in sorted(grouped[template].items()):
            rng.shuffle(bucket)
            buckets.append((signature, deque(bucket)))
        rng.shuffle(buckets)
        while template_counts[template] < per_template:
            progressed = False
            for signature, bucket in buckets:
                if not bucket or template_counts[template] >= per_template:
                    continue
                record = bucket.popleft()
                selected.append(record)
                template_counts[template] += 1
                signature_counts["+".join(signature)] += 1
                progressed = True
            if not progressed:
                break
        if template_counts[template] != per_template:
            raise V5TrainingDataError(
                f"template {template!r} has only {template_counts[template]} usable rows"
            )
    return selected, dict(sorted(template_counts.items())), dict(sorted(signature_counts.items()))


def build_qwen25_v5_sft(
    *,
    official_dir: Path,
    synthetic_dir: Path,
    enumerated_dir: Path,
    excluded_hard_dir: Path,
    output_dir: Path,
    prompt_builder: PromptBuilder,
    catalog: SchemaCatalog,
    database_path: Path,
    per_template: int = 72,
    seed: int = 20260815,
) -> dict[str, Any]:
    """Build the final direct-SQL corpus without replaying v4 hard duplicates."""

    official_manifest_path = official_dir / "manifest.json"
    synthetic_manifest_path = synthetic_dir / "manifest.json"
    enumerated_manifest_path = enumerated_dir / "manifest.json"
    hard_manifest_path = excluded_hard_dir / "manifest.json"
    official_manifest = _read_json(official_manifest_path)
    synthetic_manifest = _read_json(synthetic_manifest_path)
    enumerated_manifest = _read_json(enumerated_manifest_path)
    hard_manifest = _read_json(hard_manifest_path)

    prompt_version = str(getattr(prompt_builder, "version", ""))
    if not prompt_version:
        raise V5TrainingDataError("prompt builder must expose a version")
    if official_manifest.get("prompt_version") != prompt_version:
        raise V5TrainingDataError("official prompt version does not match v5 builder")
    if synthetic_manifest.get("prompt_version") != prompt_version:
        raise V5TrainingDataError("synthetic prompt version does not match v5 builder")

    official_train_path = official_dir / "train.jsonl"
    official_validation_path = official_dir / "validation.jsonl"
    synthetic_train_path = synthetic_dir / "train.jsonl"
    enumerated_path = enumerated_dir / "records.jsonl"
    hard_train_path = excluded_hard_dir / "train.jsonl"
    _assert_file_summary(official_train_path, official_manifest["train"], label="official train")
    _assert_file_summary(
        official_validation_path,
        official_manifest["validation"],
        label="official validation",
    )
    synthetic_review = synthetic_manifest.get("human_review", {})
    if (
        synthetic_review.get("status") != "review_passed"
        or int(synthetic_review.get("failed", 0)) != 0
        or int(synthetic_review.get("pending", 0)) != 0
    ):
        raise V5TrainingDataError("natural synthetic source is not review-passed")
    synthetic_summary = synthetic_manifest.get("files", {}).get("train", {})
    _assert_file_summary(synthetic_train_path, synthetic_summary, label="natural synthetic train")
    release = enumerated_manifest.get("release", {})
    checks = enumerated_manifest.get("checks", {})
    if release.get("status") != "review_passed" or any(
        checks.get(name) is not True
        for name in (
            "read_only",
            "identifier_valid",
            "execution_required",
            "non_empty_required",
            "holdout_question_guard",
            "blocked_plan_guard",
        )
    ):
        raise V5TrainingDataError("enumerated source has not passed every release gate")
    enumerated_summary = dict(enumerated_manifest.get("records", {}))
    enumerated_summary.setdefault("count", enumerated_manifest.get("count", -1))
    _assert_file_summary(
        enumerated_path,
        enumerated_summary,
        label="enumerated records",
    )

    official = _read_jsonl(official_train_path)
    validation = _read_jsonl(official_validation_path)
    synthetic = _read_jsonl(synthetic_train_path)
    hard = _read_jsonl(hard_train_path)
    for path, records in (
        (official_train_path, official),
        (official_validation_path, validation),
        (synthetic_train_path, synthetic),
        (hard_train_path, hard),
    ):
        for record in records:
            _validate_message_record(record, source=path)

    official_payloads = {
        json.dumps(record["messages"], ensure_ascii=False, separators=(",", ":"))
        for record in official
    }
    hard_duplicate_count = sum(
        json.dumps(record["messages"], ensure_ascii=False, separators=(",", ":"))
        in official_payloads
        for record in hard
    )
    if hard_duplicate_count != len(hard):
        raise V5TrainingDataError(
            "excluded hard replay contains rows that are not exact official duplicates"
        )

    blocked_questions = {
        _question_key(_record_question(record)) for record in official + synthetic + validation
    }
    enumerated_records = _read_jsonl(enumerated_path)
    selected, template_counts, signature_counts = _select_balanced_enumerated(
        enumerated_records,
        per_template=per_template,
        seed=seed,
        blocked_questions=blocked_questions,
    )

    verifier = SqlVerifier(catalog, database_path=database_path)
    enumerated_sft: list[dict[str, Any]] = []
    for template_index, record in enumerate(selected):
        sql = str(record["sql"])
        source_validation = record.get("validation", {})
        holdout_guard = record.get("holdout_guard", {})
        if (
            any(
                source_validation.get(name) is not True
                for name in ("parse_ok", "readonly", "identifiers_ok", "execution_ok")
            )
            or source_validation.get("empty_result") is not False
        ):
            raise V5TrainingDataError(
                f"enumerated source validation is incomplete: {record.get('synthetic_id')}"
            )
        threshold = float(holdout_guard.get("threshold", 0.0))
        similarity = float(holdout_guard.get("max_similarity", 1.0))
        if threshold <= 0 or similarity > threshold:
            raise V5TrainingDataError(
                f"enumerated holdout guard failed: {record.get('synthetic_id')}"
            )
        validation_result = verifier.validate(sql, execute=True)
        if not validation_result.valid or validation_result.execution_ok is not True:
            raise V5TrainingDataError(
                f"enumerated SQL failed execution validation: {record.get('synthetic_id')}"
            )
        if not verifier.execute_rows(sql):
            raise V5TrainingDataError(
                f"enumerated SQL unexpectedly returned no rows: {record.get('synthetic_id')}"
            )
        source_id = str(record["synthetic_id"])
        example = ValidationExample(
            id=f"enum-sql-{source_id}",
            query=str(record["question"]),
            sql=sql,
            table=",".join(str(item) for item in record.get("tables", [])),
            type=1000 + template_index,
            used=1,
        )
        sft = build_sft_record(example, prompt_builder)
        sft.update(
            {
                "source": "enumerated",
                "source_id": source_id,
                "generator_version": record.get("generator_version"),
                "template_id": record.get("template_id"),
                "table_signature": list(_table_signature(sql)),
                "source_sql_sha256": record.get("fingerprints", {}).get("sql_sha256"),
            }
        )
        enumerated_sft.append(sft)

    tagged_official = [{**record, "source": "official"} for record in official]
    tagged_synthetic = [{**record, "source": "synthetic"} for record in synthetic]
    merged = tagged_official + tagged_synthetic + enumerated_sft
    rng = random.Random(seed + 1)
    rng.shuffle(merged)
    ids = [str(record["id"]) for record in merged]
    validation_ids = {str(record["id"]) for record in validation}
    if len(ids) != len(set(ids)):
        raise V5TrainingDataError("v5 training IDs are not unique")
    if set(ids) & validation_ids:
        raise V5TrainingDataError("v5 train and validation IDs overlap")
    question_keys = [_question_key(_record_question(record)) for record in merged]
    if len(question_keys) != len(set(question_keys)):
        raise V5TrainingDataError("v5 training questions are not unique")

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.jsonl"
    validation_path = output_dir / "validation.jsonl"
    _write_jsonl(train_path, merged)
    _write_jsonl(validation_path, validation)
    source_counts = Counter(str(record.get("source", "unlabeled")) for record in merged)
    manifest = {
        "version": V5_DATASET_VERSION,
        "format": "nl2sql-sft-r2-v1",
        "model_input": "messages-jsonl",
        "prompt_version": prompt_version,
        "seed": seed,
        "selection": {
            "strategy": "template-table-round-robin",
            "per_template": per_template,
            "template_counts": template_counts,
            "table_signature_counts": signature_counts,
        },
        "train": _summary(train_path, merged),
        "validation": _summary(validation_path, validation),
        "source_counts": dict(sorted(source_counts.items())),
        "sources": {
            "official": {
                "manifest": str(official_manifest_path),
                "manifest_sha256": _sha256_file(official_manifest_path),
                "train_sha256": _sha256_file(official_train_path),
                "count": len(official),
            },
            "natural_synthetic": {
                "manifest": str(synthetic_manifest_path),
                "manifest_sha256": _sha256_file(synthetic_manifest_path),
                "train_sha256": _sha256_file(synthetic_train_path),
                "count": len(synthetic),
                "review_status": synthetic_review.get("status"),
            },
            "enumerated": {
                "manifest": str(enumerated_manifest_path),
                "manifest_sha256": _sha256_file(enumerated_manifest_path),
                "records_sha256": _sha256_file(enumerated_path),
                "available": len(enumerated_records),
                "selected": len(enumerated_sft),
                "release_status": release.get("status"),
                "max_holdout_similarity": checks.get("max_holdout_similarity"),
            },
        },
        "excluded_hard_replay": {
            "manifest": str(hard_manifest_path),
            "manifest_sha256": _sha256_file(hard_manifest_path),
            "train_sha256": _sha256_file(hard_train_path),
            "count": len(hard),
            "exact_official_duplicates": hard_duplicate_count,
            "reason": "exact duplicate replay with conflicting legacy labels",
            "source_counts": hard_manifest.get("selection", {}).get("source_counts", {}),
        },
        "guards": {
            "hidden_challenge_supplemental_inputs": False,
            "train_validation_id_overlap": [],
            "exact_question_overlap": [],
            "enumerated_sql_reexecuted": True,
            "enumerated_non_empty_required": True,
            "hard_replay_included": False,
        },
        "recommended_source_loss_weights": {
            "official": 1.25,
            "synthetic": 1.0,
            "enumerated": 0.7,
        },
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    validate_sft_export(output_dir)
    return manifest
