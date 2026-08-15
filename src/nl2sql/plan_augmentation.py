from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nl2sql.models import SchemaCatalog, ValidationExample
from nl2sql.query_plan import QueryPlan, QueryPlanCompiler
from nl2sql.query_plan_conversion import GoldSqlToQueryPlanConverter
from nl2sql.semantic import SemanticCatalog
from nl2sql.verification.sql import SqlVerifier


@dataclass(frozen=True, slots=True)
class AugmentedPlanCorpus:
    train_examples: list[ValidationExample]
    validation_examples: list[ValidationExample]
    plans: dict[str, QueryPlan]
    train_sources: dict[str, str]
    train_source_ids: dict[str, str]
    provenance: dict[str, Any]


def query_plan_fingerprint(plan: QueryPlan) -> str:
    payload = json.dumps(
        plan.model_dump(mode="json", exclude_defaults=True, exclude_none=True),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_blocked_plan_fingerprints(
    *plan_maps: dict[str, QueryPlan],
) -> set[str]:
    return {query_plan_fingerprint(plan) for plan_map in plan_maps for plan in plan_map.values()}


def merge_synthetic_plan_shards(
    shard_dirs: list[Path],
    output_dir: Path,
    *,
    semantic_catalog: SemanticCatalog,
) -> dict[str, Any]:
    """Merge resumable synthetic shards with global plan/question deduplication."""

    converter = GoldSqlToQueryPlanConverter(semantic_catalog)
    seen_plan: set[str] = set()
    seen_question: set[str] = set()
    accepted: list[dict[str, Any]] = []
    rejected: Counter[str] = Counter()
    inputs: list[dict[str, Any]] = []
    for shard_dir in shard_dirs:
        records_path = shard_dir / "records.jsonl"
        manifest_path = shard_dir / "manifest.json"
        if not records_path.exists() or not manifest_path.exists():
            raise ValueError(f"synthetic shard is incomplete: {shard_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        review = manifest.get("human_review", {})
        if review.get("status") != "review_passed":
            raise ValueError(f"synthetic shard is not review-passed: {shard_dir}")
        inputs.append(
            {
                "directory": str(shard_dir),
                "records": _file_summary(records_path),
                "manifest": _file_summary(manifest_path),
            }
        )
        for row in _read_jsonl(records_path):
            plan_sha = query_plan_fingerprint(converter.convert(str(row["sql"])))
            question_sha = hashlib.sha256(
                "".join(str(row["question"]).lower().split()).encode("utf-8")
            ).hexdigest()
            if plan_sha in seen_plan:
                rejected["duplicate_plan"] += 1
                continue
            if question_sha in seen_question:
                rejected["duplicate_question"] += 1
                continue
            copied = dict(row)
            copied["source_synthetic_id"] = str(row["synthetic_id"])
            copied["synthetic_id"] = f"plan-syn-{len(accepted):05d}"
            copied.setdefault("fingerprints", {})["plan_sha256"] = plan_sha
            accepted.append(copied)
            seen_plan.add(plan_sha)
            seen_question.add(question_sha)

    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "records.jsonl"
    payload = "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n" for record in accepted
    )
    temporary = records_path.with_suffix(".jsonl.tmp")
    temporary.write_text(payload, encoding="utf-8", newline="\n")
    temporary.replace(records_path)
    manifest = {
        "version": "semantic-plan-synthetic-shards-v1",
        "contract": "query-plan-v1",
        "count": len(accepted),
        "rejected": dict(sorted(rejected.items())),
        "records": _file_summary(records_path),
        "inputs": inputs,
        "human_review": {
            "status": "review_passed",
            "pending": 0,
            "failed": 0,
        },
    }
    manifest_path = output_dir / "manifest.json"
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_manifest.replace(manifest_path)
    return manifest


def assemble_augmented_plan_corpus(
    *,
    examples: list[ValidationExample],
    development_ids: set[str],
    holdout_ids: set[str],
    development_plans: dict[str, QueryPlan],
    holdout_plans: dict[str, QueryPlan],
    synthetic_records_path: Path,
    hard_manifest_path: Path,
    semantic_catalog: SemanticCatalog,
    source_catalog: SchemaCatalog,
    database_path: Path,
    official_paraphrases_per_example: int = 0,
    enumerated_records_path: Path | None = None,
    enumerated_manifest_path: Path | None = None,
) -> AugmentedPlanCorpus:
    """Migrate reviewed SQL assets into the exact QueryPlan training contract.

    Development Gold rows named by the hard-error manifest are tagged as
    ``hard`` instead of being copied under new IDs. This preserves the desired
    training emphasis without teaching the same question/target twice.
    Reviewed three-table synthetic rows are tagged ``schema_contrast`` because
    they explicitly distinguish the laptop semantic view from the normalized
    join tables. All other reviewed rows are tagged ``synthetic``.
    """

    if development_ids & holdout_ids:
        raise ValueError("development and holdout IDs overlap")
    hard_manifest = json.loads(hard_manifest_path.read_text(encoding="utf-8"))
    if hard_manifest.get("holdout_isolated") is not True:
        raise ValueError("hard-error manifest is not holdout-isolated")
    hard_source_ids = {str(item) for item in hard_manifest.get("source_ids", [])}
    if hard_source_ids & holdout_ids:
        raise ValueError("hard-error source IDs overlap holdout")

    by_id = {example.id: example for example in examples}
    if len(by_id) != len(examples):
        raise ValueError("official examples contain duplicate IDs")
    train_examples = [
        by_id[identifier]
        for identifier in sorted(
            development_ids & development_plans.keys(), key=_identifier_sort_key
        )
    ]
    validation_examples = [
        by_id[identifier]
        for identifier in sorted(holdout_ids & holdout_plans.keys(), key=_identifier_sort_key)
    ]
    if {item.id for item in validation_examples} != holdout_ids:
        missing = sorted(holdout_ids - holdout_plans.keys(), key=_identifier_sort_key)
        raise ValueError(f"holdout is missing converted QueryPlans: {missing}")

    plans = {**development_plans, **holdout_plans}
    train_sources = {
        example.id: "hard" if example.id in hard_source_ids else "official"
        for example in train_examples
    }
    train_source_ids = {example.id: example.id for example in train_examples}
    if official_paraphrases_per_example < 0:
        raise ValueError("official_paraphrases_per_example must not be negative")
    original_train_examples = list(train_examples)
    for example in original_train_examples:
        for variant_index in range(official_paraphrases_per_example):
            identifier = f"official-{example.id}-p{variant_index + 1}"
            question = _controlled_paraphrase(example.query, variant_index)
            train_examples.append(example.model_copy(update={"id": identifier, "query": question}))
            plans[identifier] = development_plans[example.id]
            train_sources[identifier] = train_sources[example.id]
            train_source_ids[identifier] = example.id

    converter = GoldSqlToQueryPlanConverter(semantic_catalog)
    compiler = QueryPlanCompiler(semantic_catalog)
    verifier = SqlVerifier(source_catalog, database_path=database_path)
    synthetic_rows = _read_jsonl(synthetic_records_path)
    template_counts: Counter[str] = Counter()
    conversion_counts: Counter[str] = Counter()
    for line_number, row in enumerate(synthetic_rows, start=1):
        identifier = str(row.get("synthetic_id", "")).strip()
        question = str(row.get("question", "")).strip()
        sql = str(row.get("sql", "")).strip()
        tables = [str(item) for item in row.get("tables", [])]
        if not identifier or not question or not sql or not tables:
            raise ValueError(
                f"invalid reviewed synthetic record at {synthetic_records_path}:{line_number}"
            )
        if identifier in plans or identifier in by_id:
            raise ValueError(f"synthetic plan ID collides with another source: {identifier}")
        plan = converter.convert(sql)
        compiled = compiler.compile(plan)
        validation = verifier.validate(compiled, execute=True)
        if not validation.valid or validation.execution_ok is not True:
            raise ValueError(
                f"compiled synthetic plan failed validation for {identifier}: {validation.errors}"
            )
        if verifier.execute_rows(sql) != verifier.execute_rows(compiled):
            raise ValueError(f"compiled synthetic plan changed execution results for {identifier}")
        source = (
            "schema_contrast"
            if any(table.startswith("computer_join_") for table in tables)
            else "synthetic"
        )
        example = ValidationExample(
            id=identifier,
            query=question,
            sql=sql,
            table=",".join(tables),
            type=0,
            used=0,
        )
        train_examples.append(example)
        plans[identifier] = plan
        train_sources[identifier] = source
        train_source_ids[identifier] = identifier
        template_counts[str(row.get("template_id", "unknown"))] += 1
        conversion_counts[source] += 1

    enumerated_template_counts: Counter[str] = Counter()
    if (enumerated_records_path is None) != (enumerated_manifest_path is None):
        raise ValueError("enumerated records and manifest must be provided together")
    if enumerated_records_path is not None and enumerated_manifest_path is not None:
        enumerated_manifest = json.loads(enumerated_manifest_path.read_text(encoding="utf-8"))
        if enumerated_manifest.get("version") != "semantic-plan-enumerator-v1":
            raise ValueError("unexpected semantic-plan enumeration version")
        release = enumerated_manifest.get("release", {})
        if release.get("status") != "review_passed":
            raise ValueError("semantic-plan enumeration is not review-passed")
        if release.get("pending") or release.get("failed"):
            raise ValueError("semantic-plan enumeration review is incomplete")
        enumerated_rows = _read_jsonl(enumerated_records_path)
        if len(enumerated_rows) != enumerated_manifest.get("count"):
            raise ValueError("semantic-plan enumeration count mismatch")
        for line_number, row in enumerate(enumerated_rows, start=1):
            identifier = str(row.get("synthetic_id", "")).strip()
            question = str(row.get("question", "")).strip()
            sql = str(row.get("sql", "")).strip()
            tables = [str(item) for item in row.get("tables", [])]
            if not identifier or not question or not sql or not tables:
                raise ValueError(
                    f"invalid enumerated plan record at {enumerated_records_path}:{line_number}"
                )
            if identifier in plans or identifier in by_id:
                raise ValueError(f"enumerated plan ID collides with another source: {identifier}")
            plan = QueryPlan.model_validate(row.get("plan"))
            compiled = compiler.compile(plan)
            if compiled != sql:
                raise ValueError(f"enumerated compiled SQL mismatch: {identifier}")
            validation = verifier.validate(compiled, execute=True)
            result_rows = verifier.execute_rows(compiled)
            if not validation.valid or validation.execution_ok is not True or not result_rows:
                raise ValueError(f"enumerated plan failed release gate: {identifier}")
            example = ValidationExample(
                id=identifier,
                query=question,
                sql=sql,
                table=",".join(tables),
                type=0,
                used=0,
            )
            train_examples.append(example)
            plans[identifier] = plan
            train_sources[identifier] = "plan_enumerated"
            train_source_ids[identifier] = identifier
            enumerated_template_counts[str(row.get("template_id", "unknown"))] += 1

    source_counts = Counter(train_sources.values())
    excluded_hard_ids = sorted(hard_source_ids - development_plans.keys(), key=_identifier_sort_key)
    provenance = {
        "version": "semantic-plan-augmentation-v1",
        "label_contract": "query-plan-v1",
        "holdout_isolated": True,
        "source_counts": dict(sorted(source_counts.items())),
        "reviewed_synthetic_conversion_counts": dict(sorted(conversion_counts.items())),
        "synthetic_template_counts": dict(sorted(template_counts.items())),
        "enumerated_template_counts": dict(sorted(enumerated_template_counts.items())),
        "excluded_unsupported_hard_ids": excluded_hard_ids,
        "official_paraphrases_per_example": official_paraphrases_per_example,
        "inputs": {
            "synthetic_records": _file_summary(synthetic_records_path),
            "hard_manifest": _file_summary(hard_manifest_path),
            "enumerated_records": (
                _file_summary(enumerated_records_path)
                if enumerated_records_path is not None
                else None
            ),
            "enumerated_manifest": (
                _file_summary(enumerated_manifest_path)
                if enumerated_manifest_path is not None
                else None
            ),
        },
    }
    return AugmentedPlanCorpus(
        train_examples=train_examples,
        validation_examples=validation_examples,
        plans=plans,
        train_sources=train_sources,
        train_source_ids=train_source_ids,
        provenance=provenance,
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"JSONL record must be an object at {path}:{line_number}")
            records.append(record)
    return records


def _file_summary(path: Path) -> dict[str, Any]:
    payload = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _identifier_sort_key(identifier: str) -> tuple[int, int | str]:
    return (0, int(identifier)) if identifier.isdigit() else (1, identifier)


def _controlled_paraphrase(question: str, variant_index: int) -> str:
    templates = (
        "请帮我查询：{question}",
        "我想了解以下信息：{question}",
        "麻烦按这个条件筛选：{question}",
    )
    if variant_index >= len(templates):
        raise ValueError(f"only {len(templates)} controlled official paraphrases are supported")
    normalized = question.strip()
    return templates[variant_index].format(question=normalized)
