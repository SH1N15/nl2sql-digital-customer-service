from __future__ import annotations

import hashlib
import json
import random
import re
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

import sqlglot
from pydantic import Field, model_validator

from nl2sql.acceptance import AcceptanceExample
from nl2sql.models import CompetitionQuestion, GenerationResult, StrictModel
from nl2sql.retrieval import TABLE_ALIASES

PoolSplit = Literal["development", "hidden", "challenge"]
CandidateIntent = Literal["product_fact", "comparison", "recommendation", "aggregate"]

_DOMAIN_TABLES = (
    "air_conditioner",
    "desktop_computer",
    "digital_camera",
    "electric_vehicle",
    "headphones",
    "laptop",
)
_COMPARISON_MARKERS = ("比较", "对比", "相比", "哪个更", "哪款更", "哪台更")
_RECOMMENDATION_MARKERS = ("推荐", "有哪些", "哪些", "有没有", "找", "列出")
_AGGREGATE_PATTERNS = (
    re.compile(r"(?:一共|总共)?有多少(?:种|款|台|个|条)?"),
    re.compile(r"(?:平均|均价|总计|总和|合计)"),
)
_CHALLENGE_MARKERS = (
    "并且",
    "而且",
    "同时",
    "或者",
    "不支持",
    "不超过",
    "至少",
    "以上",
    "以下",
    "排序",
    "前",
)
_NUMERIC_CONSTRAINT = re.compile(r"\d+(?:\.\d+)?\s*(?:元|gb|tb|kg|km|小时|平方米|w|hz|%|年)?", re.I)


class AcceptancePoolCandidate(StrictModel):
    id: str
    source_id: str
    query: str
    split: PoolSplit
    domain: str
    intent: CandidateIntent
    difficulty: list[str] = Field(default_factory=list)
    review_status: Literal["pending", "reviewed", "rejected"] = "pending"
    reviewer_1: str | None = None
    reviewer_2: str | None = None
    sql: str | None = None
    candidate_key_fields: list[str] = Field(default_factory=list)
    required_answer_fields: list[str] = Field(default_factory=list)
    allow_context_candidate_identity: bool = False
    require_order: bool = False
    expected_empty: bool = False
    review_notes: str | None = None

    @model_validator(mode="after")
    def require_double_review_for_release(self) -> AcceptancePoolCandidate:
        if self.review_status == "reviewed":
            if not self.sql or not self.reviewer_1:
                raise ValueError("reviewed candidates require SQL and a reviewer")
            if self.split in {"hidden", "challenge"} and not self.reviewer_2:
                raise ValueError("hidden and challenge candidates require two reviewers")
            if self.reviewer_2 is not None and self.reviewer_1 == self.reviewer_2:
                raise ValueError("reviewers must be independent")
            if not self.candidate_key_fields or not self.required_answer_fields:
                raise ValueError("reviewed candidates require answerability fields")
        return self


def build_acceptance_review_pool(
    questions: list[CompetitionQuestion],
    *,
    seed: int,
    development_count: int,
    hidden_count: int,
    challenge_count: int,
) -> tuple[list[AcceptancePoolCandidate], dict[str, object]]:
    requested = development_count + hidden_count + challenge_count
    if requested > len(questions):
        raise ValueError("requested review pool exceeds available questions")
    normalized_questions = [_question_fingerprint(item.query) for item in questions]
    if len(normalized_questions) != len(set(normalized_questions)):
        raise ValueError("source questions must be unique after normalization")
    classified = [_classify(question) for question in questions]
    challenge_ranked = sorted(
        classified,
        key=lambda item: (-_challenge_score(item), _stable_rank(seed, item.source_id)),
    )
    challenge = challenge_ranked[:challenge_count]
    challenge_ids = {item.source_id for item in challenge}
    remaining = [item for item in classified if item.source_id not in challenge_ids]
    hidden = _stratified_take(remaining, hidden_count, seed=seed + 1)
    hidden_ids = {item.source_id for item in hidden}
    remaining = [item for item in remaining if item.source_id not in hidden_ids]
    development = _stratified_take(remaining, development_count, seed=seed + 2)

    selected: list[AcceptancePoolCandidate] = []
    for split, records in (
        ("development", development),
        ("hidden", hidden),
        ("challenge", challenge),
    ):
        for item in records:
            selected.append(
                item.model_copy(update={"split": split, "id": f"pool-{item.source_id}"})
            )
    selected.sort(key=lambda item: (item.split, int(item.source_id)))
    manifest = {
        "version": "customer-service-acceptance-pool-v1",
        "seed": seed,
        "source_count": len(questions),
        "selected_count": len(selected),
        "split_counts": dict(Counter(item.split for item in selected)),
        "domain_counts": dict(Counter(item.domain for item in selected)),
        "intent_counts": dict(Counter(item.intent for item in selected)),
        "review_policy": {
            "development": "single review permitted; never report as hidden accuracy",
            "hidden": "two independent reviewers required before freeze",
            "challenge": "two independent reviewers required before freeze",
            "model_generated_sql_is_candidate_only": True,
        },
    }
    return selected, manifest


def write_acceptance_review_pool(
    questions: list[CompetitionQuestion],
    *,
    source_path: Path,
    output_dir: Path,
    seed: int = 20260813,
    development_count: int = 40,
    hidden_count: int = 100,
    challenge_count: int = 20,
) -> dict[str, object]:
    records, manifest = build_acceptance_review_pool(
        questions,
        seed=seed,
        development_count=development_count,
        hidden_count=hidden_count,
        challenge_count=challenge_count,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    split_hashes: dict[str, str] = {}
    for split in ("development", "hidden", "challenge"):
        path = output_dir / f"{split}.jsonl"
        payload = "".join(item.model_dump_json() + "\n" for item in records if item.split == split)
        path.write_text(payload, encoding="utf-8")
        split_hashes[split] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest.update(
        {
            "source_path": str(source_path),
            "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
            "split_sha256": split_hashes,
        }
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def audit_review_pool_leakage(
    review_dir: Path,
    *,
    training_paths: list[Path],
) -> dict[str, object]:
    candidates = load_acceptance_review_pool(review_dir)
    candidate_by_fingerprint = {_question_fingerprint(item.query): item for item in candidates}
    overlaps: list[dict[str, str]] = []
    scanned_records = 0
    for path in training_paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                scanned_records += 1
                payload = json.loads(line)
                question = _training_record_question(payload)
                if question is None:
                    continue
                candidate = candidate_by_fingerprint.get(_question_fingerprint(question))
                if candidate is not None:
                    overlaps.append(
                        {
                            "candidate_id": candidate.id,
                            "split": candidate.split,
                            "training_path": str(path),
                            "training_line": str(line_number),
                        }
                    )
    return {
        "version": "customer-service-acceptance-leakage-audit-v1",
        "candidate_count": len(candidates),
        "training_file_count": len(training_paths),
        "training_record_count": scanned_records,
        "exact_question_overlap_count": len(overlaps),
        "passed": not overlaps,
        "overlaps": overlaps,
    }


def audit_review_pool_integrity(
    review_dir: Path,
    *,
    splits: tuple[PoolSplit, ...] = ("hidden", "challenge"),
) -> dict[str, object]:
    """Verify unopened review queues against their creation manifest."""

    if not splits or len(set(splits)) != len(splits):
        raise ValueError("integrity splits must be non-empty and unique")
    manifest_path = review_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_counts = manifest.get("split_counts")
    expected_hashes = manifest.get("split_sha256")
    if not isinstance(expected_counts, dict) or not isinstance(expected_hashes, dict):
        raise ValueError("review manifest requires split_counts and split_sha256")

    reports: list[dict[str, object]] = []
    for split in splits:
        path = review_dir / f"{split}.jsonl"
        records = _load_review_candidate_file(path, expected_split=split)
        actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        expected_count = expected_counts.get(split)
        expected_hash = expected_hashes.get(split)
        errors: list[str] = []
        if expected_count != len(records):
            errors.append(f"count mismatch: expected {expected_count}, found {len(records)}")
        if expected_hash != actual_hash:
            errors.append(f"sha256 mismatch: expected {expected_hash}, found {actual_hash}")
        non_pending = [item.id for item in records if item.review_status != "pending"]
        if non_pending:
            errors.append(f"sealed queue contains non-pending records: {non_pending}")
        reports.append(
            {
                "split": split,
                "path": str(path),
                "expected_count": expected_count,
                "actual_count": len(records),
                "expected_sha256": expected_hash,
                "actual_sha256": actual_hash,
                "status_counts": dict(Counter(item.review_status for item in records)),
                "passed": not errors,
                "errors": errors,
            }
        )
    return {
        "version": "customer-service-review-integrity-v1",
        "review_dir": str(review_dir),
        "manifest": str(manifest_path),
        "splits": list(splits),
        "passed": all(bool(item["passed"]) for item in reports),
        "split_reports": reports,
    }


def load_acceptance_review_pool(review_dir: Path) -> list[AcceptancePoolCandidate]:
    records: list[AcceptancePoolCandidate] = []
    for split in ("development", "hidden", "challenge"):
        path = review_dir / f"{split}.jsonl"
        records.extend(_load_review_candidate_file(path, expected_split=split))
    identifiers = [item.id for item in records]
    source_ids = [item.source_id for item in records]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Review pool candidate IDs must be unique")
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("Review pool source IDs must be unique")
    return records


def load_review_draft(path: Path, *, split: PoolSplit) -> list[AcceptancePoolCandidate]:
    """Load an offline annotation draft without touching the sealed queue."""

    return _load_review_candidate_file(path, expected_split=split)


def promote_review_draft_batch(
    path: Path,
    *,
    split: PoolSplit,
    source_ids: list[str],
    reviewer_2: str,
    review_note: str = "Independent R2 review passed; no disagreement.",
) -> dict[str, object]:
    """Promote an explicitly selected, independently reviewed draft batch.

    The sealed review queues are never touched. Only pending records in the
    external working draft may be promoted, and the requested source IDs must
    match records exactly so an accidental partial batch cannot be released.
    """

    if split not in {"hidden", "challenge"}:
        raise ValueError("only hidden and challenge drafts require a second review")
    normalized_ids = [str(source_id) for source_id in source_ids]
    if not normalized_ids or len(normalized_ids) != len(set(normalized_ids)):
        raise ValueError("source_ids must be non-empty and unique")
    reviewer_2 = reviewer_2.strip()
    if not reviewer_2:
        raise ValueError("reviewer_2 must be non-empty")

    records = load_review_draft(path, split=split)
    by_source_id = {record.source_id: record for record in records}
    requested = set(normalized_ids)
    found = set(by_source_id)
    if requested - found:
        raise ValueError(f"source IDs not found in draft: {sorted(requested - found)}")
    selected = [by_source_id[source_id] for source_id in normalized_ids]
    if any(record.review_status != "pending" for record in selected):
        raise ValueError("selected records must still be pending")
    if any(not record.reviewer_1 for record in selected):
        raise ValueError("selected records require reviewer_1 before R2 promotion")

    promoted: list[AcceptancePoolCandidate] = []
    for record in records:
        if record.source_id not in requested:
            promoted.append(record)
            continue
        notes = record.review_notes or ""
        if review_note and review_note not in notes:
            notes = f"{notes} {review_note}".strip()
        promoted.append(
            record.model_copy(
                update={
                    "review_status": "reviewed",
                    "reviewer_2": reviewer_2,
                    "review_notes": notes or None,
                }
            )
        )

    path.write_text(
        "".join(record.model_dump_json() + "\n" for record in promoted),
        encoding="utf-8",
    )
    return {
        "version": "customer-service-review-batch-promotion-v1",
        "path": str(path),
        "split": split,
        "promoted_count": len(selected),
        "promoted_source_ids": normalized_ids,
        "reviewer_2": reviewer_2,
        "remaining_pending_count": sum(record.review_status == "pending" for record in promoted),
    }


def load_development_review_candidates(review_dir: Path) -> list[AcceptancePoolCandidate]:
    """Load only the review split that may be used for model-assisted labeling."""

    path = review_dir / "development.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing development review queue: {path}")
    records: list[AcceptancePoolCandidate] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                candidate = AcceptancePoolCandidate.model_validate_json(line)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid development review candidate at {path}:{line_number}"
                ) from exc
            if candidate.split != "development":
                raise ValueError(
                    f"Development review candidate split mismatch at {path}:{line_number}"
                )
            records.append(candidate)
    identifiers = [item.id for item in records]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Development review candidate IDs must be unique")
    return records


def build_review_draft_validation_report(
    candidates: list[AcceptancePoolCandidate],
    *,
    verifier: object,
    split: PoolSplit,
    preview_row_limit: int = 3,
    require_reviewed: bool = True,
) -> dict[str, object]:
    """Validate independently authored Gold drafts without loading a model."""

    if preview_row_limit < 0:
        raise ValueError("preview_row_limit must be non-negative")
    if any(candidate.split != split for candidate in candidates):
        raise ValueError("draft candidate split mismatch")

    cases: list[dict[str, object]] = []
    for candidate in candidates:
        errors: list[str] = []
        validation_payload: dict[str, object] | None = None
        execution: dict[str, object] = {
            "attempted": False,
            "succeeded": False,
            "columns": [],
            "row_count": None,
            "preview_rows": [],
            "error": None,
        }
        if require_reviewed and candidate.review_status != "reviewed":
            errors.append("candidate has not completed both review passes")
        if candidate.sql is None:
            errors.append("candidate has no Gold SQL")
        else:
            validation = verifier.validate(candidate.sql)
            validation_payload = validation.model_dump(mode="json")
            if not validation.valid:
                errors.extend(f"SQL validation: {message}" for message in validation.errors)
            else:
                execution["attempted"] = True
                try:
                    columns, rows = verifier.execute_result(candidate.sql)
                except (sqlite3.Error, ValueError) as exc:
                    execution["error"] = str(exc)
                    errors.append(f"SQL execution: {exc}")
                else:
                    execution.update(
                        {
                            "succeeded": True,
                            "columns": columns,
                            "row_count": len(rows),
                            "preview_rows": [
                                [_json_safe_value(value) for value in row]
                                for row in rows[:preview_row_limit]
                            ],
                        }
                    )
                    if candidate.expected_empty and rows:
                        errors.append("expected_empty is true but Gold SQL returned rows")
                    if not candidate.expected_empty and not rows:
                        errors.append("expected_empty is false but Gold SQL returned no rows")
                    result_columns = set(columns)
                    missing_answer_fields = sorted(
                        set(candidate.required_answer_fields) - result_columns
                    )
                    if missing_answer_fields:
                        errors.append(
                            f"required answer fields are not projected: {missing_answer_fields}"
                        )
                    if not candidate.allow_context_candidate_identity:
                        missing_key_fields = sorted(
                            set(candidate.candidate_key_fields) - result_columns
                        )
                        if missing_key_fields:
                            errors.append(
                                f"candidate key fields are not projected: {missing_key_fields}"
                            )
            if candidate.require_order and not _has_top_level_order(candidate.sql):
                errors.append("require_order is true but Gold SQL has no top-level ORDER BY")
        cases.append(
            {
                "id": candidate.id,
                "source_id": candidate.source_id,
                "split": candidate.split,
                "review_status": candidate.review_status,
                "reviewer_1": candidate.reviewer_1,
                "reviewer_2": candidate.reviewer_2,
                "expected_empty": candidate.expected_empty,
                "candidate_key_fields": candidate.candidate_key_fields,
                "required_answer_fields": candidate.required_answer_fields,
                "require_order": candidate.require_order,
                "validation": validation_payload,
                "execution": execution,
                "passed": not errors,
                "errors": errors,
            }
        )
    return {
        "version": "customer-service-review-draft-validation-v1",
        "split": split,
        "candidate_count": len(candidates),
        "passed_count": sum(bool(case["passed"]) for case in cases),
        "failed_count": sum(not bool(case["passed"]) for case in cases),
        "expected_empty_count": sum(candidate.expected_empty for candidate in candidates),
        "require_reviewed": require_reviewed,
        "model_runtime_used": False,
        "passed": all(bool(case["passed"]) for case in cases),
        "cases": cases,
    }


def build_development_candidate_report(
    candidates: list[AcceptancePoolCandidate],
    results: list[GenerationResult],
    *,
    verifier: object,
    preview_row_limit: int = 3,
) -> dict[str, object]:
    """Build model-output evidence for reviewers without creating Gold labels."""

    if preview_row_limit < 0:
        raise ValueError("preview_row_limit must be non-negative")
    if any(candidate.split != "development" for candidate in candidates):
        raise ValueError("Candidate generation is restricted to the development split")
    result_by_id = {result.id: result for result in results}
    if len(result_by_id) != len(results):
        raise ValueError("Generation results must have unique IDs")
    expected_ids = {candidate.id for candidate in candidates}
    if set(result_by_id) != expected_ids:
        raise ValueError("Generation result IDs do not match development candidates")

    rows: list[dict[str, object]] = []
    executable_count = 0
    nonempty_count = 0
    for candidate in candidates:
        result = result_by_id[candidate.id]
        if result.query != candidate.query:
            raise ValueError(f"Generation result query mismatch for {candidate.id}")
        execution: dict[str, object] = {
            "attempted": False,
            "succeeded": False,
            "columns": [],
            "row_count": None,
            "preview_rows": [],
            "error": None,
        }
        if result.validation.valid:
            execution["attempted"] = True
            try:
                columns, result_rows = verifier.execute_result(result.predicted_sql)
            except (sqlite3.Error, ValueError) as exc:
                execution["error"] = str(exc)
            else:
                executable_count += 1
                if result_rows:
                    nonempty_count += 1
                execution.update(
                    {
                        "succeeded": True,
                        "columns": columns,
                        "row_count": len(result_rows),
                        "preview_rows": [
                            [_json_safe_value(value) for value in row]
                            for row in result_rows[:preview_row_limit]
                        ],
                    }
                )
        rows.append(
            {
                "id": candidate.id,
                "source_id": candidate.source_id,
                "query": candidate.query,
                "domain": candidate.domain,
                "intent": candidate.intent,
                "difficulty": candidate.difficulty,
                "predicted_sql": result.predicted_sql,
                "validation": result.validation.model_dump(mode="json"),
                "execution": execution,
                "raw_text": result.raw_text,
                "allowed_tables": result.allowed_tables,
                "repair_attempted": result.repair_attempted,
                "repair_succeeded": result.repair_succeeded,
                "repair_raw_text": result.repair_raw_text,
                "generation_error": result.generation_error,
                "latency_seconds": result.latency_seconds,
                "prompt_version": result.prompt_version,
                "model": result.model,
                "review_warning": (
                    "Candidate SQL is model-generated evidence, not Gold SQL. "
                    "Review and execute it independently before labeling."
                ),
            }
        )
    return {
        "version": "customer-service-review-candidates-v1",
        "split": "development",
        "candidate_count": len(candidates),
        "valid_sql_count": sum(result.validation.valid for result in results),
        "executable_sql_count": executable_count,
        "nonempty_result_count": nonempty_count,
        "model_generated_sql_is_candidate_only": True,
        "cases": rows,
    }


def assert_candidates_disjoint_from_questions(
    candidates: list[AcceptancePoolCandidate],
    questions: list[str],
) -> None:
    """Prevent a candidate from receiving an identical labeled question as few-shot data."""

    labeled_fingerprints = {_question_fingerprint(question) for question in questions}
    overlaps = [
        candidate.id
        for candidate in candidates
        if _question_fingerprint(candidate.query) in labeled_fingerprints
    ]
    if overlaps:
        raise ValueError(
            f"Development review candidates overlap labeled validation questions: {overlaps}"
        )


def _json_safe_value(value: object) -> object:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, bytes):
        return value.hex()
    return str(value)


def _load_review_candidate_file(
    path: Path,
    *,
    expected_split: PoolSplit,
) -> list[AcceptancePoolCandidate]:
    if not path.exists():
        raise FileNotFoundError(f"Missing review queue: {path}")
    records: list[AcceptancePoolCandidate] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                candidate = AcceptancePoolCandidate.model_validate_json(line)
            except ValueError as exc:
                raise ValueError(f"Invalid review candidate at {path}:{line_number}") from exc
            if candidate.split != expected_split:
                raise ValueError(f"Review candidate split mismatch at {path}:{line_number}")
            records.append(candidate)
    identifiers = [item.id for item in records]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError(f"Review candidate IDs must be unique in {path}")
    return records


def _has_top_level_order(sql: str) -> bool:
    try:
        expression = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return False
    return expression.args.get("order") is not None


def align_review_checkpoint_results(
    examples: list[AcceptanceExample],
    results: list[GenerationResult],
) -> tuple[list[GenerationResult], dict[str, object]]:
    """Select and re-key reviewed development results for a frozen acceptance set."""

    if not examples:
        raise ValueError("frozen acceptance set must not be empty")
    result_ids = [result.id for result in results]
    duplicate_result_ids = sorted(
        {result_id for result_id in result_ids if result_ids.count(result_id) > 1}
    )
    if duplicate_result_ids:
        raise ValueError(f"review checkpoint contains duplicate IDs: {duplicate_result_ids}")
    example_ids = [example.id for example in examples]
    duplicate_example_ids = sorted(
        {example_id for example_id in example_ids if example_ids.count(example_id) > 1}
    )
    if duplicate_example_ids:
        raise ValueError(f"frozen acceptance set contains duplicate IDs: {duplicate_example_ids}")

    results_by_id = {result.id: result for result in results}
    aligned: list[GenerationResult] = []
    mappings: list[dict[str, str]] = []
    selected_source_ids: set[str] = set()
    for example in examples:
        match = re.fullmatch(r"cs-v2-(.+)", example.id)
        if match is None:
            raise ValueError(f"unsupported frozen acceptance ID: {example.id}")
        source_id = f"pool-{match.group(1)}"
        result = results_by_id.get(source_id)
        if result is None:
            raise ValueError(f"review checkpoint is missing {source_id} required by {example.id}")
        if _question_fingerprint(result.query) != _question_fingerprint(example.query):
            raise ValueError(f"review checkpoint query mismatch: {source_id} -> {example.id}")
        aligned.append(result.model_copy(update={"id": example.id, "query": example.query}))
        selected_source_ids.add(source_id)
        mappings.append({"source_id": source_id, "target_id": example.id})

    skipped_source_ids = sorted(set(results_by_id) - selected_source_ids)
    return aligned, {
        "version": "customer-service-review-checkpoint-alignment-v1",
        "source_count": len(results),
        "target_count": len(examples),
        "mapped_count": len(aligned),
        "skipped_source_count": len(skipped_source_ids),
        "skipped_source_ids": skipped_source_ids,
        "id_mappings": mappings,
    }


def freeze_acceptance_review_pool(
    review_dir: Path,
    *,
    output_dir: Path,
    verifier: object,
    official_questions: list[str],
    splits: tuple[PoolSplit, ...] = ("development", "hidden", "challenge"),
) -> dict[str, object]:
    """Release reviewed queues as executable acceptance data."""

    from nl2sql.acceptance import (
        AcceptanceExample,
        CustomerServiceAnswerabilityCase,
        CustomerServiceAnswerabilityContract,
        _normalize_question,
    )

    if not splits or len(set(splits)) != len(splits):
        raise ValueError("freeze splits must be non-empty and unique")
    candidates = [
        candidate
        for candidate in load_acceptance_review_pool(review_dir)
        if candidate.split in splits
    ]
    official_fingerprints = {_normalize_question(query) for query in official_questions}
    examples_by_split: dict[str, list[AcceptanceExample]] = defaultdict(list)
    contracts_by_split: dict[str, list[CustomerServiceAnswerabilityCase]] = defaultdict(list)
    for candidate in candidates:
        if candidate.review_status != "reviewed":
            raise ValueError(f"Cannot freeze pending candidate: {candidate.id}")
        if _normalize_question(candidate.query) in official_fingerprints:
            raise ValueError(f"Review candidate overlaps official question: {candidate.id}")
        assert candidate.sql is not None
        validation = verifier.validate(candidate.sql)
        if not validation.valid:
            raise ValueError(f"Gold SQL failed validation for {candidate.id}: {validation.errors}")
        result_rows = verifier.execute_rows(candidate.sql)
        if candidate.expected_empty and result_rows:
            raise ValueError(f"Gold SQL unexpectedly returned rows for {candidate.id}")
        if not candidate.expected_empty and not result_rows:
            raise ValueError(f"Gold SQL returned no rows for {candidate.id}")
        route = (
            "recommendation"
            if candidate.intent in {"recommendation", "aggregate"}
            else candidate.intent
        )
        example = AcceptanceExample(
            id=f"cs-v2-{candidate.source_id}",
            query=candidate.query,
            route=route,
            sql=candidate.sql,
            difficulty=candidate.difficulty,
            review_status="reviewed",
            expected_empty=candidate.expected_empty,
        )
        contract_case = CustomerServiceAnswerabilityCase(
            id=example.id,
            candidate_key_fields=candidate.candidate_key_fields,
            required_answer_fields=candidate.required_answer_fields,
            allow_context_candidate_identity=candidate.allow_context_candidate_identity,
            require_order=candidate.require_order,
            expected_empty=candidate.expected_empty,
        )
        examples_by_split[candidate.split].append(example)
        contracts_by_split[candidate.split].append(contract_case)

    output_dir.mkdir(parents=True, exist_ok=True)
    split_hashes: dict[str, str] = {}
    subset_counts: dict[str, dict[str, int]] = {}
    for split in splits:
        examples = examples_by_split[split]
        contract = CustomerServiceAnswerabilityContract(
            version="customer-service-answerability-v2",
            cases=contracts_by_split[split],
        )
        acceptance_path = output_dir / f"{split}.jsonl"
        acceptance_path.write_text(
            "".join(example.model_dump_json() + "\n" for example in examples),
            encoding="utf-8",
        )
        contract_path = output_dir / f"{split}.answerability.json"
        contract_path.write_text(contract.model_dump_json(indent=2) + "\n", encoding="utf-8")
        answerable_examples = [example for example in examples if not example.expected_empty]
        unanswerable_examples = [example for example in examples if example.expected_empty]
        answerable_contracts = [
            case for case in contracts_by_split[split] if not case.expected_empty
        ]
        unanswerable_contracts = [case for case in contracts_by_split[split] if case.expected_empty]
        for subset, subset_examples, subset_contracts in (
            ("answerable", answerable_examples, answerable_contracts),
            ("unanswerable", unanswerable_examples, unanswerable_contracts),
        ):
            subset_path = output_dir / f"{split}.{subset}.jsonl"
            subset_path.write_text(
                "".join(example.model_dump_json() + "\n" for example in subset_examples),
                encoding="utf-8",
            )
            if subset_contracts:
                subset_contract_path = output_dir / f"{split}.{subset}.answerability.json"
                subset_contract_path.write_text(
                    CustomerServiceAnswerabilityContract(
                        version="customer-service-answerability-v2",
                        cases=subset_contracts,
                    ).model_dump_json(indent=2)
                    + "\n",
                    encoding="utf-8",
                )
        subset_counts[split] = {
            "answerable": len(answerable_examples),
            "unanswerable": len(unanswerable_examples),
        }
        split_hashes[split] = hashlib.sha256(acceptance_path.read_bytes()).hexdigest()
    manifest = {
        "version": "customer-service-acceptance-freeze-v1",
        "source_review_dir": str(review_dir),
        "frozen_splits": list(splits),
        "split_counts": {split: len(examples_by_split[split]) for split in splits},
        "subset_counts": subset_counts,
        "acceptance_sha256": split_hashes,
        "answerability_version": "customer-service-answerability-v2",
        "review_policy_enforced": True,
        "expected_empty_count": sum(candidate.expected_empty for candidate in candidates),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def _classify(question: CompetitionQuestion) -> AcceptancePoolCandidate:
    query = question.query
    matched_domains = {
        table
        for table in _DOMAIN_TABLES
        if any(alias in query.lower() for alias in TABLE_ALIASES.get(table, ()))
    }
    domain = next(iter(matched_domains)) if len(matched_domains) == 1 else "unknown"
    if any(marker in query for marker in _COMPARISON_MARKERS):
        intent: CandidateIntent = "comparison"
    elif any(pattern.search(query) for pattern in _AGGREGATE_PATTERNS):
        intent = "aggregate"
    elif any(marker in query for marker in _RECOMMENDATION_MARKERS) or (
        len(_NUMERIC_CONSTRAINT.findall(query)) > 0
        and any(marker in query for marker in ("它们", "分别", "参数"))
    ):
        intent = "recommendation"
    else:
        intent = "product_fact"
    difficulty: list[str] = []
    numeric_count = len(_NUMERIC_CONSTRAINT.findall(query))
    if numeric_count:
        difficulty.append("numeric_constraint")
    if numeric_count >= 2 or sum(marker in query for marker in _CHALLENGE_MARKERS) >= 2:
        difficulty.append("multi_constraint")
    if intent == "comparison":
        difficulty.append("comparison")
    if intent == "aggregate":
        difficulty.append("aggregate")
    if any(marker in query for marker in ("排序", "从低到高", "从高到低", "前几", "前三")):
        difficulty.append("ordering_or_limit")
    return AcceptancePoolCandidate(
        id=f"pool-{question.id}",
        source_id=question.id,
        query=query,
        split="development",
        domain=domain,
        intent=intent,
        difficulty=difficulty,
    )


def _stratified_take(
    records: list[AcceptancePoolCandidate], count: int, *, seed: int
) -> list[AcceptancePoolCandidate]:
    groups: dict[tuple[str, str, str], list[AcceptancePoolCandidate]] = defaultdict(list)
    for item in records:
        difficulty_bucket = "hard" if "multi_constraint" in item.difficulty else "standard"
        groups[(item.domain, item.intent, difficulty_bucket)].append(item)
    rng = random.Random(seed)
    for values in groups.values():
        rng.shuffle(values)
    selected: list[AcceptancePoolCandidate] = []
    ordered_keys = sorted(groups)
    while len(selected) < count and ordered_keys:
        next_keys: list[tuple[str, str, str]] = []
        for key in ordered_keys:
            if groups[key] and len(selected) < count:
                selected.append(groups[key].pop())
            if groups[key]:
                next_keys.append(key)
        ordered_keys = next_keys
    if len(selected) != count:
        raise ValueError("not enough candidates for requested stratified sample")
    return selected


def _challenge_score(item: AcceptancePoolCandidate) -> int:
    return (
        4 * ("multi_constraint" in item.difficulty)
        + 3 * (item.intent in {"comparison", "aggregate"})
        + 2 * ("ordering_or_limit" in item.difficulty)
        + (item.domain == "unknown")
    )


def _stable_rank(seed: int, source_id: str) -> str:
    return hashlib.sha256(f"{seed}:{source_id}".encode()).hexdigest()


def _training_record_question(payload: object) -> str | None:
    if not isinstance(payload, dict):
        return None
    query = payload.get("query") or payload.get("question")
    if isinstance(query, str) and query.strip():
        return query.strip()
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return None
    user_messages = [
        message.get("content")
        for message in messages
        if isinstance(message, dict) and message.get("role") == "user"
    ]
    if not user_messages or not isinstance(user_messages[-1], str):
        return None
    content = user_messages[-1]
    marker = "Natural-language question:\n"
    if marker not in content:
        return None
    question = content.rsplit(marker, 1)[1]
    return question.split("\n\n", 1)[0].strip()


def _question_fingerprint(question: str) -> str:
    normalized = re.sub(r"\s+", "", question).lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()
