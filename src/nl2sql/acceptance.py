from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal

import sqlglot
from pydantic import Field, model_validator
from sqlglot import exp

from nl2sql.evaluation import evaluate_results
from nl2sql.models import GenerationResult, StrictModel, ValidationExample
from nl2sql.verification.sql import SqlVerifier

AcceptanceRoute = Literal[
    "product_fact", "comparison", "recommendation", "clarification", "unsupported"
]
SQL_ROUTES = {"product_fact", "comparison", "recommendation"}
ANSWERABILITY_EVALUATOR_VERSION = "customer-service-answerability-evaluator-v4"


class AcceptanceExample(StrictModel):
    """A manually reviewed product-consulting acceptance case.

    SQL cases are intentionally isolated from the original competition rows.
    Non-SQL cases define the later agent routing contract and are not passed to
    the NL2SQL generation pipeline.
    """

    id: str
    query: str
    route: AcceptanceRoute
    sql: str | None = None
    difficulty: list[str] = Field(default_factory=list)
    clarification_fields: list[str] = Field(default_factory=list)
    review_status: Literal["candidate", "reviewed"]
    expected_empty: bool = False

    @model_validator(mode="after")
    def validate_route_contract(self) -> AcceptanceExample:
        if self.route in SQL_ROUTES and not self.sql:
            raise ValueError(f"{self.route} cases require Gold SQL")
        if self.route not in SQL_ROUTES and self.sql is not None:
            raise ValueError(f"{self.route} cases must not contain Gold SQL")
        if self.route == "clarification" and not self.clarification_fields:
            raise ValueError("clarification cases require clarification_fields")
        if not self.query.strip():
            raise ValueError("query must not be empty")
        return self

    def as_validation_example(self) -> ValidationExample:
        if self.sql is None:
            raise ValueError(f"Acceptance case {self.id} has no Gold SQL")
        return ValidationExample(
            id=self.id,
            query=self.query,
            sql=self.sql,
            table="customer_service_acceptance",
            type=0,
            used=0,
        )


class CustomerServiceAnswerabilityCase(StrictModel):
    """Human-reviewed data contract for one executable customer-service case."""

    id: str
    candidate_key_fields: list[str] = Field(min_length=1)
    required_answer_fields: list[str] = Field(min_length=1)
    allow_context_candidate_identity: bool = False
    require_order: bool = False
    expected_empty: bool = False

    @model_validator(mode="after")
    def validate_fields(self) -> CustomerServiceAnswerabilityCase:
        if len(set(self.candidate_key_fields)) != len(self.candidate_key_fields):
            raise ValueError("candidate_key_fields must be unique")
        if len(set(self.required_answer_fields)) != len(self.required_answer_fields):
            raise ValueError("required_answer_fields must be unique")
        return self


class CustomerServiceAnswerabilityContract(StrictModel):
    """Versioned answer-data contract, deliberately separate from Gold SQL."""

    version: Literal[
        "customer-service-answerability-v1",
        "customer-service-answerability-v2",
    ]
    cases: list[CustomerServiceAnswerabilityCase] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_case_ids(self) -> CustomerServiceAnswerabilityContract:
        identifiers = [case.id for case in self.cases]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("answerability contract case IDs must be unique")
        return self


def load_acceptance_examples(path: Path) -> list[AcceptanceExample]:
    examples: list[AcceptanceExample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_number}: {exc}") from exc
            try:
                examples.append(AcceptanceExample.model_validate(payload))
            except ValueError as exc:
                raise ValueError(f"Invalid acceptance case at {path}:{line_number}") from exc
    if not examples:
        raise ValueError(f"Acceptance dataset is empty: {path}")
    identifiers = [example.id for example in examples]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Acceptance case IDs must be unique")
    return examples


def acceptance_sql_examples(examples: Iterable[AcceptanceExample]) -> list[ValidationExample]:
    return [example.as_validation_example() for example in examples if example.route in SQL_ROUTES]


def load_customer_service_answerability_contract(
    path: Path,
) -> CustomerServiceAnswerabilityContract:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return CustomerServiceAnswerabilityContract.model_validate(payload)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid customer-service answerability contract: {path}") from exc


def validate_acceptance_examples(
    examples: list[AcceptanceExample],
    *,
    verifier: SqlVerifier,
    official_queries: Iterable[str],
    version: str = "customer-service-acceptance-v1",
) -> dict[str, Any]:
    official_normalized = {_normalize_question(query) for query in official_queries}
    candidate_ids = [example.id for example in examples if example.review_status != "reviewed"]
    if candidate_ids:
        raise ValueError(
            f"Acceptance cases require explicit human review before use: {candidate_ids}"
        )
    duplicate_questions = [
        example.id
        for example in examples
        if _normalize_question(example.query) in official_normalized
    ]
    if duplicate_questions:
        raise ValueError(f"Acceptance questions overlap official data: {duplicate_questions}")
    invalid_sql: dict[str, list[str]] = {}
    empty_result_ids: list[str] = []
    for example in examples:
        if example.route not in SQL_ROUTES:
            continue
        assert example.sql is not None
        validation = verifier.validate(example.sql)
        if not validation.valid:
            invalid_sql[example.id] = validation.errors
            continue
        rows = verifier.execute_rows(example.sql)
        if example.expected_empty and rows:
            invalid_sql[example.id] = ["Gold SQL unexpectedly returned rows"]
        elif not example.expected_empty and not rows:
            empty_result_ids.append(example.id)
    if invalid_sql:
        raise ValueError(f"Acceptance Gold SQL failed validation: {invalid_sql}")
    if empty_result_ids:
        raise ValueError(f"Acceptance Gold SQL returned no rows: {empty_result_ids}")
    route_counts = {
        route: sum(example.route == route for example in examples)
        for route in (
            "product_fact",
            "comparison",
            "recommendation",
            "clarification",
            "unsupported",
        )
    }
    return {
        "version": version,
        "case_count": len(examples),
        "sql_case_count": sum(route_counts[route] for route in SQL_ROUTES),
        "route_counts": route_counts,
        "difficulty_counts": _count_difficulties(examples),
    }


def acceptance_fingerprint(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate_acceptance_sql(
    examples: list[AcceptanceExample],
    results: list[GenerationResult],
    verifier: SqlVerifier,
    *,
    answerability_contract: CustomerServiceAnswerabilityContract | None = None,
) -> dict[str, Any]:
    sql_examples = acceptance_sql_examples(examples)
    expected_ids = {example.id for example in sql_examples}
    result_ids = [result.id for result in results]
    duplicate_ids = sorted(
        {result_id for result_id in result_ids if result_ids.count(result_id) > 1}
    )
    if duplicate_ids:
        raise ValueError(f"Checkpoint contains duplicate acceptance SQL cases: {duplicate_ids}")
    unexpected_ids = sorted(set(result_ids) - expected_ids)
    if unexpected_ids:
        raise ValueError(f"Checkpoint contains unexpected acceptance SQL cases: {unexpected_ids}")
    missing_ids = sorted(expected_ids - set(result_ids))
    if missing_ids:
        raise ValueError(f"Checkpoint is missing acceptance SQL cases: {missing_ids}")
    metrics = evaluate_results(sql_examples, results, verifier)
    overall = metrics["overall"]
    sample_count = len(sql_examples)
    execution_match = int(overall.get("execution_match", 0))
    valid_sql = int(overall.get("valid_sql", 0))
    competition_tolerant_exact = int(overall.get("competition_tolerant_exact", 0))
    report: dict[str, Any] = {
        "acceptance": {
            "sql_case_count": sample_count,
            "competition_tolerant_exact": competition_tolerant_exact,
            "competition_tolerant_exact_rate": (
                competition_tolerant_exact / sample_count if sample_count else 0.0
            ),
            "execution_match": execution_match,
            "execution_match_rate": execution_match / sample_count if sample_count else 0.0,
            "valid_sql": valid_sql,
            "valid_sql_rate": valid_sql / sample_count if sample_count else 0.0,
        },
        "nl2sql": metrics,
    }
    if answerability_contract is not None:
        report["customer_service_answerability"] = _evaluate_customer_service_answerability(
            sql_examples,
            results,
            verifier,
            answerability_contract,
        )
    return report


def _evaluate_customer_service_answerability(
    examples: list[ValidationExample],
    results: list[GenerationResult],
    verifier: SqlVerifier,
    contract: CustomerServiceAnswerabilityContract,
) -> dict[str, Any]:
    contract_by_id = {case.id: case for case in contract.cases}
    expected_ids = {example.id for example in examples}
    contract_ids = set(contract_by_id)
    if contract_ids != expected_ids:
        raise ValueError(
            "Answerability contract IDs must exactly match acceptance SQL cases: "
            f"missing={sorted(expected_ids - contract_ids)}, "
            f"unexpected={sorted(contract_ids - expected_ids)}"
        )

    results_by_id = {result.id: result for result in results}
    cases: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    for example in examples:
        result = results_by_id[example.id]
        evaluation = _evaluate_answerability_case(
            example,
            result,
            verifier,
            contract_by_id[example.id],
        )
        cases.append(evaluation)
        counts[evaluation["status"]] += 1
        for key in (
            "valid_sql",
            "candidate_set_correct",
            "required_field_coverage_complete",
            "required_field_values_correct",
            "order_correct",
        ):
            if evaluation[key]:
                counts[key] += 1

    sample_count = len(examples)
    full = counts["full"]
    partial = counts["partial_projection"]
    return {
        "version": contract.version,
        "evaluator_version": ANSWERABILITY_EVALUATOR_VERSION,
        "sample_count": sample_count,
        "full_answerable": full,
        "full_answerable_rate": full / sample_count if sample_count else 0.0,
        "partial_projection": partial,
        "partial_projection_rate": partial / sample_count if sample_count else 0.0,
        "broadly_usable": full + partial,
        "broadly_usable_rate": (full + partial) / sample_count if sample_count else 0.0,
        "fail": counts["fail"],
        "valid_sql": counts["valid_sql"],
        "valid_sql_rate": counts["valid_sql"] / sample_count if sample_count else 0.0,
        "candidate_set_correct": counts["candidate_set_correct"],
        "candidate_set_accuracy": (
            counts["candidate_set_correct"] / sample_count if sample_count else 0.0
        ),
        "required_field_coverage_complete": counts["required_field_coverage_complete"],
        "required_field_values_correct": counts["required_field_values_correct"],
        "cases": cases,
    }


def _evaluate_answerability_case(
    example: ValidationExample,
    result: GenerationResult,
    verifier: SqlVerifier,
    contract: CustomerServiceAnswerabilityCase,
) -> dict[str, Any]:
    outcome: dict[str, Any] = {
        "id": example.id,
        "status": "fail",
        "valid_sql": False,
        "candidate_set_correct": False,
        "required_field_coverage_complete": False,
        "required_field_values_correct": False,
        "order_correct": not contract.require_order,
        "missing_required_answer_fields": [],
        "error": None,
    }
    if not result.validation.valid:
        outcome["error"] = "generated SQL did not pass validation"
        return outcome
    outcome["valid_sql"] = True
    try:
        gold_columns, gold_rows = verifier.execute_result(example.sql)
        predicted_columns, predicted_rows = verifier.execute_result(result.predicted_sql)
    except Exception as exc:
        outcome["error"] = f"SQL execution failed: {exc}"
        return outcome
    if _table_names(example.sql) != _table_names(result.predicted_sql):
        outcome["error"] = "generated SQL uses a different source table family"
        return outcome

    gold = _column_index(gold_columns, gold_rows)
    predicted = _column_index(predicted_columns, predicted_rows)
    if gold is None or predicted is None:
        outcome["error"] = "duplicate result column names are not supported by this contract"
        return outcome
    required = [_normalize_column_name(field) for field in contract.required_answer_fields]
    keys = [_normalize_column_name(field) for field in contract.candidate_key_fields]
    if any(field not in gold for field in required):
        outcome["error"] = "Gold SQL does not project every configured answer field"
        return outcome

    covered = [field for field in required if field in predicted]
    missing = [field for field in required if field not in predicted]
    outcome["missing_required_answer_fields"] = missing
    outcome["required_field_coverage_complete"] = not missing

    if contract.expected_empty:
        if gold_rows:
            outcome["error"] = "Gold SQL returned rows for an expected-empty contract"
            return outcome
        if predicted_rows:
            return outcome
        if not _empty_result_filters_match(example.sql, result.predicted_sql):
            outcome["error"] = "empty result was produced by different filter semantics"
            return outcome
        outcome["candidate_set_correct"] = True
        outcome["required_field_values_correct"] = True
        if outcome["required_field_coverage_complete"]:
            outcome["status"] = "full"
        elif covered:
            outcome["status"] = "partial_projection"
        return outcome

    context_identity_allowed = contract.allow_context_candidate_identity and len(gold_rows) == 1
    if any(field not in gold for field in keys):
        if not context_identity_allowed:
            outcome["error"] = "Gold SQL does not project every configured candidate key"
            return outcome
        try:
            gold_columns, gold_rows = verifier.execute_result(
                _append_candidate_key_projection(
                    example.sql,
                    contract.candidate_key_fields,
                )
            )
        except Exception as exc:
            outcome["error"] = f"Gold candidate identity verification failed: {exc}"
            return outcome
        gold = _column_index(gold_columns, gold_rows)
        if gold is None or any(field not in gold for field in required + keys):
            outcome["error"] = (
                "Gold candidate identity verification did not return the contract fields"
            )
            return outcome

    key_fields_covered = all(field in predicted for field in keys)
    if not key_fields_covered and not context_identity_allowed:
        outcome["error"] = "generated SQL omits the candidate key for a multi-product answer"
        return outcome

    if key_fields_covered:
        gold_by_key = _rows_by_key(gold_rows, gold, keys)
        predicted_by_key = _rows_by_key(predicted_rows, predicted, keys)
        if gold_by_key is None or predicted_by_key is None:
            outcome["error"] = "candidate key is not unique in the SQL result"
            return outcome
        outcome["candidate_set_correct"] = set(predicted_by_key) == set(gold_by_key)
        if not outcome["candidate_set_correct"]:
            return outcome
        outcome["required_field_values_correct"] = _keyed_field_values_match(
            gold_by_key, predicted_by_key, gold, predicted, covered
        )
    else:
        try:
            identity_columns, identity_rows = verifier.execute_result(
                _append_candidate_key_projection(
                    result.predicted_sql,
                    contract.candidate_key_fields,
                )
            )
        except Exception as exc:
            outcome["error"] = f"candidate identity verification failed: {exc}"
            return outcome
        identity = _column_index(identity_columns, identity_rows)
        if identity is None or any(field not in identity for field in keys):
            outcome["error"] = "candidate identity verification did not return the configured key"
            return outcome
        gold_keys = Counter(tuple(row[gold[field]] for field in keys) for row in gold_rows)
        predicted_keys = Counter(
            tuple(row[identity[field]] for field in keys) for row in identity_rows
        )
        outcome["candidate_set_correct"] = predicted_keys == gold_keys
        if not outcome["candidate_set_correct"]:
            return outcome
        outcome["required_field_values_correct"] = _single_candidate_field_values_match(
            gold_rows, predicted_rows, gold, predicted, covered
        )

    if contract.require_order:
        outcome["order_correct"] = _ordered_required_rows_match(
            gold_rows, predicted_rows, gold, predicted, keys, covered
        )

    if not outcome["required_field_values_correct"] or not outcome["order_correct"]:
        return outcome
    if outcome["required_field_coverage_complete"]:
        outcome["status"] = "full"
    elif covered:
        outcome["status"] = "partial_projection"
    return outcome


def _column_index(columns: list[str], rows: list[tuple[object, ...]]) -> dict[str, int] | None:
    """Index result columns, accepting only lossless duplicate projections."""

    indexes: dict[str, list[int]] = {}
    for index, column in enumerate(columns):
        indexes.setdefault(_normalize_column_name(column), []).append(index)
    for column_indexes in indexes.values():
        if len(column_indexes) < 2:
            continue
        first, *duplicates = column_indexes
        if any(any(row[first] != row[duplicate] for duplicate in duplicates) for row in rows):
            return None
    return {column: indexes[column][0] for column in indexes}


def _normalize_column_name(column: str) -> str:
    return column.strip().lower()


def _table_names(sql: str) -> set[str]:
    try:
        expression = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return set()
    return {table.name.lower() for table in expression.find_all(exp.Table)}


def _empty_result_filters_match(gold_sql: str, predicted_sql: str) -> bool:
    try:
        gold = sqlglot.parse_one(gold_sql, read="sqlite")
        predicted = sqlglot.parse_one(predicted_sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return False
    return _filter_signature(gold) == _filter_signature(predicted)


def _filter_signature(expression: exp.Expression) -> tuple[str, ...]:
    filters: list[str] = []
    for node_type in (exp.Where, exp.Having):
        filters.extend(_normalized_filter_sql(node.this) for node in expression.find_all(node_type))
    filters.extend(
        _normalized_filter_sql(condition)
        for join in expression.find_all(exp.Join)
        if (condition := join.args.get("on")) is not None
    )
    return tuple(sorted(filters))


def _normalized_filter_sql(expression: exp.Expression) -> str:
    if isinstance(expression, exp.And):
        children = _flatten_logical(expression, exp.And)
        return "and(" + ",".join(sorted(_normalized_filter_sql(child) for child in children)) + ")"
    if isinstance(expression, exp.Or):
        children = _flatten_logical(expression, exp.Or)
        return "or(" + ",".join(sorted(_normalized_filter_sql(child) for child in children)) + ")"
    normalized = expression.copy()
    for identifier in normalized.find_all(exp.Identifier):
        identifier.set("quoted", False)
    return normalized.sql(dialect="sqlite", pretty=False).lower()


def _flatten_logical(
    expression: exp.Expression,
    logical_type: type[exp.And] | type[exp.Or],
) -> list[exp.Expression]:
    if isinstance(expression, logical_type):
        return [
            *_flatten_logical(expression.left, logical_type),
            *_flatten_logical(expression.right, logical_type),
        ]
    return [expression]


def _append_candidate_key_projection(sql: str, fields: list[str]) -> str:
    expression = sqlglot.parse_one(sql, read="sqlite")
    selects = list(expression.find_all(exp.Select))
    if len(selects) != 1:
        raise ValueError("context identity verification requires one SELECT")
    select = selects[0]
    select.set(
        "expressions",
        [*select.expressions, *(exp.column(field) for field in fields)],
    )
    return expression.sql(dialect="sqlite")


def _rows_by_key(
    rows: list[tuple[object, ...]],
    columns: dict[str, int],
    key_fields: list[str],
) -> dict[tuple[object, ...], tuple[object, ...]] | None:
    indexed = {tuple(row[columns[field]] for field in key_fields): row for row in rows}
    return indexed if len(indexed) == len(rows) else None


def _keyed_field_values_match(
    gold_rows: dict[tuple[object, ...], tuple[object, ...]],
    predicted_rows: dict[tuple[object, ...], tuple[object, ...]],
    gold_columns: dict[str, int],
    predicted_columns: dict[str, int],
    fields: list[str],
) -> bool:
    return all(
        tuple(gold_row[gold_columns[field]] for field in fields)
        == tuple(predicted_rows[key][predicted_columns[field]] for field in fields)
        for key, gold_row in gold_rows.items()
    )


def _single_candidate_field_values_match(
    gold_rows: list[tuple[object, ...]],
    predicted_rows: list[tuple[object, ...]],
    gold_columns: dict[str, int],
    predicted_columns: dict[str, int],
    fields: list[str],
) -> bool:
    if not fields:
        return False
    gold_values = Counter(tuple(row[gold_columns[field]] for field in fields) for row in gold_rows)
    predicted_values = Counter(
        tuple(row[predicted_columns[field]] for field in fields) for row in predicted_rows
    )
    return gold_values == predicted_values


def _ordered_required_rows_match(
    gold_rows: list[tuple[object, ...]],
    predicted_rows: list[tuple[object, ...]],
    gold_columns: dict[str, int],
    predicted_columns: dict[str, int],
    key_fields: list[str],
    covered_fields: list[str],
) -> bool:
    fields = list(dict.fromkeys(key_fields + covered_fields))
    if any(field not in predicted_columns for field in fields):
        return False
    return [tuple(row[gold_columns[field]] for field in fields) for row in gold_rows] == [
        tuple(row[predicted_columns[field]] for field in fields) for row in predicted_rows
    ]


def build_experiment_manifest(
    *,
    acceptance_path: Path,
    acceptance_version: str,
    answerability_contract_path: Path | None = None,
    checkpoint_path: Path,
    schema_path: Path,
    metrics_path: Path,
    results: list[GenerationResult],
) -> dict[str, Any]:
    manifest = {
        "contract": "customer-service-experiment-v1",
        "acceptance": {
            "path": str(acceptance_path),
            "version": acceptance_version,
            "sha256": acceptance_fingerprint(acceptance_path),
        },
        "checkpoint": {"path": str(checkpoint_path), "sha256": _sha256_file(checkpoint_path)},
        "schema": {"path": str(schema_path), "sha256": _sha256_file(schema_path)},
        "metrics_path": str(metrics_path),
        "models": sorted({result.model for result in results}),
        "providers": sorted({result.provider for result in results}),
        "prompt_versions": sorted({result.prompt_version for result in results}),
        "prompt_sha256": sorted(
            {result.prompt_sha256 for result in results if result.prompt_sha256 is not None}
        ),
        "allowed_tables_by_case": {
            result.id: result.allowed_tables for result in sorted(results, key=lambda item: item.id)
        },
        "repair": {
            "attempted": sum(result.repair_attempted for result in results),
            "succeeded": sum(result.repair_succeeded for result in results),
            "methods": {
                method: sum(result.repair_method == method for result in results)
                for method in sorted(
                    {result.repair_method for result in results if result.repair_method is not None}
                )
            },
        },
        "result_count": len(results),
    }
    if answerability_contract_path is not None:
        manifest["answerability_contract"] = {
            "path": str(answerability_contract_path),
            "sha256": acceptance_fingerprint(answerability_contract_path),
        }
    return manifest


def _count_difficulties(examples: Iterable[AcceptanceExample]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for example in examples:
        for difficulty in example.difficulty:
            counts[difficulty] = counts.get(difficulty, 0) + 1
    return dict(sorted(counts.items()))


def _normalize_question(question: str) -> str:
    return "".join(question.lower().split())


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
