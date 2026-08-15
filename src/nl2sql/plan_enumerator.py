from __future__ import annotations

import hashlib
import itertools
import json
import math
import sqlite3
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from nl2sql.models import SchemaCatalog
from nl2sql.plan_augmentation import query_plan_fingerprint
from nl2sql.query_plan import (
    OrderPlan,
    PlanExpression,
    PredicateGroup,
    PredicatePlan,
    QueryPlan,
    QueryPlanCompiler,
)
from nl2sql.semantic import SemanticCatalog, SemanticColumn, SemanticTable
from nl2sql.synthetic import closest_question, question_fingerprint
from nl2sql.verification.sql import SqlVerifier

ENUMERATOR_VERSION = "semantic-plan-enumerator-v1"
ENUM_TEMPLATE_IDS = (
    "text_equality",
    "numeric_comparison",
    "numeric_between",
    "multi_condition",
    "text_in",
    "text_like",
    "order_limit",
    "scalar_aggregate",
    "group_count",
    "group_having",
    "two_table_join",
    "three_table_join_aggregate",
)
JOIN_TABLE_NAMES = {
    "computer_join_main",
    "computer_join_config",
    "computer_join_price",
}


@dataclass(frozen=True, slots=True)
class EnumeratedCandidate:
    template_id: str
    question: str
    plan: QueryPlan


@dataclass(frozen=True, slots=True)
class EnumerationSummary:
    records: list[dict[str, Any]]
    attempted: int
    rejected: dict[str, int]


class DeterministicPlanEnumerator:
    def __init__(
        self,
        *,
        source_catalog: SchemaCatalog,
        semantic_catalog: SemanticCatalog,
        database_path: Path,
        blocked_plan_fingerprints: set[str],
        official_question_fingerprints: set[str],
        holdout_questions: dict[str, str],
        max_holdout_similarity: float = 0.86,
    ) -> None:
        self.source_catalog = source_catalog
        self.semantic_catalog = semantic_catalog
        self.database_path = database_path
        self.blocked_plan_fingerprints = blocked_plan_fingerprints
        self.official_question_fingerprints = official_question_fingerprints
        self.holdout_questions = holdout_questions
        self.max_holdout_similarity = max_holdout_similarity
        self.compiler = QueryPlanCompiler(semantic_catalog)
        self.verifier = SqlVerifier(source_catalog, database_path=database_path)
        self.rows = _load_rows(source_catalog, database_path)
        self.single_tables = [
            table for table in semantic_catalog.tables if table.name not in JOIN_TABLE_NAMES
        ]

    def generate(self, count: int) -> EnumerationSummary:
        if count < len(ENUM_TEMPLATE_IDS):
            raise ValueError(f"count must be at least {len(ENUM_TEMPLATE_IDS)}")
        quotas = _template_quotas(count)
        accepted: Counter[str] = Counter()
        seen_plans: set[str] = set()
        seen_questions: set[str] = set()
        records: list[dict[str, Any]] = []
        rejected: Counter[str] = Counter()
        attempted = 0

        def consume(template_id: str, target: int) -> int:
            nonlocal attempted
            before = accepted[template_id]
            for candidate in self._candidates(template_id):
                if accepted[template_id] >= target:
                    break
                attempted += 1
                plan_sha = query_plan_fingerprint(candidate.plan)
                if plan_sha in self.blocked_plan_fingerprints:
                    rejected["blocked_plan"] += 1
                    continue
                if plan_sha in seen_plans:
                    rejected["duplicate_plan"] += 1
                    continue
                question_sha = question_fingerprint(candidate.question)
                if question_sha in self.official_question_fingerprints:
                    rejected["official_question_exact"] += 1
                    continue
                if question_sha in seen_questions:
                    rejected["duplicate_question"] += 1
                    continue
                holdout_similarity, holdout_id = closest_question(
                    candidate.question, self.holdout_questions
                )
                if holdout_similarity >= self.max_holdout_similarity:
                    rejected["holdout_near_duplicate"] += 1
                    continue
                try:
                    sql = self.compiler.compile(candidate.plan)
                    validation = self.verifier.validate(sql, execute=True)
                    result_rows = self.verifier.execute_rows(sql)
                except (ValueError, sqlite3.Error):
                    rejected["compile_or_execute"] += 1
                    continue
                if not validation.valid or validation.execution_ok is not True:
                    rejected["sql_validation"] += 1
                    continue
                if not result_rows:
                    rejected["empty_result"] += 1
                    continue
                identifier = f"enum-{len(records):05d}"
                records.append(
                    {
                        "synthetic_id": identifier,
                        "source": "plan_enumerated",
                        "source_id": identifier,
                        "generator_version": ENUMERATOR_VERSION,
                        "template_id": template_id,
                        "question": candidate.question,
                        "sql": sql,
                        "plan": candidate.plan.model_dump(
                            mode="json", exclude_defaults=True, exclude_none=True
                        ),
                        "tables": [
                            self.semantic_catalog.table_map[table_id].name
                            for table_id in candidate.plan.table_ids
                        ],
                        "fingerprints": {
                            "question_sha256": question_sha,
                            "plan_sha256": plan_sha,
                            "sql_sha256": hashlib.sha256(sql.encode("utf-8")).hexdigest(),
                        },
                        "validation": {
                            "parse_ok": validation.parse_ok,
                            "readonly": validation.readonly,
                            "identifiers_ok": validation.identifiers_ok,
                            "execution_ok": validation.execution_ok,
                            "result_row_count": len(result_rows),
                            "empty_result": False,
                        },
                        "holdout_guard": {
                            "closest_id": holdout_id,
                            "max_similarity": holdout_similarity,
                            "threshold": self.max_holdout_similarity,
                        },
                    }
                )
                accepted[template_id] += 1
                seen_plans.add(plan_sha)
                seen_questions.add(question_sha)
            return accepted[template_id] - before

        for template_id in ENUM_TEMPLATE_IDS:
            consume(template_id, quotas[template_id])

        deficit = count - len(records)
        while deficit:
            progress = 0
            for template_id in ENUM_TEMPLATE_IDS:
                if deficit == 0:
                    break
                added = consume(template_id, accepted[template_id] + deficit)
                progress += added
                deficit -= added
            if progress == 0:
                raise RuntimeError(
                    f"enumerator exhausted after producing {len(records)}/{count} plans"
                )
        return EnumerationSummary(
            records=records,
            attempted=attempted,
            rejected=dict(sorted(rejected.items())),
        )

    def _candidates(self, template_id: str) -> Iterator[EnumeratedCandidate]:
        generators = {
            "text_equality": self._text_equality,
            "numeric_comparison": self._numeric_comparison,
            "numeric_between": self._numeric_between,
            "multi_condition": self._multi_condition,
            "text_in": self._text_in,
            "text_like": self._text_like,
            "order_limit": self._order_limit,
            "scalar_aggregate": self._scalar_aggregate,
            "group_count": self._group_count,
            "group_having": self._group_having,
            "two_table_join": self._two_table_join,
            "three_table_join_aggregate": self._three_table_join_aggregate,
        }
        yield from generators[template_id]()

    def _text_equality(self) -> Iterator[EnumeratedCandidate]:
        for table in self.single_tables:
            for column in self._text_columns(table):
                for value in self._values(table, column):
                    for projection in self._projection_sets(table, {column.id}):
                        plan = QueryPlan(
                            table_ids=[table.id],
                            select=[PlanExpression(column_id=item.id) for item in projection],
                            where=PredicateGroup(
                                predicates=[
                                    PredicatePlan(
                                        expression=PlanExpression(column_id=column.id),
                                        operator="eq",
                                        values=[value],
                                    )
                                ]
                            ),
                        )
                        question = (
                            f"查询{table.name}中{column.name}等于{_display(value)}的"
                            f"{_column_names(projection)}。"
                        )
                        yield EnumeratedCandidate("text_equality", question, plan)

    def _numeric_comparison(self) -> Iterator[EnumeratedCandidate]:
        wording = {"gte": "不低于", "gt": "高于", "lte": "不超过", "lt": "低于"}
        for table in self.single_tables:
            for column in self._numeric_columns(table):
                for value in self._values(table, column):
                    for operator in ("gte", "gt", "lte", "lt"):
                        threshold = _comparison_threshold(value, operator)
                        for projection in self._projection_sets(table, {column.id}):
                            selected = (*projection, column)
                            plan = QueryPlan(
                                table_ids=[table.id],
                                select=[PlanExpression(column_id=item.id) for item in selected],
                                where=PredicateGroup(
                                    predicates=[
                                        PredicatePlan(
                                            expression=PlanExpression(column_id=column.id),
                                            operator=operator,
                                            values=[threshold],
                                        )
                                    ]
                                ),
                            )
                            question = (
                                f"列出{table.name}中{column.name}{wording[operator]}"
                                f"{_display(threshold)}的{_column_names(selected)}。"
                            )
                            yield EnumeratedCandidate("numeric_comparison", question, plan)

    def _numeric_between(self) -> Iterator[EnumeratedCandidate]:
        for table in self.single_tables:
            for column in self._numeric_columns(table):
                values = self._values(table, column)
                for low, high in itertools.combinations(values, 2):
                    if low >= high:
                        continue
                    projection = self._projection_sets(table, {column.id})[0]
                    selected = (*projection, column)
                    plan = QueryPlan(
                        table_ids=[table.id],
                        select=[PlanExpression(column_id=item.id) for item in selected],
                        where=PredicateGroup(
                            predicates=[
                                PredicatePlan(
                                    expression=PlanExpression(column_id=column.id),
                                    operator="between",
                                    values=[low, high],
                                )
                            ]
                        ),
                    )
                    question = (
                        f"找出{table.name}中{column.name}在{_display(low)}到"
                        f"{_display(high)}之间的{_column_names(selected)}。"
                    )
                    yield EnumeratedCandidate("numeric_between", question, plan)

    def _multi_condition(self) -> Iterator[EnumeratedCandidate]:
        for table in self.single_tables:
            text_columns = self._text_columns(table)
            numeric_columns = self._numeric_columns(table)
            for row_index, row in enumerate(self.rows[table.name]):
                del row_index
                for text_column in text_columns:
                    text_value = row.get(text_column.name)
                    if not isinstance(text_value, str) or not text_value.strip():
                        continue
                    for numeric_column in numeric_columns:
                        numeric_value = row.get(numeric_column.name)
                        if not _is_number(numeric_value):
                            continue
                        projection = self._projection_sets(
                            table, {text_column.id, numeric_column.id}
                        )[0]
                        selected = (*projection, numeric_column)
                        for operator, phrase in (("gte", "不低于"), ("lte", "不超过")):
                            plan = QueryPlan(
                                table_ids=[table.id],
                                select=[PlanExpression(column_id=item.id) for item in selected],
                                where=PredicateGroup(
                                    predicates=[
                                        PredicatePlan(
                                            expression=PlanExpression(column_id=text_column.id),
                                            operator="eq",
                                            values=[text_value],
                                        ),
                                        PredicatePlan(
                                            expression=PlanExpression(column_id=numeric_column.id),
                                            operator=operator,
                                            values=[numeric_value],
                                        ),
                                    ]
                                ),
                            )
                            question = (
                                f"查询{table.name}中{text_column.name}等于"
                                f"{_display(text_value)}且{numeric_column.name}{phrase}"
                                f"{_display(numeric_value)}的{_column_names(selected)}。"
                            )
                            yield EnumeratedCandidate("multi_condition", question, plan)

    def _text_in(self) -> Iterator[EnumeratedCandidate]:
        for table in self.single_tables:
            for column in self._text_columns(table):
                values = self._values(table, column)
                for left, right in itertools.combinations(values, 2):
                    projection = self._projection_sets(table, {column.id})[0]
                    plan = QueryPlan(
                        table_ids=[table.id],
                        select=[PlanExpression(column_id=item.id) for item in projection],
                        where=PredicateGroup(
                            predicates=[
                                PredicatePlan(
                                    expression=PlanExpression(column_id=column.id),
                                    operator="in",
                                    values=[left, right],
                                )
                            ]
                        ),
                    )
                    question = (
                        f"列出{table.name}中{column.name}属于{_display(left)}或"
                        f"{_display(right)}的{_column_names(projection)}。"
                    )
                    yield EnumeratedCandidate("text_in", question, plan)

    def _text_like(self) -> Iterator[EnumeratedCandidate]:
        for table in self.single_tables:
            for column in self._text_columns(table):
                for value in self._values(table, column):
                    fragment = _text_fragment(value)
                    if fragment is None:
                        continue
                    projection = self._projection_sets(table, {column.id})[0]
                    plan = QueryPlan(
                        table_ids=[table.id],
                        select=[PlanExpression(column_id=item.id) for item in projection],
                        where=PredicateGroup(
                            predicates=[
                                PredicatePlan(
                                    expression=PlanExpression(column_id=column.id),
                                    operator="contains",
                                    values=[fragment],
                                )
                            ]
                        ),
                    )
                    question = (
                        f"查找{table.name}中{column.name}包含{_display(fragment)}的"
                        f"{_column_names(projection)}。"
                    )
                    yield EnumeratedCandidate("text_like", question, plan)

    def _order_limit(self) -> Iterator[EnumeratedCandidate]:
        for table in self.single_tables:
            for column in self._numeric_columns(table):
                for direction, phrase in (("asc", "从低到高"), ("desc", "从高到低")):
                    for limit in (3, 5):
                        projection = self._projection_sets(table, {column.id})[0]
                        selected = (*projection, column)
                        plan = QueryPlan(
                            table_ids=[table.id],
                            select=[PlanExpression(column_id=item.id) for item in selected],
                            order_by=[
                                OrderPlan(
                                    expression=PlanExpression(column_id=column.id),
                                    direction=direction,
                                )
                            ],
                            limit=limit,
                        )
                        question = (
                            f"将{table.name}按{column.name}{phrase}排序，列出前"
                            f"{limit}条的{_column_names(selected)}。"
                        )
                        yield EnumeratedCandidate("order_limit", question, plan)

    def _scalar_aggregate(self) -> Iterator[EnumeratedCandidate]:
        for table in self.single_tables:
            yield EnumeratedCandidate(
                "scalar_aggregate",
                f"统计{table.name}共有多少条记录？",
                QueryPlan(
                    table_ids=[table.id],
                    select=[PlanExpression(aggregate="count")],
                ),
            )
            for column in self._numeric_columns(table):
                for aggregate, phrase in (
                    ("avg", "平均值"),
                    ("max", "最大值"),
                    ("min", "最小值"),
                    ("sum", "总和"),
                ):
                    yield EnumeratedCandidate(
                        "scalar_aggregate",
                        f"计算{table.name}的{column.name}{phrase}。",
                        QueryPlan(
                            table_ids=[table.id],
                            select=[PlanExpression(column_id=column.id, aggregate=aggregate)],
                        ),
                    )

    def _group_count(self) -> Iterator[EnumeratedCandidate]:
        for table in self.single_tables:
            for column in self._text_columns(table):
                plan = QueryPlan(
                    table_ids=[table.id],
                    select=[
                        PlanExpression(column_id=column.id),
                        PlanExpression(aggregate="count"),
                    ],
                    group_by=[column.id],
                )
                yield EnumeratedCandidate(
                    "group_count",
                    f"按{column.name}分组，统计{table.name}每组的记录数。",
                    plan,
                )

    def _group_having(self) -> Iterator[EnumeratedCandidate]:
        for table in self.single_tables:
            for column in self._text_columns(table):
                counts = Counter(
                    row.get(column.name)
                    for row in self.rows[table.name]
                    if row.get(column.name) is not None
                )
                maximum = max(counts.values(), default=0)
                for threshold in range(2, maximum + 1):
                    plan = QueryPlan(
                        table_ids=[table.id],
                        select=[
                            PlanExpression(column_id=column.id),
                            PlanExpression(aggregate="count"),
                        ],
                        group_by=[column.id],
                        having=PredicateGroup(
                            predicates=[
                                PredicatePlan(
                                    expression=PlanExpression(aggregate="count"),
                                    operator="gte",
                                    values=[threshold],
                                )
                            ]
                        ),
                    )
                    yield EnumeratedCandidate(
                        "group_having",
                        f"按{column.name}分组统计{table.name}，只保留记录数不少于"
                        f"{threshold}的分组。",
                        plan,
                    )

    def _two_table_join(self) -> Iterator[EnumeratedCandidate]:
        main = _table_by_name(self.semantic_catalog, "computer_join_main")
        config = _table_by_name(self.semantic_catalog, "computer_join_config")
        edges = [
            edge
            for edge in self.semantic_catalog.joins
            if {edge.left_table_id, edge.right_table_id} == {main.id, config.id}
        ]
        main_identifiers = [column for column in main.columns if column.role == "identifier"]
        for edge in edges:
            for column in self._numeric_columns(config):
                for value in self._values(config, column):
                    for operator, phrase in (("gte", "不低于"), ("lte", "不超过")):
                        for identity in main_identifiers[:3]:
                            selected = (identity, column)
                            plan = QueryPlan(
                                table_ids=[main.id, config.id],
                                join_edge_ids=[edge.id],
                                select=[PlanExpression(column_id=item.id) for item in selected],
                                where=PredicateGroup(
                                    predicates=[
                                        PredicatePlan(
                                            expression=PlanExpression(column_id=column.id),
                                            operator=operator,
                                            values=[value],
                                        )
                                    ]
                                ),
                            )
                            question = (
                                f"连接{main.name}和{config.name}，通过"
                                f"{_edge_description(edge, self.semantic_catalog)}，筛选"
                                f"{column.name}{phrase}{_display(value)}，列出"
                                f"{_column_names(selected)}。"
                            )
                            yield EnumeratedCandidate("two_table_join", question, plan)

    def _three_table_join_aggregate(self) -> Iterator[EnumeratedCandidate]:
        main = _table_by_name(self.semantic_catalog, "computer_join_main")
        config = _table_by_name(self.semantic_catalog, "computer_join_config")
        price = _table_by_name(self.semantic_catalog, "computer_join_price")
        main_config = [
            edge
            for edge in self.semantic_catalog.joins
            if {edge.left_table_id, edge.right_table_id} == {main.id, config.id}
        ]
        main_price = [
            edge
            for edge in self.semantic_catalog.joins
            if {edge.left_table_id, edge.right_table_id} == {main.id, price.id}
        ]
        group_columns = [column for column in main.columns if column.role == "identifier"]
        price_columns = self._numeric_columns(price)
        for left_edge, right_edge in itertools.product(main_config, main_price):
            for predicate_column in self._numeric_columns(config):
                for value in self._values(config, predicate_column):
                    for aggregate_column in price_columns:
                        for group_column in group_columns[:2]:
                            for operator, phrase in (("gte", "不低于"), ("lte", "不超过")):
                                plan = QueryPlan(
                                    table_ids=[main.id, config.id, price.id],
                                    join_edge_ids=[left_edge.id, right_edge.id],
                                    select=[
                                        PlanExpression(column_id=group_column.id),
                                        PlanExpression(
                                            column_id=aggregate_column.id,
                                            aggregate="avg",
                                        ),
                                    ],
                                    where=PredicateGroup(
                                        predicates=[
                                            PredicatePlan(
                                                expression=PlanExpression(
                                                    column_id=predicate_column.id
                                                ),
                                                operator=operator,
                                                values=[value],
                                            )
                                        ]
                                    ),
                                    group_by=[group_column.id],
                                )
                                question = (
                                    f"连接{main.name}、{config.name}和{price.name}，通过"
                                    f"{_edge_description(left_edge, self.semantic_catalog)}及"
                                    f"{_edge_description(right_edge, self.semantic_catalog)}，按"
                                    f"{group_column.name}分组，筛选{predicate_column.name}{phrase}"
                                    f"{_display(value)}，计算每组{aggregate_column.name}的平均值。"
                                )
                                yield EnumeratedCandidate(
                                    "three_table_join_aggregate", question, plan
                                )

    def _text_columns(self, table: SemanticTable) -> list[SemanticColumn]:
        return [
            column
            for column in table.columns
            if column.declared_type == "TEXT"
            and any(
                isinstance(value, str) and 1 < len(value) <= 80
                for value in self._values(table, column)
            )
        ]

    def _numeric_columns(self, table: SemanticTable) -> list[SemanticColumn]:
        return [
            column
            for column in table.columns
            if column.declared_type in {"INTEGER", "REAL"} and self._values(table, column)
        ]

    def _values(self, table: SemanticTable, column: SemanticColumn) -> list[Any]:
        values = {
            (type(row.get(column.name)).__name__, row.get(column.name))
            for row in self.rows[table.name]
            if row.get(column.name) is not None
        }
        return [item[1] for item in sorted(values, key=lambda item: (item[0], str(item[1])))]

    @staticmethod
    def _projection_sets(
        table: SemanticTable, excluded: set[str]
    ) -> list[tuple[SemanticColumn, ...]]:
        preferred = [
            column
            for column in table.columns
            if column.role == "identifier" and column.id not in excluded
        ]
        available = preferred or [column for column in table.columns if column.id not in excluded]
        projections = [(column,) for column in available]
        projections.extend(itertools.combinations(available, 2))
        return projections or [(table.columns[0],)]


def write_plan_enumeration(
    output_dir: Path,
    *,
    summary: EnumerationSummary,
    source_schema_path: Path,
    database_path: Path,
    split_manifest_path: Path,
    blocked_plan_fingerprints: set[str],
    review_count: int = 120,
) -> dict[str, Any]:
    if review_count < 0 or review_count > len(summary.records):
        raise ValueError("review_count must be within the enumerated record count")
    output_dir.mkdir(parents=True, exist_ok=True)
    records_path = output_dir / "records.jsonl"
    payload = "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        for record in summary.records
    )
    temporary = records_path.with_suffix(".jsonl.tmp")
    temporary.write_text(payload, encoding="utf-8", newline="\n")
    temporary.replace(records_path)
    review_records = _select_review_records(summary.records, review_count)
    review_path = output_dir / "review-sample.jsonl"
    review_payload = "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        for record in review_records
    )
    temporary_review = review_path.with_suffix(".jsonl.tmp")
    temporary_review.write_text(review_payload, encoding="utf-8", newline="\n")
    temporary_review.replace(review_path)
    (output_dir / "REVIEW.md").write_text(
        "# QueryPlan enumeration manual review\n\n"
        "Review every row in `review-sample.jsonl`. Set `review_status` to `pass` "
        "or `fail`, fill `reviewer`, set every applicable check, and explain failures "
        "in `notes`. Training export is blocked until every selected row passes.\n",
        encoding="utf-8",
        newline="\n",
    )
    template_counts = Counter(record["template_id"] for record in summary.records)
    manifest = {
        "version": ENUMERATOR_VERSION,
        "contract": "query-plan-v1",
        "count": len(summary.records),
        "attempted": summary.attempted,
        "rejected": summary.rejected,
        "template_counts": dict(sorted(template_counts.items())),
        "checks": {
            "read_only": True,
            "identifier_valid": True,
            "execution_required": True,
            "non_empty_required": True,
            "holdout_question_guard": True,
            "blocked_plan_guard": True,
            "blocked_plan_fingerprint_count": len(blocked_plan_fingerprints),
            "blocked_plan_fingerprints_sha256": _fingerprint_set_sha256(blocked_plan_fingerprints),
            "max_holdout_similarity": max(
                (float(record["holdout_guard"]["max_similarity"]) for record in summary.records),
                default=0.0,
            ),
        },
        "records": _path_summary(records_path),
        "review_sample": {
            **_path_summary(review_path),
            "count": len(review_records),
            "ids": [record["synthetic_id"] for record in review_records],
        },
        "inputs": {
            "schema": _path_summary(source_schema_path),
            "database": _path_summary(database_path),
            "split_manifest": _path_summary(split_manifest_path),
        },
        "release": {
            "status": ("review_passed" if not review_records else "pending_human_review"),
            "manual_review_required": True,
            "selected": len(review_records),
            "passed": 0,
            "failed": 0,
            "pending": len(review_records),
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


def finalize_plan_enumeration_review(output_dir: Path) -> dict[str, Any]:
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    review_path = output_dir / "review-sample.jsonl"
    records = [
        json.loads(line)
        for line in review_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    counts = {"passed": 0, "failed": 0, "pending": 0}
    for line_number, record in enumerate(records, start=1):
        status = record.get("review_status")
        if status == "pending_human":
            counts["pending"] += 1
            continue
        if status not in {"pass", "fail"}:
            raise ValueError(f"invalid review status at line {line_number}")
        if not str(record.get("reviewer") or "").strip():
            raise ValueError(f"reviewer is required at line {line_number}")
        checks = record.get("checks")
        if not isinstance(checks, dict) or any(
            value not in {True, False, None} for value in checks.values()
        ):
            raise ValueError(f"invalid review checks at line {line_number}")
        if status == "pass":
            required = {"semantic_alignment", "projection_complete"}
            template_id = record.get("template_id")
            if template_id not in {"order_limit", "scalar_aggregate", "group_count"}:
                required.add("literal_preservation")
            if template_id in {
                "scalar_aggregate",
                "group_count",
                "group_having",
                "three_table_join_aggregate",
            }:
                required.add("aggregation_correct")
            if template_id in {"two_table_join", "three_table_join_aggregate"}:
                required.add("join_correct")
            missing = sorted(key for key in required if checks.get(key) is not True)
            if missing or any(value is False for value in checks.values()):
                raise ValueError(
                    f"passing review has incomplete checks at line {line_number}: "
                    + ", ".join(missing)
                )
            counts["passed"] += 1
        else:
            if not str(record.get("notes") or "").strip():
                raise ValueError(f"failed review requires notes at line {line_number}")
            counts["failed"] += 1
    if counts["pending"]:
        status = "pending_human_review"
    elif counts["failed"]:
        status = "review_failed"
    else:
        status = "review_passed"
    manifest["review_sample"] = {
        **_path_summary(review_path),
        "count": len(records),
        "ids": [record["synthetic_id"] for record in records],
    }
    manifest["release"] = {
        "status": status,
        "manual_review_required": True,
        "selected": len(records),
        **counts,
    }
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(manifest_path)
    return manifest["release"]


def validate_plan_enumeration(
    output_dir: Path,
    *,
    source_catalog: SchemaCatalog,
    semantic_catalog: SemanticCatalog,
    database_path: Path,
    blocked_plan_fingerprints: set[str],
    official_question_fingerprints: set[str],
    holdout_questions: dict[str, str],
) -> dict[str, Any]:
    manifest_path = output_dir / "manifest.json"
    records_path = output_dir / "records.jsonl"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("version") != ENUMERATOR_VERSION:
        raise ValueError("unexpected plan enumeration version")
    if manifest.get("contract") != "query-plan-v1":
        raise ValueError("unexpected plan enumeration contract")
    _validate_path_summary(records_path, manifest.get("records"), "records")
    review_path = output_dir / "review-sample.jsonl"
    _validate_path_summary(review_path, manifest.get("review_sample"), "review sample")
    checks = manifest.get("checks")
    if not isinstance(checks, dict):
        raise ValueError("enumeration manifest checks must be an object")
    if checks.get("blocked_plan_fingerprint_count") != len(blocked_plan_fingerprints):
        raise ValueError("blocked plan fingerprint count mismatch")
    if checks.get("blocked_plan_fingerprints_sha256") != _fingerprint_set_sha256(
        blocked_plan_fingerprints
    ):
        raise ValueError("blocked plan fingerprint set mismatch")

    records = [
        json.loads(line)
        for line in records_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(records) != manifest.get("count"):
        raise ValueError("plan enumeration record count mismatch")
    compiler = QueryPlanCompiler(semantic_catalog)
    verifier = SqlVerifier(source_catalog, database_path=database_path)
    seen_ids: set[str] = set()
    seen_plans: set[str] = set()
    seen_questions: set[str] = set()
    template_counts: Counter[str] = Counter()
    maximum_holdout_similarity = 0.0
    for record in records:
        identifier = record.get("synthetic_id")
        if not isinstance(identifier, str) or not identifier:
            raise ValueError("enumeration record requires synthetic_id")
        if identifier in seen_ids:
            raise ValueError(f"duplicate enumeration id: {identifier}")
        seen_ids.add(identifier)
        if record.get("source") != "plan_enumerated":
            raise ValueError(f"unexpected enumeration source: {identifier}")
        template_id = record.get("template_id")
        if template_id not in ENUM_TEMPLATE_IDS:
            raise ValueError(f"unexpected enumeration template: {template_id}")
        template_counts[template_id] += 1
        plan = QueryPlan.model_validate(record.get("plan"))
        plan_sha = query_plan_fingerprint(plan)
        fingerprints = record.get("fingerprints")
        if not isinstance(fingerprints, dict):
            raise ValueError(f"missing fingerprints: {identifier}")
        if fingerprints.get("plan_sha256") != plan_sha:
            raise ValueError(f"plan fingerprint mismatch: {identifier}")
        if plan_sha in blocked_plan_fingerprints:
            raise ValueError(f"blocked plan leaked into enumeration: {identifier}")
        if plan_sha in seen_plans:
            raise ValueError(f"duplicate plan fingerprint: {identifier}")
        seen_plans.add(plan_sha)
        question = record.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"missing enumeration question: {identifier}")
        question_sha = question_fingerprint(question)
        if fingerprints.get("question_sha256") != question_sha:
            raise ValueError(f"question fingerprint mismatch: {identifier}")
        if question_sha in official_question_fingerprints:
            raise ValueError(f"official question leaked into enumeration: {identifier}")
        if question_sha in seen_questions:
            raise ValueError(f"duplicate enumeration question: {identifier}")
        seen_questions.add(question_sha)
        similarity, closest_id = closest_question(question, holdout_questions)
        guard = record.get("holdout_guard")
        if not isinstance(guard, dict):
            raise ValueError(f"missing holdout guard: {identifier}")
        threshold = float(guard.get("threshold", 0.0))
        if similarity >= threshold:
            raise ValueError(f"holdout-near question leaked: {identifier}")
        if guard.get("closest_id") != closest_id:
            raise ValueError(f"holdout closest id mismatch: {identifier}")
        maximum_holdout_similarity = max(maximum_holdout_similarity, similarity)
        sql = compiler.compile(plan)
        if record.get("sql") != sql:
            raise ValueError(f"compiled SQL mismatch: {identifier}")
        if fingerprints.get("sql_sha256") != hashlib.sha256(sql.encode("utf-8")).hexdigest():
            raise ValueError(f"SQL fingerprint mismatch: {identifier}")
        validation = verifier.validate(sql, execute=True)
        if not validation.valid or validation.execution_ok is not True:
            raise ValueError(f"enumerated SQL failed validation: {identifier}")
        result_rows = verifier.execute_rows(sql)
        if not result_rows:
            raise ValueError(f"enumerated SQL returned no rows: {identifier}")
        recorded_validation = record.get("validation")
        if not isinstance(recorded_validation, dict):
            raise ValueError(f"missing validation audit: {identifier}")
        if recorded_validation.get("result_row_count") != len(result_rows):
            raise ValueError(f"result row count mismatch: {identifier}")

    if dict(sorted(template_counts.items())) != manifest.get("template_counts"):
        raise ValueError("enumeration template counts mismatch")
    if not math.isclose(
        maximum_holdout_similarity,
        float(checks.get("max_holdout_similarity", -1.0)),
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError("maximum holdout similarity mismatch")
    return manifest


def _load_rows(catalog: SchemaCatalog, database_path: Path) -> dict[str, list[dict[str, Any]]]:
    connection = sqlite3.connect(database_path.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    try:
        result: dict[str, list[dict[str, Any]]] = {}
        for table in catalog.tables:
            escaped = table.name.replace('"', '""')
            rows = connection.execute(f'SELECT * FROM "{escaped}"').fetchall()
            result[table.name] = [dict(row) for row in rows]
        return result
    finally:
        connection.close()


def _template_quotas(count: int) -> dict[str, int]:
    base, remainder = divmod(count, len(ENUM_TEMPLATE_IDS))
    return {
        template_id: base + int(index < remainder)
        for index, template_id in enumerate(ENUM_TEMPLATE_IDS)
    }


def _select_review_records(
    records: list[dict[str, Any]], review_count: int
) -> list[dict[str, Any]]:
    if review_count == 0:
        return []
    by_template: dict[str, list[dict[str, Any]]] = {
        template_id: [] for template_id in ENUM_TEMPLATE_IDS
    }
    for record in records:
        by_template[str(record["template_id"])].append(record)
    selected: list[dict[str, Any]] = []
    cursors = Counter[str]()
    while len(selected) < review_count:
        progressed = False
        for template_id in ENUM_TEMPLATE_IDS:
            cursor = cursors[template_id]
            candidates = by_template[template_id]
            if cursor >= len(candidates):
                continue
            record = candidates[cursor]
            cursors[template_id] += 1
            selected.append(
                {
                    "synthetic_id": record["synthetic_id"],
                    "template_id": template_id,
                    "question": record["question"],
                    "sql": record["sql"],
                    "plan": record["plan"],
                    "automated_validation": record["validation"],
                    "review_status": "pending_human",
                    "reviewer": "",
                    "checks": {
                        "semantic_alignment": None,
                        "literal_preservation": None,
                        "projection_complete": None,
                        "aggregation_correct": None,
                        "join_correct": None,
                    },
                    "notes": "",
                }
            )
            progressed = True
            if len(selected) == review_count:
                break
        if not progressed:
            raise ValueError("not enough records for requested review sample")
    return selected


def _table_by_name(catalog: SemanticCatalog, name: str) -> SemanticTable:
    for table in catalog.tables:
        if table.name == name:
            return table
    raise ValueError(f"semantic table not found: {name}")


def _edge_description(edge: Any, catalog: SemanticCatalog) -> str:
    columns = catalog.column_map
    return f"{columns[edge.left_column_id].name}={columns[edge.right_column_id].name}"


def _column_names(columns: Iterable[SemanticColumn]) -> str:
    return "、".join(column.name for column in columns)


def _display(value: Any) -> str:
    if isinstance(value, str):
        return f"“{value}”"
    if _is_number(value):
        return _format_number(value)
    return str(value)


def _format_number(value: int | float) -> str:
    return str(value) if isinstance(value, int) else format(value, ".12g")


def _comparison_threshold(value: Any, operator: str) -> int | float:
    if not _is_number(value):
        raise ValueError("numeric comparison requires a number")
    if operator in {"gte", "lte"}:
        return value
    delta: int | float = 1 if isinstance(value, int) else max(abs(value) * 0.05, 0.1)
    return value - delta if operator == "gt" else value + delta


def _text_fragment(value: Any) -> str | None:
    text = str(value).strip()
    if len(text) < 2:
        return None
    alphanumeric = "".join(character for character in text if character.isalnum())
    if len(alphanumeric) < 2:
        return None
    return alphanumeric[: min(4, len(alphanumeric))]


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _fingerprint_set_sha256(fingerprints: set[str]) -> str:
    payload = "\n".join(sorted(fingerprints)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _validate_path_summary(path: Path, summary: Any, label: str) -> None:
    if not isinstance(summary, dict):
        raise ValueError(f"{label} summary must be an object")
    actual = _path_summary(path)
    for key in ("bytes", "sha256"):
        if summary.get(key) != actual[key]:
            raise ValueError(f"{label} {key} mismatch")


def _path_summary(path: Path) -> dict[str, Any]:
    payload = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
