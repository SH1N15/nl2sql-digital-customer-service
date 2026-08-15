from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Protocol

from sqlglot import exp

from nl2sql.generation.backend import ModelBackend
from nl2sql.generation.prompts import PromptBuilder
from nl2sql.models import SchemaCatalog, ValidationExample
from nl2sql.query_plan_conversion import GoldSqlToQueryPlanConverter
from nl2sql.semantic import build_semantic_catalog
from nl2sql.training import write_sft_records
from nl2sql.verification.sql import SqlVerifier

GENERATOR_VERSION = "synthetic-ast-v1"
TEMPLATE_IDS = (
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

TABLE_LABELS = {
    "air_conditioner": "空调",
    "desktop_computer": "台式电脑",
    "digital_camera": "数码相机",
    "electric_vehicle": "电动车",
    "headphones": "耳机",
    "laptop": "笔记本电脑",
    "computer_join_main": "笔记本商品",
    "computer_join_config": "笔记本配置",
    "computer_join_price": "笔记本价格记录",
}
JOIN_TABLES = {
    "computer_join_main",
    "computer_join_config",
    "computer_join_price",
}
IDENTIFIER_COLUMN_NAMES = (
    "品牌",
    "系列",
    "型号",
    "商品编码",
    "品牌名称",
    "系列名称",
    "型号名称",
    "SKU_ID",
)
_PUNCTUATION = re.compile(r"[\s\W_]+", re.UNICODE)
_ASCII_FRAGMENT = re.compile(r"[a-zA-Z0-9]{2,}")


class Paraphraser(Protocol):
    @property
    def identity(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    def paraphrase(
        self,
        *,
        canonical_question: str,
        sql: str,
        intent: dict[str, Any],
        literals: list[object],
    ) -> ParaphraseResult: ...


@dataclass(frozen=True)
class ParaphraseResult:
    question: str
    provider: str
    model: str
    prompt_sha256: str | None
    response_sha256: str


@dataclass(frozen=True)
class Candidate:
    template_id: str
    canonical_question: str
    expression: exp.Query
    tables: list[str]
    columns: list[str]
    tags: list[str]
    literals: list[object]
    intent: dict[str, Any]


@dataclass(frozen=True)
class GenerationSummary:
    records: list[dict[str, Any]]
    attempts: int
    rejected: dict[str, int]


class DeterministicParaphraser:
    @property
    def identity(self) -> str:
        return "local-template"

    @property
    def model_name(self) -> str:
        return GENERATOR_VERSION

    def paraphrase(
        self,
        *,
        canonical_question: str,
        sql: str,
        intent: dict[str, Any],
        literals: list[object],
    ) -> ParaphraseResult:
        del sql, intent, literals
        return ParaphraseResult(
            question=canonical_question.strip(),
            provider=self.identity,
            model=self.model_name,
            prompt_sha256=None,
            response_sha256=_sha256_text(canonical_question.strip()),
        )


class BackendParaphraser:
    """Use a configured backend only to rewrite a verified structured intent."""

    def __init__(self, backend: ModelBackend) -> None:
        self._backend = backend

    @property
    def identity(self) -> str:
        return self._backend.identity

    @property
    def model_name(self) -> str:
        return self._backend.model_name

    def paraphrase(
        self,
        *,
        canonical_question: str,
        sql: str,
        intent: dict[str, Any],
        literals: list[object],
    ) -> ParaphraseResult:
        instructions = (
            "你只负责把已验证的结构化查询意图改写成一条自然、口语化的中文问题。"
            "不得增加、删除或改变表、字段、条件、数值、枚举、聚合、排序和数量限制。"
            "只输出问题本身，不要输出 SQL、Markdown、解释或引号。"
        )
        payload = {
            "canonical_question": canonical_question,
            "intent": intent,
            "verified_sql": sql,
        }
        prompt = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        response = self._backend.generate(instructions=instructions, prompt=prompt)
        question = _clean_teacher_question(response.text)
        _validate_question_literals(question, literals)
        return ParaphraseResult(
            question=question,
            provider=self.identity,
            model=self.model_name,
            prompt_sha256=_sha256_text(instructions + "\n" + prompt),
            response_sha256=_sha256_text(response.text),
        )


class SyntheticSampler:
    def __init__(
        self,
        *,
        catalog: SchemaCatalog,
        database_path: Path,
        verifier: SqlVerifier,
        official_questions: list[str],
        holdout_questions: dict[str, str],
        seed: int,
        max_holdout_similarity: float = 0.86,
        max_synthetic_similarity: float = 0.97,
        paraphraser: Paraphraser | None = None,
        blocked_plan_fingerprints: set[str] | None = None,
    ) -> None:
        self.catalog = catalog
        self.database_path = database_path
        self.verifier = verifier
        self.seed = seed
        self.max_holdout_similarity = max_holdout_similarity
        self.max_synthetic_similarity = max_synthetic_similarity
        self.paraphraser = paraphraser or DeterministicParaphraser()
        self.blocked_plan_fingerprints = blocked_plan_fingerprints or set()
        self._plan_converter = (
            GoldSqlToQueryPlanConverter(build_semantic_catalog(catalog))
            if self.blocked_plan_fingerprints
            else None
        )
        self._rng = random.Random(seed)
        self._rows = _load_rows(catalog, database_path)
        self._official_question_fingerprints = {
            question_fingerprint(question) for question in official_questions
        }
        self._holdout_questions = holdout_questions
        self._single_tables = [
            table.name for table in catalog.tables if table.name not in JOIN_TABLES
        ]
        if not self._single_tables:
            raise ValueError("synthetic generation requires at least one single table")
        missing_join_tables = JOIN_TABLES - set(catalog.table_map)
        if missing_join_tables:
            raise ValueError(
                "synthetic generation requires join tables: "
                + ", ".join(sorted(missing_join_tables))
            )

    def generate(self, count: int) -> GenerationSummary:
        if count < len(TEMPLATE_IDS):
            raise ValueError(f"count must be at least {len(TEMPLATE_IDS)}")
        quotas = _template_quotas(count)
        accepted_by_template: Counter[str] = Counter()
        seen_questions: set[str] = set()
        seen_sql: set[str] = set()
        seen_structures: set[str] = set()
        accepted_questions: list[str] = []
        accepted_question_ngrams: list[set[str]] = []
        question_ngram_index: dict[str, set[int]] = defaultdict(set)
        records: list[dict[str, Any]] = []
        rejected: Counter[str] = Counter()
        attempts = 0
        max_attempts = count * 500

        while len(records) < count and attempts < max_attempts:
            template_id = next(
                template
                for template in TEMPLATE_IDS
                if accepted_by_template[template] < quotas[template]
            )
            attempts += 1
            try:
                candidate = self._sample(template_id)
            except (LookupError, ValueError):
                rejected["sampling"] += 1
                continue

            sql = candidate.expression.sql(dialect="sqlite", pretty=False)
            validation = self.verifier.validate(sql, execute=True)
            if not validation.valid or validation.execution_ok is not True:
                rejected["sql_validation"] += 1
                continue
            normalized_sql = validation.normalized_sql or sql
            sql_sha = _sha256_text(normalized_sql)
            structure_sha = _sha256_json(candidate.intent)
            if sql_sha in seen_sql:
                rejected["duplicate_sql"] += 1
                continue
            if structure_sha in seen_structures:
                rejected["duplicate_structure"] += 1
                continue
            if self.blocked_plan_fingerprints:
                assert self._plan_converter is not None
                plan = self._plan_converter.convert(normalized_sql)
                plan_sha = _sha256_json(
                    plan.model_dump(mode="json", exclude_defaults=True, exclude_none=True)
                )
                if plan_sha in self.blocked_plan_fingerprints:
                    rejected["blocked_plan"] += 1
                    continue

            paraphrase = self.paraphraser.paraphrase(
                canonical_question=candidate.canonical_question,
                sql=normalized_sql,
                intent=candidate.intent,
                literals=candidate.literals,
            )
            question = paraphrase.question.strip()
            _validate_question_literals(question, candidate.literals)
            question_sha = question_fingerprint(question)
            if question_sha in self._official_question_fingerprints:
                rejected["official_question_exact"] += 1
                continue
            if question_sha in seen_questions:
                rejected["duplicate_question"] += 1
                continue

            holdout_similarity, holdout_id = closest_question(question, self._holdout_questions)
            if holdout_similarity >= self.max_holdout_similarity:
                rejected["holdout_near_duplicate"] += 1
                continue
            normalized_question = normalize_question(question)
            question_ngrams = _character_ngrams(normalized_question)
            candidate_indexes: set[int] = set()
            for ngram in question_ngrams:
                candidate_indexes.update(question_ngram_index.get(ngram, set()))
            minimum_overlap = math.ceil(len(question_ngrams) / 3)
            plausible_indexes = [
                index
                for index in candidate_indexes
                if len(question_ngrams & accepted_question_ngrams[index]) >= minimum_overlap
            ]
            synthetic_similarity = max(
                (
                    _dedup_question_similarity(question, accepted_questions[index])
                    for index in plausible_indexes
                ),
                default=0.0,
            )
            if synthetic_similarity >= self.max_synthetic_similarity:
                rejected["synthetic_near_duplicate"] += 1
                continue

            result_rows = self.verifier.execute_rows(normalized_sql)
            synthetic_id = f"syn-{self.seed}-{len(records):04d}"
            record = {
                "synthetic_id": synthetic_id,
                "seed": self.seed,
                "generator_version": GENERATOR_VERSION,
                "template_id": candidate.template_id,
                "question": question,
                "canonical_question": candidate.canonical_question,
                "sql": normalized_sql,
                "tables": candidate.tables,
                "columns": candidate.columns,
                "structure_tags": candidate.tags,
                "literals": candidate.literals,
                "intent": candidate.intent,
                "fingerprints": {
                    "question_sha256": question_sha,
                    "sql_sha256": sql_sha,
                    "structure_sha256": structure_sha,
                },
                "paraphrase": {
                    "provider": paraphrase.provider,
                    "model": paraphrase.model,
                    "prompt_sha256": paraphrase.prompt_sha256,
                    "response_sha256": paraphrase.response_sha256,
                },
                "validation": {
                    "parse_ok": validation.parse_ok,
                    "readonly": validation.readonly,
                    "identifiers_ok": validation.identifiers_ok,
                    "execution_ok": validation.execution_ok,
                    "warnings": validation.warnings,
                    "result_row_count": len(result_rows),
                    "empty_result": not result_rows,
                },
                "holdout_guard": {
                    "closest_id": holdout_id,
                    "max_similarity": holdout_similarity,
                    "threshold": self.max_holdout_similarity,
                },
            }
            records.append(record)
            accepted_by_template[template_id] += 1
            seen_questions.add(question_sha)
            seen_sql.add(sql_sha)
            seen_structures.add(structure_sha)
            accepted_questions.append(question)
            accepted_question_ngrams.append(question_ngrams)
            question_index = len(accepted_questions) - 1
            for ngram in question_ngrams:
                question_ngram_index[ngram].add(question_index)

        if len(records) != count:
            raise RuntimeError(
                f"Generated {len(records)}/{count} records after {attempts} attempts; "
                f"rejections={dict(rejected)}"
            )
        return GenerationSummary(
            records=records,
            attempts=attempts,
            rejected=dict(sorted(rejected.items())),
        )

    def _sample(self, template_id: str) -> Candidate:
        sampler = {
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
        }[template_id]
        return sampler()

    def _text_equality(self) -> Candidate:
        table = self._rng.choice(self._single_tables)
        predicate = self._rng.choice(self._text_columns(table))
        value = self._rng.choice(self._values(table, predicate))
        projections = self._projection_columns(table, exclude={predicate})
        condition = exp.EQ(this=_column(predicate), expression=_literal(value))
        expression = _select(table, projections).where(condition)
        question = (
            f"查询{_table_label(table)}中{predicate}为{_display_value(value)}的"
            f"{_display_columns(projections)}。"
        )
        return self._candidate(
            "text_equality",
            question,
            expression,
            [table],
            projections + [predicate],
            ["single_table", "filter", "equality"],
            [value],
            projections=projections,
            predicates=[_predicate(table, predicate, "=")],
        )

    def _numeric_comparison(self) -> Candidate:
        table = self._rng.choice(self._single_tables)
        predicate = self._rng.choice(self._numeric_columns(table))
        actual = self._rng.choice(self._numeric_values(table, predicate))
        operator = self._rng.choice([">=", ">", "<=", "<"])
        threshold = _comparison_threshold(actual, operator)
        projections = self._projection_columns(table, exclude={predicate}) + [predicate]
        condition = _comparison(_column(predicate), operator, threshold)
        expression = _select(table, projections).where(condition)
        wording = {">=": "不低于", ">": "高于", "<=": "不超过", "<": "低于"}[operator]
        question = (
            f"列出{_table_label(table)}中{predicate}{wording}{_display_value(threshold)}的"
            f"{_display_columns(projections)}。"
        )
        return self._candidate(
            "numeric_comparison",
            question,
            expression,
            [table],
            projections,
            ["single_table", "filter", "numeric_range"],
            [threshold],
            projections=projections,
            predicates=[_predicate(table, predicate, operator)],
        )

    def _numeric_between(self) -> Candidate:
        table = self._rng.choice(self._single_tables)
        predicate = self._rng.choice(self._numeric_columns(table, minimum_unique=2))
        low, high = sorted(self._rng.sample(self._numeric_values(table, predicate), 2))
        if low == high:
            raise ValueError("between bounds must differ")
        projections = self._projection_columns(table, exclude={predicate}) + [predicate]
        condition = exp.Between(this=_column(predicate), low=_literal(low), high=_literal(high))
        expression = _select(table, projections).where(condition)
        question = (
            f"找出{_table_label(table)}中{predicate}在{_display_value(low)}到"
            f"{_display_value(high)}之间的{_display_columns(projections)}。"
        )
        return self._candidate(
            "numeric_between",
            question,
            expression,
            [table],
            projections,
            ["single_table", "filter", "between"],
            [low, high],
            projections=projections,
            predicates=[_predicate(table, predicate, "BETWEEN")],
        )

    def _multi_condition(self) -> Candidate:
        table = self._rng.choice(self._single_tables)
        row = self._rng.choice(self._rows[table])
        text_columns = [
            column
            for column in self._text_columns(table)
            if isinstance(row.get(column), str) and 1 < len(row[column]) <= 30
        ]
        numeric_columns = [
            column
            for column in self._numeric_columns(table)
            if isinstance(row.get(column), (int, float))
        ]
        if not text_columns or not numeric_columns:
            raise LookupError("row lacks mixed predicate values")
        text_column = self._rng.choice(text_columns)
        numeric_column = self._rng.choice(numeric_columns)
        text_value = row[text_column]
        numeric_value = row[numeric_column]
        operator = self._rng.choice([">=", "<="])
        projections = self._projection_columns(table, exclude={text_column, numeric_column}) + [
            numeric_column
        ]
        condition = exp.and_(
            exp.EQ(this=_column(text_column), expression=_literal(text_value)),
            _comparison(_column(numeric_column), operator, numeric_value),
        )
        expression = _select(table, projections).where(condition)
        wording = "不低于" if operator == ">=" else "不超过"
        question = (
            f"查询{_table_label(table)}里{text_column}为{_display_value(text_value)}，并且"
            f"{numeric_column}{wording}{_display_value(numeric_value)}的"
            f"{_display_columns(projections)}。"
        )
        return self._candidate(
            "multi_condition",
            question,
            expression,
            [table],
            projections + [text_column],
            ["single_table", "filter", "and", "mixed_types"],
            [text_value, numeric_value],
            projections=projections,
            predicates=[
                _predicate(table, text_column, "="),
                _predicate(table, numeric_column, operator),
            ],
        )

    def _text_in(self) -> Candidate:
        table = self._rng.choice(self._single_tables)
        predicate = self._rng.choice(self._text_columns(table, minimum_unique=2))
        values = self._rng.sample(self._values(table, predicate), 2)
        projections = self._projection_columns(table, exclude={predicate})
        condition = exp.In(
            this=_column(predicate), expressions=[_literal(value) for value in values]
        )
        expression = _select(table, projections).where(condition)
        question = (
            f"列出{_table_label(table)}中{predicate}属于"
            f"{_display_value(values[0])}或{_display_value(values[1])}的"
            f"{_display_columns(projections)}。"
        )
        return self._candidate(
            "text_in",
            question,
            expression,
            [table],
            projections + [predicate],
            ["single_table", "filter", "in", "or_equivalent"],
            values,
            projections=projections,
            predicates=[_predicate(table, predicate, "IN")],
        )

    def _text_like(self) -> Candidate:
        table = self._rng.choice(self._single_tables)
        predicate = self._rng.choice(self._text_columns(table))
        value = self._rng.choice(self._values(table, predicate))
        fragment = _text_fragment(value)
        projections = self._projection_columns(table, exclude={predicate})
        condition = exp.Like(this=_column(predicate), expression=_literal(f"%{fragment}%"))
        expression = _select(table, projections).where(condition)
        question = (
            f"查找{_table_label(table)}中{predicate}包含{_display_value(fragment)}的"
            f"{_display_columns(projections)}。"
        )
        return self._candidate(
            "text_like",
            question,
            expression,
            [table],
            projections + [predicate],
            ["single_table", "filter", "like", "containment"],
            [fragment],
            projections=projections,
            predicates=[_predicate(table, predicate, "LIKE")],
        )

    def _order_limit(self) -> Candidate:
        table = self._rng.choice(self._single_tables)
        order_column = self._rng.choice(self._numeric_columns(table))
        projections = self._projection_columns(table, exclude={order_column}) + [order_column]
        descending = self._rng.choice([True, False])
        limit = self._rng.choice([3, 5])
        expression = (
            _select(table, projections)
            .order_by(
                exp.Ordered(
                    this=_column(order_column),
                    desc=descending,
                    nulls_first=not descending,
                )
            )
            .limit(limit)
        )
        direction = "从高到低" if descending else "从低到高"
        question = (
            f"把{_table_label(table)}按{order_column}{direction}排列，列出前{limit}条的"
            f"{_display_columns(projections)}。"
        )
        return self._candidate(
            "order_limit",
            question,
            expression,
            [table],
            projections,
            ["single_table", "order_by", "limit"],
            [limit],
            projections=projections,
            order_by=[f"{table}.{order_column}:{'DESC' if descending else 'ASC'}"],
            limit=limit,
        )

    def _scalar_aggregate(self) -> Candidate:
        table = self._rng.choice(self._single_tables)
        aggregate = self._rng.choice(["AVG", "MAX", "MIN", "SUM", "COUNT"])
        if aggregate == "COUNT":
            expression = exp.Select().select(exp.Count(this=exp.Star())).from_(_table(table))
            columns: list[str] = []
            question = f"{_table_label(table)}一共有多少条记录？"
        else:
            column = self._rng.choice(self._numeric_columns(table))
            function = {
                "AVG": exp.Avg,
                "MAX": exp.Max,
                "MIN": exp.Min,
                "SUM": exp.Sum,
            }[aggregate]
            expression = exp.Select().select(function(this=_column(column))).from_(_table(table))
            columns = [column]
            wording = {"AVG": "平均值", "MAX": "最大值", "MIN": "最小值", "SUM": "总和"}[aggregate]
            question = f"计算{_table_label(table)}的{column}{wording}。"
        return self._candidate(
            "scalar_aggregate",
            question,
            expression,
            [table],
            columns,
            ["single_table", "aggregate", aggregate.lower()],
            [],
            projections=[aggregate + "(*)" if aggregate == "COUNT" else aggregate],
            aggregate=aggregate,
        )

    def _group_count(self) -> Candidate:
        table = self._rng.choice(self._single_tables)
        group_column = self._rng.choice(self._text_columns(table))
        count_expression = exp.Count(this=exp.Star())
        expression = (
            exp.Select()
            .select(_column(group_column), count_expression)
            .from_(_table(table))
            .group_by(_column(group_column))
        )
        question = f"按{group_column}分组统计{_table_label(table)}的记录数量。"
        return self._candidate(
            "group_count",
            question,
            expression,
            [table],
            [group_column],
            ["single_table", "aggregate", "count", "group_by"],
            [],
            projections=[group_column, "COUNT(*)"],
            group_by=[f"{table}.{group_column}"],
            aggregate="COUNT",
        )

    def _group_having(self) -> Candidate:
        table = self._rng.choice(self._single_tables)
        candidates: list[tuple[str, int]] = []
        for column in self._text_columns(table):
            counts = Counter(row[column] for row in self._rows[table] if row[column] is not None)
            if counts and max(counts.values()) >= 2:
                candidates.append((column, max(counts.values())))
        if not candidates:
            raise LookupError("no repeated grouping values")
        group_column, maximum = self._rng.choice(candidates)
        threshold = self._rng.randint(2, maximum)
        count_expression = exp.Count(this=exp.Star())
        expression = (
            exp.Select()
            .select(_column(group_column), count_expression)
            .from_(_table(table))
            .group_by(_column(group_column))
            .having(exp.GTE(this=exp.Count(this=exp.Star()), expression=_literal(threshold)))
        )
        question = (
            f"按{group_column}统计{_table_label(table)}数量，只保留数量不少于{threshold}的分组。"
        )
        return self._candidate(
            "group_having",
            question,
            expression,
            [table],
            [group_column],
            ["single_table", "aggregate", "count", "group_by", "having"],
            [threshold],
            projections=[group_column, "COUNT(*)"],
            predicates=[_predicate(table, "COUNT(*)", ">=")],
            group_by=[f"{table}.{group_column}"],
            aggregate="COUNT",
        )

    def _two_table_join(self) -> Candidate:
        main_table = "computer_join_main"
        config_table = "computer_join_config"
        config_column = self._rng.choice(
            self._numeric_columns(config_table, excluded={"配置失效日期"})
        )
        actual = self._rng.choice(self._numeric_values(config_table, config_column))
        operator = self._rng.choice([">=", "<="])

        projections = [
            ("m", "品牌名称"),
            ("m", "型号名称"),
            ("c", config_column),
        ]
        expression = (
            exp.Select()
            .select(*[_column(column, alias) for alias, column in projections])
            .from_(_table(main_table, "m"))
            .join(
                _table(config_table, "c"),
                on=exp.EQ(
                    this=_column("SKU_ID", "m"),
                    expression=_column("SKU_ID", "c"),
                ),
            )
            .where(_comparison(_column(config_column, "c"), operator, actual))
        )
        wording = "不低于" if operator == ">=" else "不超过"
        question = (
            f"列出{config_column}{wording}{_display_value(actual)}的笔记本品牌名称、型号名称和"
            f"{config_column}。"
        )
        columns = [
            f"{main_table}.品牌名称",
            f"{main_table}.型号名称",
            f"{config_table}.{config_column}",
            f"{main_table}.SKU_ID",
            f"{config_table}.SKU_ID",
        ]
        return self._candidate(
            "two_table_join",
            question,
            expression,
            [main_table, config_table],
            columns,
            ["join", "two_table", "filter", "numeric_range"],
            [actual],
            projections=columns[:3],
            predicates=[_predicate(config_table, config_column, operator)],
            joins=[f"{main_table}.SKU_ID={config_table}.SKU_ID"],
        )

    def _three_table_join_aggregate(self) -> Candidate:
        main_table = "computer_join_main"
        config_table = "computer_join_config"
        price_table = "computer_join_price"
        price_skus = {
            row["SKU_ID"] for row in self._rows[price_table] if isinstance(row.get("SKU_ID"), str)
        }
        joined_config_rows = [
            row for row in self._rows[config_table] if row.get("SKU_ID") in price_skus
        ]
        config_columns = [
            column
            for column in self._numeric_columns(config_table, excluded={"配置失效日期"})
            if any(isinstance(row.get(column), (int, float)) for row in joined_config_rows)
        ]
        if not config_columns:
            raise LookupError("three-table join has no numeric value on a shared SKU")
        config_column = self._rng.choice(config_columns)
        actual = self._rng.choice(
            [
                row[config_column]
                for row in joined_config_rows
                if isinstance(row.get(config_column), (int, float))
            ]
        )
        price_column = self._rng.choice(
            [
                "官方指导价",
                "吊牌价",
                "日常销售价",
                "活动销售价",
                "券后价",
                "成交均价",
                "最低成交价",
                "最高成交价",
            ]
        )
        operator = self._rng.choice([">=", "<="])
        brand = _column("品牌名称", "m")
        expression = (
            exp.Select()
            .select(brand, exp.Avg(this=_column(price_column, "p")))
            .from_(_table(main_table, "m"))
            .join(
                _table(config_table, "c"),
                on=exp.EQ(
                    this=_column("SKU_ID", "m"),
                    expression=_column("SKU_ID", "c"),
                ),
            )
            .join(
                _table(price_table, "p"),
                on=exp.EQ(
                    this=_column("SKU_ID", "m"),
                    expression=_column("SKU_ID", "p"),
                ),
            )
            .where(_comparison(_column(config_column, "c"), operator, actual))
            .group_by(_column("品牌名称", "m"))
        )
        wording = "不低于" if operator == ">=" else "不超过"
        question = f"按品牌统计{config_column}{wording}{_display_value(actual)}的笔记本平均{price_column}。"
        columns = [
            f"{main_table}.品牌名称",
            f"{config_table}.{config_column}",
            f"{price_table}.{price_column}",
            f"{main_table}.SKU_ID",
            f"{config_table}.SKU_ID",
            f"{price_table}.SKU_ID",
        ]
        return self._candidate(
            "three_table_join_aggregate",
            question,
            expression,
            [main_table, config_table, price_table],
            columns,
            ["join", "three_table", "filter", "aggregate", "group_by"],
            [actual],
            projections=[f"{main_table}.品牌名称", f"AVG({price_table}.{price_column})"],
            predicates=[_predicate(config_table, config_column, operator)],
            group_by=[f"{main_table}.品牌名称"],
            joins=[
                f"{main_table}.SKU_ID={config_table}.SKU_ID",
                f"{main_table}.SKU_ID={price_table}.SKU_ID",
            ],
            aggregate="AVG",
        )

    def _candidate(
        self,
        template_id: str,
        question: str,
        expression: exp.Query,
        tables: list[str],
        columns: list[str],
        tags: list[str],
        literals: list[object],
        **structure: Any,
    ) -> Candidate:
        intent = {
            "template_id": template_id,
            "tables": tables,
            **structure,
        }
        return Candidate(
            template_id=template_id,
            canonical_question=question,
            expression=expression,
            tables=tables,
            columns=sorted(set(columns)),
            tags=tags,
            literals=literals,
            intent=intent,
        )

    def _text_columns(
        self,
        table: str,
        *,
        minimum_unique: int = 1,
    ) -> list[str]:
        columns = []
        for column in self.catalog.table_map[table].columns:
            values = self._values(table, column.name)
            if (
                column.declared_type == "TEXT"
                and len(values) >= minimum_unique
                and any(isinstance(value, str) and 1 < len(value) <= 40 for value in values)
            ):
                columns.append(column.name)
        if not columns:
            raise LookupError(f"no text columns for {table}")
        return columns

    def _numeric_columns(
        self,
        table: str,
        *,
        minimum_unique: int = 1,
        excluded: set[str] | None = None,
    ) -> list[str]:
        excluded = excluded or set()
        columns = []
        for column in self.catalog.table_map[table].columns:
            if column.name in excluded or column.declared_type not in {"INTEGER", "REAL"}:
                continue
            if len(self._numeric_values(table, column.name)) >= minimum_unique:
                columns.append(column.name)
        if not columns:
            raise LookupError(f"no numeric columns for {table}")
        return columns

    def _values(self, table: str, column: str) -> list[Any]:
        values: list[Any] = []
        seen: set[tuple[type[Any], Any]] = set()
        for row in self._rows[table]:
            value = row[column]
            if value is None:
                continue
            key = (type(value), value)
            if key not in seen:
                values.append(value)
                seen.add(key)
        return values

    def _numeric_values(self, table: str, column: str) -> list[int | float]:
        return [
            value
            for value in self._values(table, column)
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        ]

    def _projection_columns(self, table: str, *, exclude: set[str]) -> list[str]:
        available = [
            name
            for name in IDENTIFIER_COLUMN_NAMES
            if name in {column.name for column in self.catalog.table_map[table].columns}
            and name not in exclude
        ]
        if not available:
            available = [
                column.name
                for column in self.catalog.table_map[table].columns
                if column.name not in exclude
            ]
        count = min(len(available), self._rng.choice([1, 2]))
        return self._rng.sample(available, count)


def write_synthetic_export(
    output_dir: Path,
    *,
    summary: GenerationSummary,
    prompt_builder: PromptBuilder,
    schema_path: Path,
    database_path: Path,
    split_manifest_path: Path,
    review_count: int,
    max_holdout_similarity: float,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    records = summary.records
    audit_summary = _write_jsonl(output_dir / "records.jsonl", records)
    examples = [
        ValidationExample(
            id=record["synthetic_id"],
            query=record["question"],
            sql=record["sql"],
            table=",".join(record["tables"]),
            type=0,
            used=0,
        )
        for record in records
    ]
    sft_summary = write_sft_records(output_dir / "train.jsonl", examples, prompt_builder)
    review_records = _review_records(records, review_count)
    review_summary = _write_jsonl(output_dir / "review-sample.jsonl", review_records)
    review_guide = (
        "# Synthetic pilot manual review\n\n"
        "Review every row in `review-sample.jsonl`. Set `review_status` to `pass` or "
        "`fail`, fill `reviewer` and `notes`, and check question/SQL semantic alignment, "
        "literal preservation, projection completeness, boolean precedence, aggregation "
        "and JOIN correctness. Training is blocked while any selected row is pending.\n"
    )
    (output_dir / "REVIEW.md").write_text(review_guide, encoding="utf-8", newline="\n")
    template_counts = Counter(record["template_id"] for record in records)
    manifest = {
        "generator_version": GENERATOR_VERSION,
        "seed": records[0]["seed"] if records else None,
        "count": len(records),
        "attempts": summary.attempts,
        "rejected": summary.rejected,
        "template_counts": dict(sorted(template_counts.items())),
        "prompt_version": prompt_builder.version,
        "paraphraser": {
            "provider": records[0]["paraphrase"]["provider"] if records else None,
            "model": records[0]["paraphrase"]["model"] if records else None,
        },
        "inputs": {
            "schema_sha256": _sha256_file(schema_path),
            "database_sha256": _sha256_file(database_path),
            "split_manifest_sha256": _sha256_file(split_manifest_path),
        },
        "checks": {
            "sql_parse_readonly_identifier_execution": "required",
            "question_sql_structure_duplicate_count": 0,
            "holdout_query_only_guard": True,
            "max_holdout_similarity": max_holdout_similarity,
            "empty_result_count": sum(
                bool(record["validation"]["empty_result"]) for record in records
            ),
        },
        "files": {
            "records": audit_summary,
            "train": sft_summary,
            "review_sample": review_summary,
            "review_guide_sha256": _sha256_file(output_dir / "REVIEW.md"),
        },
        "human_review": {
            "required": review_count,
            "selected": len(review_records),
            "passed": 0,
            "failed": 0,
            "pending": len(review_records),
            "status": "pending_human_review",
        },
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def rebuild_synthetic_sft(
    output_dir: Path,
    *,
    prompt_builder: PromptBuilder,
) -> dict[str, Any]:
    """Rebuild only SFT messages while preserving audited SQL and review files."""

    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = _read_jsonl(output_dir / "records.jsonl")
    if len(records) != int(manifest["count"]):
        raise ValueError("synthetic record count does not match manifest")
    examples = [
        ValidationExample(
            id=str(record["synthetic_id"]),
            query=str(record["question"]),
            sql=str(record["sql"]),
            table=",".join(str(table) for table in record["tables"]),
            type=0,
            used=0,
        )
        for record in records
    ]
    previous_prompt_version = manifest.get("prompt_version")
    sft_summary = write_sft_records(output_dir / "train.jsonl", examples, prompt_builder)
    manifest["prompt_version"] = prompt_builder.version
    manifest["prompt_rebuild"] = {
        "previous_prompt_version": previous_prompt_version,
        "record_source": "unchanged-audited-records-jsonl",
    }
    manifest["files"]["train"] = sft_summary
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return sft_summary


def validate_synthetic_export(
    output_dir: Path,
    *,
    catalog: SchemaCatalog,
    database_path: Path,
    official_examples: list[ValidationExample],
    split_manifest: dict[str, object],
) -> dict[str, int | float]:
    manifest = json.loads((output_dir / "manifest.json").read_text(encoding="utf-8"))
    _validate_file_hash(output_dir / "records.jsonl", manifest["files"]["records"])
    _validate_file_hash(output_dir / "train.jsonl", manifest["files"]["train"])
    _validate_file_hash(output_dir / "review-sample.jsonl", manifest["files"]["review_sample"])
    if _sha256_file(output_dir / "REVIEW.md") != manifest["files"]["review_guide_sha256"]:
        raise ValueError("review guide SHA256 does not match manifest")

    records = _read_jsonl(output_dir / "records.jsonl")
    if len(records) != manifest["count"]:
        raise ValueError("synthetic record count does not match manifest")
    verifier = SqlVerifier(catalog, database_path=database_path)
    holdout_ids = set(split_manifest["holdout_ids"])  # type: ignore[arg-type]
    holdout_questions = {
        example.id: example.query for example in official_examples if example.id in holdout_ids
    }
    if set(holdout_questions) != holdout_ids:
        raise ValueError("split manifest contains unknown holdout IDs")
    official_question_fingerprints = {
        question_fingerprint(example.query) for example in official_examples
    }
    ids: list[str] = []
    question_fingerprints: set[str] = set()
    sql_fingerprints: set[str] = set()
    structure_fingerprints: set[str] = set()
    maximum_holdout_similarity = 0.0
    for line_number, record in enumerate(records, start=1):
        identifier = str(record.get("synthetic_id", ""))
        question = str(record.get("question", "")).strip()
        sql = str(record.get("sql", "")).strip()
        if not identifier or not question or not sql:
            raise ValueError(f"invalid synthetic record at line {line_number}")
        validation = verifier.validate(sql, execute=True)
        if not validation.valid or validation.execution_ok is not True:
            raise ValueError(f"invalid synthetic SQL at line {line_number}")
        normalized_sql = validation.normalized_sql or sql
        expected_question_sha = question_fingerprint(question)
        expected_sql_sha = _sha256_text(normalized_sql)
        expected_structure_sha = _sha256_json(record["intent"])
        fingerprints = record["fingerprints"]
        if fingerprints != {
            "question_sha256": expected_question_sha,
            "sql_sha256": expected_sql_sha,
            "structure_sha256": expected_structure_sha,
        }:
            raise ValueError(f"fingerprint mismatch at line {line_number}")
        if expected_question_sha in official_question_fingerprints:
            raise ValueError(f"official question duplicate at line {line_number}")
        holdout_similarity, _ = closest_question(question, holdout_questions)
        maximum_holdout_similarity = max(maximum_holdout_similarity, holdout_similarity)
        threshold = float(manifest["checks"]["max_holdout_similarity"])
        if holdout_similarity >= threshold:
            raise ValueError(f"holdout near duplicate at line {line_number}")
        ids.append(identifier)
        question_fingerprints.add(expected_question_sha)
        sql_fingerprints.add(expected_sql_sha)
        structure_fingerprints.add(expected_structure_sha)

    if len(ids) != len(set(ids)):
        raise ValueError("duplicate synthetic IDs")
    for label, fingerprints in (
        ("question", question_fingerprints),
        ("SQL", sql_fingerprints),
        ("structure", structure_fingerprints),
    ):
        if len(fingerprints) != len(records):
            raise ValueError(f"duplicate synthetic {label} fingerprints")

    sft_records = _read_jsonl(output_dir / "train.jsonl")
    if [record["id"] for record in sft_records] != ids:
        raise ValueError("synthetic SFT IDs do not match audit records")
    for audit, sft in zip(records, sft_records, strict=True):
        messages = sft.get("messages")
        if not isinstance(messages, list) or len(messages) != 3:
            raise ValueError("invalid synthetic SFT message structure")
        if [message.get("role") for message in messages] != [
            "system",
            "user",
            "assistant",
        ]:
            raise ValueError("invalid synthetic SFT role order")
        if messages[-1].get("content") != audit["sql"]:
            raise ValueError("synthetic SFT SQL target does not match audit record")

    review_records = _read_jsonl(output_dir / "review-sample.jsonl")
    if len(review_records) != manifest["human_review"]["selected"]:
        raise ValueError("review sample count does not match manifest")
    review_counts = _validate_review_records(review_records)
    manifest_review = manifest["human_review"]
    for key in ("passed", "failed", "pending"):
        if review_counts[key] != manifest_review[key]:
            raise ValueError(f"review {key} count does not match manifest")
    return {
        "records": len(records),
        "sft_records": len(sft_records),
        "review_records": len(review_records),
        "review_pending": review_counts["pending"],
        "maximum_holdout_similarity": maximum_holdout_similarity,
    }


def finalize_synthetic_review(output_dir: Path) -> dict[str, int | str]:
    """Validate an edited review sample and refresh its manifest audit fields."""

    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    review_path = output_dir / "review-sample.jsonl"
    review_records = _read_jsonl(review_path)
    counts = _validate_review_records(review_records)
    manifest["files"]["review_sample"] = {
        "path": str(review_path),
        "count": len(review_records),
        "sha256": _sha256_file(review_path),
        "ids": [record["synthetic_id"] for record in review_records],
    }
    if counts["pending"]:
        status = "pending_human_review"
    elif counts["failed"]:
        status = "review_failed"
    else:
        status = "review_passed"
    manifest["human_review"] = {
        "required": manifest["human_review"]["required"],
        "selected": len(review_records),
        **counts,
        "status": status,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return {**counts, "status": status}


def normalize_question(question: str) -> str:
    return _PUNCTUATION.sub("", question.lower())


def question_fingerprint(question: str) -> str:
    return _sha256_text(normalize_question(question))


def question_similarity(left: str, right: str) -> float:
    left_normalized = normalize_question(left)
    right_normalized = normalize_question(right)
    if not left_normalized or not right_normalized:
        return 0.0
    left_ngrams = _character_ngrams(left_normalized)
    right_ngrams = _character_ngrams(right_normalized)
    union = left_ngrams | right_ngrams
    jaccard = len(left_ngrams & right_ngrams) / len(union) if union else 0.0
    sequence = SequenceMatcher(None, left_normalized, right_normalized).ratio()
    return max(jaccard, sequence)


def _dedup_question_similarity(left: str, right: str) -> float:
    """Skip expensive sequence matching for clearly different synthetic rows."""

    left_normalized = normalize_question(left)
    right_normalized = normalize_question(right)
    if not left_normalized or not right_normalized:
        return 0.0
    left_ngrams = _character_ngrams(left_normalized)
    right_ngrams = _character_ngrams(right_normalized)
    union = left_ngrams | right_ngrams
    jaccard = len(left_ngrams & right_ngrams) / len(union) if union else 0.0
    if jaccard < 0.5:
        return jaccard
    return max(jaccard, SequenceMatcher(None, left_normalized, right_normalized).ratio())


def closest_question(question: str, candidates: dict[str, str]) -> tuple[float, str | None]:
    best_similarity = 0.0
    best_id: str | None = None
    for identifier, candidate in candidates.items():
        similarity = question_similarity(question, candidate)
        if similarity > best_similarity:
            best_similarity = similarity
            best_id = identifier
    return best_similarity, best_id


def _template_quotas(count: int) -> dict[str, int]:
    base, remainder = divmod(count, len(TEMPLATE_IDS))
    return {template: base + int(index < remainder) for index, template in enumerate(TEMPLATE_IDS)}


def _identifier(value: str) -> exp.Identifier:
    return exp.Identifier(this=value, quoted=True)


def _table(name: str, alias: str | None = None) -> exp.Table:
    table_alias = exp.TableAlias(this=_identifier(alias)) if alias else None
    return exp.Table(this=_identifier(name), alias=table_alias)


def _column(name: str, table: str | None = None) -> exp.Column:
    return exp.Column(
        this=_identifier(name),
        table=_identifier(table) if table else None,
    )


def _select(table: str, projections: list[str]) -> exp.Select:
    return exp.Select().select(*[_column(column) for column in projections]).from_(_table(table))


def _literal(value: object) -> exp.Literal:
    if isinstance(value, str):
        return exp.Literal.string(value)
    if isinstance(value, bool):
        return exp.Literal.number(int(value))
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return exp.Literal.number(_format_number(value))
    raise TypeError(f"unsupported SQL literal: {value!r}")


def _comparison(column: exp.Column, operator: str, value: object) -> exp.Expression:
    expression_type = {">=": exp.GTE, ">": exp.GT, "<=": exp.LTE, "<": exp.LT}[operator]
    return expression_type(this=column, expression=_literal(value))


def _comparison_threshold(value: int | float, operator: str) -> int | float:
    if operator in {">=", "<="}:
        return value
    delta: int | float = 1 if isinstance(value, int) else max(abs(value) * 0.05, 0.1)
    return value - delta if operator == ">" else value + delta


def _format_number(value: int | float) -> str:
    if isinstance(value, int):
        return str(value)
    return format(value, ".12g")


def _display_value(value: object) -> str:
    if isinstance(value, str):
        return f"“{value}”"
    if isinstance(value, (int, float)):
        return _format_number(value)
    return str(value)


def _display_columns(columns: Iterable[str]) -> str:
    return "、".join(columns)


def _table_label(table: str) -> str:
    return TABLE_LABELS.get(table, table)


def _predicate(table: str, column: str, operator: str) -> dict[str, str]:
    return {"column": f"{table}.{column}", "operator": operator}


def _text_fragment(value: object) -> str:
    text = str(value).strip()
    ascii_match = _ASCII_FRAGMENT.search(text)
    if ascii_match:
        fragment = ascii_match.group(0)
        return fragment[: min(4, len(fragment))]
    if len(text) < 2:
        raise ValueError("text value is too short for LIKE")
    return text[: min(4, len(text))]


def _clean_teacher_question(text: str) -> str:
    question = text.strip().strip("`\"'“”")
    if "\n" in question:
        question = next((line.strip() for line in question.splitlines() if line.strip()), "")
    if not question or len(question) > 300:
        raise ValueError("teacher paraphrase has invalid length")
    if "SELECT " in question.upper() or "```" in question:
        raise ValueError("teacher paraphrase contains SQL or Markdown")
    return question


def _validate_question_literals(question: str, literals: list[object]) -> None:
    normalized = normalize_question(question)
    for literal in literals:
        literal_text = (
            _format_number(literal) if isinstance(literal, (int, float)) else str(literal)
        )
        rendered = normalize_question(literal_text)
        if rendered and rendered not in normalized:
            raise ValueError(f"question does not preserve literal {literal!r}")


def _character_ngrams(value: str) -> set[str]:
    if len(value) < 2:
        return {value}
    return {value[index : index + 2] for index in range(len(value) - 1)}


def _load_rows(
    catalog: SchemaCatalog,
    database_path: Path,
) -> dict[str, list[dict[str, Any]]]:
    uri = database_path.resolve().as_uri() + "?mode=ro"
    connection = sqlite3.connect(uri, uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only = ON")
    try:
        rows: dict[str, list[dict[str, Any]]] = {}
        for table in catalog.tables:
            quoted_table = table.name.replace('"', '""')
            result = connection.execute(f'SELECT * FROM "{quoted_table}"').fetchall()
            rows[table.name] = [dict(row) for row in result]
        return rows
    finally:
        connection.close()


def _review_records(records: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    if not 0 <= count <= len(records):
        raise ValueError("review_count must be between zero and the record count")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["template_id"]].append(record)
    selected: list[dict[str, Any]] = []
    while len(selected) < count:
        progress = False
        for template in TEMPLATE_IDS:
            if grouped[template] and len(selected) < count:
                source = grouped[template].pop(0)
                selected.append(
                    {
                        "synthetic_id": source["synthetic_id"],
                        "template_id": source["template_id"],
                        "question": source["question"],
                        "sql": source["sql"],
                        "intent": source["intent"],
                        "automated_validation": source["validation"],
                        "review_status": "pending_human",
                        "reviewer": None,
                        "checks": {
                            "semantic_alignment": None,
                            "literal_preservation": None,
                            "projection_complete": None,
                            "boolean_precedence": None,
                            "aggregation_correct": None,
                            "join_correct": None,
                        },
                        "notes": None,
                    }
                )
                progress = True
        if not progress:
            break
    return selected


def _validate_review_records(records: list[dict[str, Any]]) -> dict[str, int]:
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
            raise ValueError(f"review checks have invalid values at line {line_number}")
        if status == "pass":
            required_checks = {"semantic_alignment", "projection_complete"}
            template_id = record.get("template_id")
            if template_id in {
                "text_equality",
                "numeric_comparison",
                "numeric_between",
                "multi_condition",
                "text_in",
                "text_like",
                "two_table_join",
                "three_table_join_aggregate",
            }:
                required_checks.add("literal_preservation")
            if template_id == "multi_condition":
                required_checks.add("boolean_precedence")
            if template_id in {
                "scalar_aggregate",
                "group_count",
                "group_having",
                "three_table_join_aggregate",
            }:
                required_checks.add("aggregation_correct")
            if template_id in {"two_table_join", "three_table_join_aggregate"}:
                required_checks.add("join_correct")
            missing = sorted(key for key in required_checks if checks.get(key) is not True)
            if missing:
                raise ValueError(
                    f"passing review is missing applicable checks at line {line_number}: "
                    + ", ".join(missing)
                )
            if any(value is False for value in checks.values()):
                raise ValueError(f"passing review has a failed check at line {line_number}")
            counts["passed"] += 1
        else:
            if not str(record.get("notes") or "").strip():
                raise ValueError(f"failed review requires notes at line {line_number}")
            counts["failed"] += 1
    return counts


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> dict[str, Any]:
    payload = "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"
        for record in records
    )
    path.write_text(payload, encoding="utf-8", newline="\n")
    return {
        "path": str(path),
        "count": len(records),
        "sha256": _sha256_text(payload),
        "ids": [record.get("synthetic_id") or record.get("id") for record in records],
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"JSONL line {line_number} in {path} is not an object")
        records.append(record)
    return records


def _validate_file_hash(path: Path, summary: dict[str, Any]) -> None:
    if _sha256_file(path) != summary["sha256"]:
        raise ValueError(f"{path.name} SHA256 does not match manifest")
    if len(_read_jsonl(path)) != summary["count"]:
        raise ValueError(f"{path.name} count does not match manifest")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_json(value: object) -> str:
    return _sha256_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )
