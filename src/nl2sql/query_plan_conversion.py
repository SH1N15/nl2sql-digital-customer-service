from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Literal

import sqlglot
from pydantic import Field
from sqlglot import exp

from nl2sql.models import SchemaCatalog, StrictModel, ValidationExample
from nl2sql.query_plan import (
    ExpressionTransform,
    OrderPlan,
    PlanExpression,
    PredicateGroup,
    PredicatePlan,
    QueryPlan,
    QueryPlanCompiler,
)
from nl2sql.semantic import SemanticCatalog, SemanticColumn, SemanticJoinEdge
from nl2sql.verification.sql import SqlVerifier

SplitName = Literal["development", "holdout"]
RecordStatus = Literal[
    "converted",
    "unsupported",
    "compile_failed",
    "validation_failed",
    "roundtrip_failed",
]


class GoldPlanConversionError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class GoldPlanRecord(StrictModel):
    id: str
    split: SplitName
    type: int
    question: str
    gold_sql: str
    status: RecordStatus
    plan: QueryPlan | None = None
    compiled_sql: str | None = None
    validation_errors: list[str] = Field(default_factory=list)
    plan_roundtrip: bool = False
    execution_match: bool = False
    error_code: str | None = None
    error: str | None = None


class GoldSqlToQueryPlanConverter:
    def __init__(self, catalog: SemanticCatalog) -> None:
        self._catalog = catalog
        self._table_by_name = {table.name: table for table in catalog.tables}
        self._column_by_table_name: dict[tuple[str, str], SemanticColumn] = {
            (table.id, column.name): column for table in catalog.tables for column in table.columns
        }
        self._edge_by_columns: dict[frozenset[str], SemanticJoinEdge] = {
            frozenset((edge.left_column_id, edge.right_column_id)): edge for edge in catalog.joins
        }

    def convert(self, sql: str) -> QueryPlan:
        try:
            statements = [item for item in sqlglot.parse(sql, read="sqlite") if item]
        except sqlglot.errors.SqlglotError as exc:
            raise GoldPlanConversionError("parse_error", str(exc)) from exc
        if len(statements) != 1 or not isinstance(statements[0], exp.Select):
            raise GoldPlanConversionError(
                "unsupported_root", "expected exactly one SELECT statement"
            )
        select = statements[0]
        if select.args.get("with_") is not None:
            raise GoldPlanConversionError("unsupported_cte", "CTEs are not supported")

        table_ids, qualifier_map = self._convert_sources(select)
        selected_table_ids = set(table_ids)
        join_edge_ids = self._convert_joins(select, qualifier_map, selected_table_ids)

        projections = [
            self._convert_expression(item, qualifier_map, selected_table_ids)
            for item in select.expressions
        ]

        where = select.args.get("where")
        extreme_order = None
        if where is not None:
            extreme_order = self._convert_simple_extreme(
                where.this, qualifier_map, selected_table_ids, select
            )
        if extreme_order is not None:
            where_plan = None
        else:
            if where is not None and where.this.find(exp.Subquery) is not None:
                raise GoldPlanConversionError(
                    "unsupported_subquery", "only simple MIN/MAX scalar subqueries are supported"
                )
            where_plan = (
                self._convert_group(where.this, qualifier_map, selected_table_ids)
                if where is not None
                else None
            )

        group = select.args.get("group")
        group_by = [
            self._require_plain_column_id(item, qualifier_map, selected_table_ids)
            for item in (group.expressions if group is not None else [])
        ]
        having = select.args.get("having")
        having_plan = (
            self._convert_group(having.this, qualifier_map, selected_table_ids)
            if having is not None
            else None
        )

        order = select.args.get("order")
        order_by = [
            OrderPlan(
                expression=self._convert_expression(item.this, qualifier_map, selected_table_ids),
                direction="desc" if item.args.get("desc") else "asc",
            )
            for item in (order.expressions if order is not None else [])
            if isinstance(item, exp.Ordered)
        ]
        if order is not None and len(order_by) != len(order.expressions):
            raise GoldPlanConversionError(
                "unsupported_order", "ORDER BY contains a non-ordered expression"
            )
        limit = self._convert_limit(select.args.get("limit"))
        if extreme_order is not None:
            if order_by or limit is not None:
                raise GoldPlanConversionError(
                    "ambiguous_extreme", "extreme subquery already has ORDER BY or LIMIT"
                )
            order_by = [extreme_order]
            limit = 1

        return QueryPlan(
            table_ids=table_ids,
            join_edge_ids=join_edge_ids,
            select=projections,
            where=where_plan,
            group_by=group_by,
            having=having_plan,
            order_by=order_by,
            limit=limit,
            distinct=select.args.get("distinct") is not None,
        )

    def _convert_sources(self, select: exp.Select) -> tuple[list[str], dict[str, str]]:
        from_clause = select.args.get("from_")
        if from_clause is None or not isinstance(from_clause.this, exp.Table):
            raise GoldPlanConversionError(
                "unsupported_source", "FROM must contain a physical table"
            )
        sources: list[exp.Table] = [from_clause.this]
        for join in select.args.get("joins") or []:
            if not isinstance(join.this, exp.Table):
                raise GoldPlanConversionError(
                    "unsupported_source", "JOIN must contain a physical table"
                )
            sources.append(join.this)

        table_ids: list[str] = []
        qualifier_map: dict[str, str] = {}
        for source in sources:
            table = self._table_by_name.get(source.name)
            if table is None:
                raise GoldPlanConversionError("unknown_table", f"unknown table: {source.name}")
            if table.id in table_ids:
                raise GoldPlanConversionError(
                    "unsupported_self_join", f"self join is not supported: {source.name}"
                )
            table_ids.append(table.id)
            qualifier_map[source.alias_or_name] = table.id
            qualifier_map.setdefault(source.name, table.id)
        return table_ids, qualifier_map

    def _convert_joins(
        self,
        select: exp.Select,
        qualifier_map: dict[str, str],
        selected_table_ids: set[str],
    ) -> list[str]:
        edge_ids: list[str] = []
        for join in select.args.get("joins") or []:
            kind = str(join.args.get("kind") or "INNER").upper()
            side = str(join.args.get("side") or "").upper()
            if kind not in {"", "INNER"} or side:
                raise GoldPlanConversionError(
                    "unsupported_join_type", f"unsupported JOIN type: {side} {kind}".strip()
                )
            on = join.args.get("on")
            if on is None:
                raise GoldPlanConversionError("missing_join_on", "JOIN has no ON clause")
            for condition in _flatten_same_boolean(on, exp.And):
                condition = _unwrap_parentheses(condition)
                if not isinstance(condition, exp.EQ):
                    raise GoldPlanConversionError(
                        "unsupported_join_condition",
                        f"JOIN condition is not equality: {condition.sql()}",
                    )
                left = self._require_plain_column_id(
                    condition.this, qualifier_map, selected_table_ids
                )
                right = self._require_plain_column_id(
                    condition.expression, qualifier_map, selected_table_ids
                )
                edge = self._edge_by_columns.get(frozenset((left, right)))
                if edge is None:
                    raise GoldPlanConversionError(
                        "undeclared_join",
                        f"JOIN key pair is not declared: {left} = {right}",
                    )
                if edge.id not in edge_ids:
                    edge_ids.append(edge.id)
        return edge_ids

    def _convert_expression(
        self,
        node: exp.Expression,
        qualifier_map: dict[str, str],
        selected_table_ids: set[str],
    ) -> PlanExpression:
        output_alias: str | None = None
        if isinstance(node, exp.Alias):
            output_alias = node.alias
            node = node.this
        converted = self._convert_expression_node(
            _unwrap_parentheses(node), qualifier_map, selected_table_ids
        )
        if output_alias is not None:
            converted = converted.model_copy(update={"output_alias": output_alias})
        return converted

    def _convert_expression_node(
        self,
        node: exp.Expression,
        qualifier_map: dict[str, str],
        selected_table_ids: set[str],
    ) -> PlanExpression:
        node = _unwrap_parentheses(node)
        if isinstance(node, exp.Star):
            return PlanExpression(wildcard=True)
        if isinstance(node, exp.Column):
            return PlanExpression(
                column_id=self._resolve_column_id(node, qualifier_map, selected_table_ids)
            )
        if isinstance(node, exp.Cast):
            inner = self._convert_expression_node(node.this, qualifier_map, selected_table_ids)
            cast_name = node.args["to"].sql(dialect="sqlite").lower()
            cast_map = {
                "integer": "integer",
                "int": "integer",
                "real": "real",
                "float": "real",
                "text": "text",
            }
            cast = cast_map.get(cast_name)
            if cast is None:
                raise GoldPlanConversionError(
                    "unsupported_cast", f"unsupported cast target: {cast_name}"
                )
            return inner.model_copy(update={"cast": cast})
        if isinstance(node, exp.Lower):
            inner = self._convert_expression_node(node.this, qualifier_map, selected_table_ids)
            return inner.model_copy(
                update={
                    "transforms": [
                        *inner.transforms,
                        ExpressionTransform(name="lower"),
                    ]
                }
            )
        if isinstance(node, exp.Replace):
            inner = self._convert_expression_node(node.this, qualifier_map, selected_table_ids)
            old = _convert_literal(node.expression)
            new = _convert_literal(node.args["replacement"])
            if not isinstance(old, str) or not isinstance(new, str):
                raise GoldPlanConversionError(
                    "unsupported_expression", "REPLACE arguments must be strings"
                )
            return inner.model_copy(
                update={
                    "transforms": [
                        *inner.transforms,
                        ExpressionTransform(name="replace", values=[old, new]),
                    ]
                }
            )
        if isinstance(node, exp.Substring):
            column_id = self._require_plain_column_id(node.this, qualifier_map, selected_table_ids)
            start = node.args.get("start")
            if not isinstance(start, exp.Add) or _convert_literal(start.expression) != 1:
                raise GoldPlanConversionError(
                    "unsupported_expression", "only substring-after is supported"
                )
            position = start.this
            if not isinstance(position, exp.StrPosition):
                raise GoldPlanConversionError(
                    "unsupported_expression", "only substring-after is supported"
                )
            position_column_id = self._require_plain_column_id(
                position.this, qualifier_map, selected_table_ids
            )
            delimiter = _convert_literal(position.args["substr"])
            if position_column_id != column_id or not isinstance(delimiter, str):
                raise GoldPlanConversionError(
                    "unsupported_expression", "substring-after source is inconsistent"
                )
            return PlanExpression(
                column_id=column_id,
                transforms=[ExpressionTransform(name="substring_after", values=[delimiter])],
            )
        if isinstance(node, exp.Coalesce):
            column_id = self._require_plain_column_id(node.this, qualifier_map, selected_table_ids)
            fallback_ids = [
                self._require_plain_column_id(item, qualifier_map, selected_table_ids)
                for item in node.expressions
            ]
            return PlanExpression(column_id=column_id, coalesce_column_ids=fallback_ids)

        aggregate_map: tuple[tuple[type[exp.AggFunc], str], ...] = (
            (exp.Count, "count"),
            (exp.Sum, "sum"),
            (exp.Avg, "avg"),
            (exp.Min, "min"),
            (exp.Max, "max"),
        )
        for aggregate_type, aggregate_name in aggregate_map:
            if not isinstance(node, aggregate_type):
                continue
            argument = node.this
            distinct = isinstance(argument, exp.Distinct)
            if distinct:
                expressions = list(argument.expressions)
                if len(expressions) != 1:
                    raise GoldPlanConversionError(
                        "unsupported_expression", "aggregate DISTINCT arity is not one"
                    )
                argument = expressions[0]
            if isinstance(argument, exp.Star):
                return PlanExpression(aggregate=aggregate_name, distinct=distinct)
            inner = self._convert_expression_node(argument, qualifier_map, selected_table_ids)
            if inner.wildcard or inner.aggregate != "none":
                raise GoldPlanConversionError(
                    "unsupported_expression", "nested aggregate is not supported"
                )
            return inner.model_copy(update={"aggregate": aggregate_name, "distinct": distinct})
        raise GoldPlanConversionError(
            "unsupported_expression", f"unsupported expression: {node.sql()}"
        )

    def _convert_group(
        self,
        node: exp.Expression,
        qualifier_map: dict[str, str],
        selected_table_ids: set[str],
    ) -> PredicateGroup:
        node = _unwrap_parentheses(node)
        if isinstance(node, (exp.And, exp.Or)):
            boolean_type = type(node)
            logic: Literal["and", "or"] = "and" if isinstance(node, exp.And) else "or"
            predicates: list[PredicatePlan] = []
            groups: list[PredicateGroup] = []
            for child in _flatten_same_boolean(node, boolean_type):
                child = _unwrap_parentheses(child)
                if isinstance(child, (exp.And, exp.Or)):
                    groups.append(self._convert_group(child, qualifier_map, selected_table_ids))
                else:
                    predicates.append(
                        self._convert_predicate(child, qualifier_map, selected_table_ids)
                    )
            return PredicateGroup(logic=logic, predicates=predicates, groups=groups)
        return PredicateGroup(
            predicates=[self._convert_predicate(node, qualifier_map, selected_table_ids)]
        )

    def _convert_predicate(
        self,
        node: exp.Expression,
        qualifier_map: dict[str, str],
        selected_table_ids: set[str],
    ) -> PredicatePlan:
        node = _unwrap_parentheses(node)
        binary_map: dict[type[exp.Binary], str] = {
            exp.EQ: "eq",
            exp.NEQ: "ne",
            exp.GT: "gt",
            exp.GTE: "gte",
            exp.LT: "lt",
            exp.LTE: "lte",
        }
        for binary_type, operator in binary_map.items():
            if not isinstance(node, binary_type):
                continue
            try:
                value = _convert_literal(node.expression)
            except GoldPlanConversionError:
                value = _convert_literal(node.this)
                expression = self._convert_expression(
                    node.expression, qualifier_map, selected_table_ids
                )
                operator = {
                    "gt": "lt",
                    "gte": "lte",
                    "lt": "gt",
                    "lte": "gte",
                }.get(operator, operator)
            else:
                expression = self._convert_expression(node.this, qualifier_map, selected_table_ids)
            return PredicatePlan(
                expression=expression,
                operator=operator,
                values=[value],
            )
        if isinstance(node, exp.Between):
            return PredicatePlan(
                expression=self._convert_expression(node.this, qualifier_map, selected_table_ids),
                operator="between",
                values=[_convert_literal(node.args["low"]), _convert_literal(node.args["high"])],
            )
        if isinstance(node, exp.In):
            if node.args.get("query") is not None:
                raise GoldPlanConversionError(
                    "unsupported_subquery", "IN subqueries are not supported"
                )
            return PredicatePlan(
                expression=self._convert_expression(node.this, qualifier_map, selected_table_ids),
                operator="in",
                values=[_convert_literal(item) for item in node.expressions],
            )
        if isinstance(node, exp.Like):
            expression = self._convert_expression(node.this, qualifier_map, selected_table_ids)
            pattern = _convert_literal(node.expression)
            if not isinstance(pattern, str):
                raise GoldPlanConversionError(
                    "unsupported_like", "LIKE pattern must be a string literal"
                )
            if pattern.startswith("%") and pattern.endswith("%"):
                operator = "contains"
                value = pattern[1:-1]
            elif pattern.startswith("%"):
                operator = "ends_with"
                value = pattern[1:]
            elif pattern.endswith("%"):
                operator = "starts_with"
                value = pattern[:-1]
            else:
                raise GoldPlanConversionError(
                    "unsupported_like", f"unsupported LIKE pattern: {pattern}"
                )
            return PredicatePlan(expression=expression, operator=operator, values=[value])
        if isinstance(node, exp.Is) and isinstance(node.expression, exp.Null):
            return PredicatePlan(
                expression=self._convert_expression(node.this, qualifier_map, selected_table_ids),
                operator="is_null",
            )
        raise GoldPlanConversionError(
            "unsupported_predicate", f"unsupported predicate: {node.sql()}"
        )

    def _convert_simple_extreme(
        self,
        node: exp.Expression,
        qualifier_map: dict[str, str],
        selected_table_ids: set[str],
        outer_select: exp.Select,
    ) -> OrderPlan | None:
        node = _unwrap_parentheses(node)
        if not isinstance(node, exp.EQ):
            return None
        pairs = ((node.this, node.expression), (node.expression, node.this))
        for column_node, subquery_node in pairs:
            if not isinstance(column_node, exp.Column) or not isinstance(
                subquery_node, exp.Subquery
            ):
                continue
            inner = subquery_node.this
            if not isinstance(inner, exp.Select) or len(inner.expressions) != 1:
                continue
            aggregate = inner.expressions[0]
            if not isinstance(aggregate, (exp.Min, exp.Max)):
                continue
            if inner.args.get("where") is not None or inner.args.get("joins"):
                continue
            inner_from = inner.args.get("from_")
            outer_from = outer_select.args.get("from_")
            if (
                inner_from is None
                or outer_from is None
                or not isinstance(inner_from.this, exp.Table)
                or not isinstance(outer_from.this, exp.Table)
                or inner_from.this.name != outer_from.this.name
                or not isinstance(aggregate.this, exp.Column)
                or aggregate.this.name != column_node.name
            ):
                continue
            return OrderPlan(
                expression=self._convert_expression(column_node, qualifier_map, selected_table_ids),
                direction="asc" if isinstance(aggregate, exp.Min) else "desc",
            )
        return None

    def _require_plain_column_id(
        self,
        node: exp.Expression,
        qualifier_map: dict[str, str],
        selected_table_ids: set[str],
    ) -> str:
        node = _unwrap_parentheses(node)
        if not isinstance(node, exp.Column):
            raise GoldPlanConversionError(
                "unsupported_expression", f"expected a column: {node.sql()}"
            )
        return self._resolve_column_id(node, qualifier_map, selected_table_ids)

    def _resolve_column_id(
        self,
        column: exp.Column,
        qualifier_map: dict[str, str],
        selected_table_ids: set[str],
    ) -> str:
        if column.table:
            table_id = qualifier_map.get(column.table)
            if table_id is None:
                raise GoldPlanConversionError(
                    "unknown_qualifier", f"unknown table qualifier: {column.table}"
                )
            candidate = self._column_by_table_name.get((table_id, column.name))
            if candidate is None:
                raise GoldPlanConversionError("unknown_column", f"unknown column: {column.sql()}")
            return candidate.id

        candidates = [
            candidate
            for table_id in selected_table_ids
            if (candidate := self._column_by_table_name.get((table_id, column.name))) is not None
        ]
        if len(candidates) != 1:
            raise GoldPlanConversionError(
                "ambiguous_column",
                f"column {column.name} matched {len(candidates)} selected tables",
            )
        return candidates[0].id

    @staticmethod
    def _convert_limit(limit: exp.Limit | None) -> int | None:
        if limit is None:
            return None
        value = _convert_literal(limit.expression)
        if not isinstance(value, int):
            raise GoldPlanConversionError("unsupported_limit", "LIMIT must be an integer literal")
        return value


def build_gold_plan_records(
    examples: list[ValidationExample],
    *,
    semantic_catalog: SemanticCatalog,
    source_catalog: SchemaCatalog,
    database_path: Path,
    development_ids: set[str],
    holdout_ids: set[str],
) -> tuple[list[GoldPlanRecord], dict[str, object]]:
    converter = GoldSqlToQueryPlanConverter(semantic_catalog)
    compiler = QueryPlanCompiler(semantic_catalog)
    verifier = SqlVerifier(source_catalog, database_path=database_path)
    records: list[GoldPlanRecord] = []

    for example in examples:
        split: SplitName
        if example.id in development_ids:
            split = "development"
        elif example.id in holdout_ids:
            split = "holdout"
        else:
            raise ValueError(f"example {example.id} is absent from the frozen split")
        try:
            plan = converter.convert(example.sql)
        except GoldPlanConversionError as exc:
            records.append(
                GoldPlanRecord(
                    id=example.id,
                    split=split,
                    type=example.type,
                    question=example.query,
                    gold_sql=example.sql,
                    status="unsupported",
                    error_code=exc.code,
                    error=str(exc),
                )
            )
            continue

        try:
            compiled_sql = compiler.compile(plan)
        except ValueError as exc:
            records.append(
                GoldPlanRecord(
                    id=example.id,
                    split=split,
                    type=example.type,
                    question=example.query,
                    gold_sql=example.sql,
                    status="compile_failed",
                    plan=plan,
                    error_code="compile_error",
                    error=str(exc),
                )
            )
            continue

        validation = verifier.validate(compiled_sql)
        try:
            plan_roundtrip = converter.convert(compiled_sql) == plan
        except GoldPlanConversionError:
            plan_roundtrip = False
        execution_match = False
        if validation.valid:
            execution_match = verifier.execute_rows(compiled_sql) == verifier.execute_rows(
                example.sql
            )
        status: RecordStatus = "converted"
        error_code = None
        error = None
        if not validation.valid:
            status = "validation_failed"
            error_code = "compiled_sql_invalid"
            error = "; ".join(validation.errors)
        elif not plan_roundtrip or not execution_match:
            status = "roundtrip_failed"
            error_code = "plan_roundtrip_mismatch" if not plan_roundtrip else "execution_mismatch"
            error = "compiled SQL did not preserve the converted Gold plan"
        records.append(
            GoldPlanRecord(
                id=example.id,
                split=split,
                type=example.type,
                question=example.query,
                gold_sql=example.sql,
                status=status,
                plan=plan,
                compiled_sql=compiled_sql,
                validation_errors=validation.errors,
                plan_roundtrip=plan_roundtrip,
                execution_match=execution_match,
                error_code=error_code,
                error=error,
            )
        )

    return records, summarize_gold_plan_records(records)


def summarize_gold_plan_records(records: list[GoldPlanRecord]) -> dict[str, object]:
    status_counts = Counter(record.status for record in records)
    error_counts = Counter(record.error_code for record in records if record.error_code is not None)
    split_counts: dict[str, Counter[str]] = defaultdict(Counter)
    type_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for record in records:
        split_counts[record.split][record.status] += 1
        type_counts[str(record.type)][record.status] += 1
    total = len(records)
    return {
        "version": "gold-query-plan-diagnostics-v1",
        "count": total,
        "converted": status_counts["converted"],
        "coverage": status_counts["converted"] / total if total else 0.0,
        "plan_created": sum(record.plan is not None for record in records),
        "plan_roundtrip": sum(record.plan_roundtrip for record in records),
        "execution_match": sum(record.execution_match for record in records),
        "status_counts": dict(sorted(status_counts.items())),
        "error_counts": dict(sorted(error_counts.items())),
        "by_split": {
            split: dict(sorted(counts.items())) for split, counts in sorted(split_counts.items())
        },
        "by_type": {
            type_name: dict(sorted(counts.items()))
            for type_name, counts in sorted(type_counts.items(), key=lambda item: int(item[0]))
        },
    }


def write_gold_plan_export(
    records: list[GoldPlanRecord], diagnostics: dict[str, object], output_dir: Path
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in ("development", "holdout"):
        split_records = [record for record in records if record.split == split]
        _write_jsonl_atomic(output_dir / f"{split}.jsonl", split_records)
    destination = output_dir / "diagnostics.json"
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)


def load_converted_query_plans(path: Path) -> dict[str, QueryPlan]:
    plans: dict[str, QueryPlan] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = GoldPlanRecord.model_validate_json(line)
            except ValueError as exc:
                raise ValueError(f"invalid Gold plan record at {path}:{line_number}") from exc
            if record.status != "converted" or record.plan is None:
                continue
            if record.id in plans:
                raise ValueError(f"duplicate Gold plan ID at {path}:{line_number}: {record.id}")
            plans[record.id] = record.plan
    return plans


def _write_jsonl_atomic(path: Path, records: list[GoldPlanRecord]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = "".join(record.model_dump_json() + "\n" for record in records)
    temporary.write_text(payload, encoding="utf-8", newline="\n")
    temporary.replace(path)


def _flatten_same_boolean(
    node: exp.Expression, boolean_type: type[exp.Expression]
) -> list[exp.Expression]:
    node = _unwrap_parentheses(node)
    if isinstance(node, boolean_type):
        return _flatten_same_boolean(node.this, boolean_type) + _flatten_same_boolean(
            node.expression, boolean_type
        )
    return [node]


def _unwrap_parentheses(node: exp.Expression) -> exp.Expression:
    while isinstance(node, exp.Paren):
        node = node.this
    return node


def _convert_literal(node: exp.Expression) -> str | int | float | bool | None:
    node = _unwrap_parentheses(node)
    if isinstance(node, exp.Literal):
        if node.is_string:
            return node.this
        text = node.this
        try:
            return int(text)
        except ValueError:
            try:
                return float(text)
            except ValueError as exc:
                raise GoldPlanConversionError(
                    "unsupported_literal", f"unsupported numeric literal: {text}"
                ) from exc
    if isinstance(node, exp.Neg):
        value = _convert_literal(node.this)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise GoldPlanConversionError(
                "unsupported_literal", f"unsupported negative literal: {node.sql()}"
            )
        return -value
    if isinstance(node, exp.Boolean):
        return bool(node.this)
    if isinstance(node, exp.Null):
        return None
    raise GoldPlanConversionError("unsupported_literal", f"expected a literal: {node.sql()}")
