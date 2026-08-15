from __future__ import annotations

import json
from typing import Literal

import sqlglot
from pydantic import Field, ValidationError, model_validator
from sqlglot import exp

from nl2sql.models import StrictModel
from nl2sql.semantic import (
    SemanticCatalog,
    SemanticColumn,
    SemanticJoinEdge,
    SemanticTable,
)

Aggregate = Literal["none", "count", "sum", "avg", "min", "max"]
CastType = Literal["none", "integer", "real", "text"]
TransformName = Literal["lower", "replace", "substring_after"]
Operator = Literal[
    "eq",
    "ne",
    "gt",
    "gte",
    "lt",
    "lte",
    "contains",
    "not_contains",
    "starts_with",
    "ends_with",
    "in",
    "not_in",
    "between",
    "not_between",
    "is_null",
    "is_not_null",
]
JsonScalar = str | int | float | bool | None


class QueryPlanError(ValueError):
    pass


class ExpressionTransform(StrictModel):
    name: TransformName
    values: list[JsonScalar] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_transform(self) -> ExpressionTransform:
        expected = {"lower": 0, "replace": 2, "substring_after": 1}[self.name]
        if len(self.values) != expected:
            raise ValueError(f"{self.name} requires exactly {expected} values")
        if any(not isinstance(value, str) for value in self.values):
            raise ValueError(f"{self.name} accepts string values only")
        return self


class PlanExpression(StrictModel):
    column_id: str | None = None
    coalesce_column_ids: list[str] = Field(default_factory=list)
    aggregate: Aggregate = "none"
    distinct: bool = False
    cast: CastType = "none"
    transforms: list[ExpressionTransform] = Field(default_factory=list)
    wildcard: bool = False
    output_alias: str | None = Field(default=None, min_length=1, max_length=128)

    @model_validator(mode="after")
    def validate_expression(self) -> PlanExpression:
        if self.wildcard and (
            self.column_id is not None
            or self.coalesce_column_ids
            or self.aggregate != "none"
            or self.distinct
            or self.cast != "none"
            or self.transforms
        ):
            raise ValueError(
                "wildcard cannot be combined with a column, aggregate, cast or distinct"
            )
        if self.aggregate == "none" and self.column_id is None and not self.wildcard:
            raise ValueError("a non-aggregate expression requires column_id")
        if self.aggregate not in {"none", "count"} and self.column_id is None:
            raise ValueError(f"{self.aggregate} requires column_id")
        if self.distinct and self.aggregate != "count":
            raise ValueError("expression-level distinct is supported only for count")
        if self.cast != "none" and self.column_id is None:
            raise ValueError("cast requires column_id")
        if (self.coalesce_column_ids or self.transforms) and self.column_id is None:
            raise ValueError("coalesce and transforms require column_id")
        if len(self.coalesce_column_ids) != len(set(self.coalesce_column_ids)):
            raise ValueError("coalesce_column_ids must be unique")
        return self


class PredicatePlan(StrictModel):
    expression: PlanExpression
    operator: Operator
    values: list[JsonScalar] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_arity(self) -> PredicatePlan:
        expected_one = {
            "eq",
            "ne",
            "gt",
            "gte",
            "lt",
            "lte",
            "contains",
            "not_contains",
            "starts_with",
            "ends_with",
        }
        if self.operator in expected_one and len(self.values) != 1:
            raise ValueError(f"{self.operator} requires exactly one value")
        if self.operator in {"in", "not_in"} and not self.values:
            raise ValueError(f"{self.operator} requires at least one value")
        if self.operator in {"between", "not_between"} and len(self.values) != 2:
            raise ValueError(f"{self.operator} requires exactly two values")
        if self.operator in {"is_null", "is_not_null"} and self.values:
            raise ValueError(f"{self.operator} does not accept values")
        if any(value is None for value in self.values):
            raise ValueError("null comparisons must use is_null or is_not_null")
        if self.operator in {"contains", "not_contains", "starts_with", "ends_with"} and (
            not self.values or not isinstance(self.values[0], str)
        ):
            raise ValueError(f"{self.operator} requires a string value")
        return self


class PredicateGroup(StrictModel):
    logic: Literal["and", "or"] = "and"
    predicates: list[PredicatePlan] = Field(default_factory=list)
    groups: list[PredicateGroup] = Field(default_factory=list)

    @model_validator(mode="after")
    def require_content(self) -> PredicateGroup:
        if not self.predicates and not self.groups:
            raise ValueError("predicate group must not be empty")
        return self


class OrderPlan(StrictModel):
    expression: PlanExpression
    direction: Literal["asc", "desc"] = "asc"


class QueryPlan(StrictModel):
    version: Literal["query-plan-v1"] = "query-plan-v1"
    table_ids: list[str] = Field(min_length=1)
    join_edge_ids: list[str] = Field(default_factory=list)
    select: list[PlanExpression] = Field(min_length=1)
    where: PredicateGroup | None = None
    group_by: list[str] = Field(default_factory=list)
    having: PredicateGroup | None = None
    order_by: list[OrderPlan] = Field(default_factory=list)
    limit: int | None = Field(default=None, ge=1, le=1000)
    distinct: bool = False

    @model_validator(mode="after")
    def reject_duplicate_ids(self) -> QueryPlan:
        if len(self.table_ids) != len(set(self.table_ids)):
            raise ValueError("table_ids must be unique")
        if len(self.join_edge_ids) != len(set(self.join_edge_ids)):
            raise ValueError("join_edge_ids must be unique")
        if len(self.group_by) != len(set(self.group_by)):
            raise ValueError("group_by column IDs must be unique")
        return self


class QueryPlanCompiler:
    def __init__(self, catalog: SemanticCatalog) -> None:
        self._catalog = catalog
        self._tables = catalog.table_map
        self._columns = catalog.column_map
        self._joins = catalog.join_map

    def compile(self, plan: QueryPlan) -> str:
        selected_tables = self._validate_tables(plan.table_ids)
        selected_table_ids = set(plan.table_ids)
        select_expressions = [
            self._compile_expression(item, selected_table_ids, include_alias=True)
            for item in plan.select
        ]

        query = exp.select(*select_expressions).from_(
            _quoted_table(selected_tables[plan.table_ids[0]].name)
        )
        if plan.distinct:
            query = query.distinct(copy=False)

        self._compile_joins(query, plan, selected_table_ids)
        if plan.where is not None:
            query = query.where(self._compile_group(plan.where, selected_table_ids), copy=False)
        if plan.group_by:
            query = query.group_by(
                *[
                    self._compile_column(column_id, selected_table_ids)
                    for column_id in plan.group_by
                ],
                copy=False,
            )
        if plan.having is not None:
            query = query.having(self._compile_group(plan.having, selected_table_ids), copy=False)
        if plan.order_by:
            ordered = [
                exp.Ordered(
                    this=self._compile_expression(item.expression, selected_table_ids),
                    desc=item.direction == "desc",
                )
                for item in plan.order_by
            ]
            query = query.order_by(*ordered, copy=False)
        if plan.limit is not None:
            query = query.limit(plan.limit, copy=False)

        sql = query.sql(dialect="sqlite", pretty=False)
        try:
            parsed = sqlglot.parse_one(sql, read="sqlite")
        except sqlglot.errors.SqlglotError as exc:
            raise QueryPlanError(f"compiled SQL did not parse: {exc}") from exc
        if not isinstance(parsed, exp.Query):
            raise QueryPlanError("compiled output is not a read-only query")
        return sql

    def _validate_tables(self, table_ids: list[str]) -> dict[str, SemanticTable]:
        unknown = sorted(set(table_ids) - self._tables.keys())
        if unknown:
            raise QueryPlanError(f"unknown table IDs: {unknown}")
        return self._tables

    def _compile_joins(
        self,
        query: exp.Select,
        plan: QueryPlan,
        selected_table_ids: set[str],
    ) -> None:
        if len(selected_table_ids) == 1:
            if plan.join_edge_ids:
                raise QueryPlanError("single-table plan must not contain JOIN edges")
            return
        if len(plan.join_edge_ids) < len(selected_table_ids) - 1:
            raise QueryPlanError("multi-table plan requires at least N-1 JOIN edges")

        edges: list[SemanticJoinEdge] = []
        for edge_id in plan.join_edge_ids:
            edge = self._joins.get(edge_id)
            if edge is None:
                raise QueryPlanError(f"unknown JOIN edge ID: {edge_id}")
            if {edge.left_table_id, edge.right_table_id} - selected_table_ids:
                raise QueryPlanError(f"JOIN edge {edge_id} references an unselected table")
            edges.append(edge)

        joined = {plan.table_ids[0]}
        unjoined = selected_table_ids - joined
        remaining = list(edges)
        while unjoined:
            new_table_id: str | None = None
            for candidate in plan.table_ids:
                if candidate not in unjoined:
                    continue
                if any(
                    candidate in {edge.left_table_id, edge.right_table_id}
                    and ({edge.left_table_id, edge.right_table_id} - {candidate}) <= joined
                    for edge in remaining
                ):
                    new_table_id = candidate
                    break
            if new_table_id is None:
                raise QueryPlanError("JOIN edges do not connect every selected table")

            joining_edges = [
                edge
                for edge in remaining
                if new_table_id in {edge.left_table_id, edge.right_table_id}
                and ({edge.left_table_id, edge.right_table_id} - {new_table_id}) <= joined
            ]
            conditions = [
                exp.EQ(
                    this=self._compile_column(edge.left_column_id, selected_table_ids),
                    expression=self._compile_column(edge.right_column_id, selected_table_ids),
                )
                for edge in joining_edges
            ]
            query.join(
                _quoted_table(self._tables[new_table_id].name),
                on=exp.and_(*conditions),
                join_type="INNER",
                copy=False,
            )
            joined.add(new_table_id)
            unjoined.remove(new_table_id)
            for edge in joining_edges:
                remaining.remove(edge)
        if remaining:
            raise QueryPlanError("JOIN edge could not be assigned to a table introduction")

    def _compile_expression(
        self,
        item: PlanExpression,
        selected_table_ids: set[str],
        *,
        include_alias: bool = False,
    ) -> exp.Expression:
        if item.wildcard:
            expression: exp.Expression = exp.Star()
            return (
                exp.alias_(expression, item.output_alias, quoted=True)
                if include_alias and item.output_alias is not None
                else expression
            )
        expression = (
            self._compile_column(item.column_id, selected_table_ids)
            if item.column_id is not None
            else None
        )
        if expression is not None and item.coalesce_column_ids:
            expression = exp.Coalesce(
                this=expression,
                expressions=[
                    self._compile_column(column_id, selected_table_ids)
                    for column_id in item.coalesce_column_ids
                ],
            )
        for transform in item.transforms:
            assert expression is not None
            if transform.name == "lower":
                expression = exp.Lower(this=expression)
            elif transform.name == "replace":
                old, new = transform.values
                expression = exp.Replace(
                    this=expression,
                    expression=exp.Literal.string(str(old)),
                    replacement=exp.Literal.string(str(new)),
                )
            elif transform.name == "substring_after":
                delimiter = exp.Literal.string(str(transform.values[0]))
                expression = exp.Substring(
                    this=expression,
                    start=exp.Add(
                        this=exp.StrPosition(this=expression.copy(), substr=delimiter),
                        expression=exp.Literal.number(1),
                    ),
                )
            else:
                raise QueryPlanError(f"unsupported transform: {transform.name}")
        if item.cast != "none":
            assert expression is not None
            expression = exp.Cast(this=expression, to=exp.DataType.build(item.cast.upper()))

        if item.aggregate == "none":
            assert expression is not None
            expression = exp.Distinct(expressions=[expression]) if item.distinct else expression
        elif item.aggregate == "count":
            argument: exp.Expression = expression if expression is not None else exp.Star()
            if item.distinct:
                argument = exp.Distinct(expressions=[argument])
            expression = exp.Count(this=argument)
        else:
            assert expression is not None
            aggregate_types: dict[str, type[exp.AggFunc]] = {
                "sum": exp.Sum,
                "avg": exp.Avg,
                "min": exp.Min,
                "max": exp.Max,
            }
            expression = aggregate_types[item.aggregate](this=expression)
        if include_alias and item.output_alias is not None:
            return exp.alias_(expression, item.output_alias, quoted=True)
        return expression

    def _compile_column(
        self,
        column_id: str,
        selected_table_ids: set[str],
    ) -> exp.Column:
        column = self._columns.get(column_id)
        if column is None:
            raise QueryPlanError(f"unknown column ID: {column_id}")
        if column.table_id not in selected_table_ids:
            raise QueryPlanError(
                f"column {column_id} belongs to unselected table {column.table_id}"
            )
        table = self._tables[column.table_id]
        return _quoted_column(column, table.name)

    def _compile_group(
        self,
        group: PredicateGroup,
        selected_table_ids: set[str],
    ) -> exp.Expression:
        nodes = [
            self._compile_predicate(predicate, selected_table_ids) for predicate in group.predicates
        ] + [self._compile_group(child, selected_table_ids) for child in group.groups]
        combine = exp.and_ if group.logic == "and" else exp.or_
        return combine(*nodes)

    def _compile_predicate(
        self,
        predicate: PredicatePlan,
        selected_table_ids: set[str],
    ) -> exp.Expression:
        left = self._compile_expression(predicate.expression, selected_table_ids)
        values = [_literal(value) for value in predicate.values]
        binary_types: dict[str, type[exp.Binary]] = {
            "eq": exp.EQ,
            "ne": exp.NEQ,
            "gt": exp.GT,
            "gte": exp.GTE,
            "lt": exp.LT,
            "lte": exp.LTE,
        }
        if predicate.operator in binary_types:
            return binary_types[predicate.operator](this=left, expression=values[0])
        if predicate.operator in {"contains", "not_contains", "starts_with", "ends_with"}:
            raw = predicate.values[0]
            if not isinstance(raw, str):
                raise QueryPlanError(f"{predicate.operator} requires a string value")
            pattern = {
                "contains": f"%{raw}%",
                "not_contains": f"%{raw}%",
                "starts_with": f"{raw}%",
                "ends_with": f"%{raw}",
            }[predicate.operator]
            like = exp.Like(this=left, expression=exp.Literal.string(pattern))
            return exp.Not(this=like) if predicate.operator == "not_contains" else like
        if predicate.operator in {"in", "not_in"}:
            node: exp.Expression = exp.In(this=left, expressions=values)
            return exp.Not(this=node) if predicate.operator == "not_in" else node
        if predicate.operator in {"between", "not_between"}:
            node = exp.Between(this=left, low=values[0], high=values[1])
            return exp.Not(this=node) if predicate.operator == "not_between" else node
        is_null = exp.Is(this=left, expression=exp.Null())
        if predicate.operator == "is_null":
            return is_null
        if predicate.operator == "is_not_null":
            return exp.Not(this=is_null)
        raise QueryPlanError(f"unsupported operator: {predicate.operator}")


class QueryPlanResponseDecoder:
    version = "query-plan-response-v1"

    def __init__(self, catalog: SemanticCatalog) -> None:
        self._compiler = QueryPlanCompiler(catalog)

    def decode(self, text: str) -> str:
        return self._compiler.compile(parse_query_plan(text))


def parse_query_plan(text: str) -> QueryPlan:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()

    decoder = json.JSONDecoder()
    for index, character in enumerate(stripped):
        if character != "{":
            continue
        try:
            payload, _end = decoder.raw_decode(stripped[index:])
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        payload = _repair_common_query_plan_mistakes(payload)
        try:
            return QueryPlan.model_validate(payload)
        except ValidationError:
            continue
    raise QueryPlanError("model response does not contain a valid QueryPlan object")


def _repair_common_query_plan_mistakes(payload: dict[str, object]) -> dict[str, object]:
    """Repair small, unambiguous structural mistakes before strict validation."""
    repaired = json.loads(json.dumps(payload, ensure_ascii=False))
    extreme_orders: list[dict[str, object]] = []

    def repair_group(group: object) -> object | None:
        if not isinstance(group, dict):
            return group
        predicates = group.get("predicates", [])
        kept: list[object] = []
        if isinstance(predicates, list):
            for predicate in predicates:
                if not isinstance(predicate, dict):
                    kept.append(predicate)
                    continue
                operator = predicate.get("operator")
                values = predicate.get("values")
                if operator == "eq" and isinstance(values, list) and len(values) > 1:
                    predicate["operator"] = "in"
                elif operator in {"min", "max"} and isinstance(predicate.get("expression"), dict):
                    extreme_orders.append(
                        {
                            "expression": predicate["expression"],
                            "direction": "asc" if operator == "min" else "desc",
                        }
                    )
                    continue
                kept.append(predicate)
        group["predicates"] = kept
        groups = group.get("groups", [])
        if isinstance(groups, list):
            group["groups"] = [
                child for item in groups if (child := repair_group(item)) is not None
            ]
        if not group.get("predicates") and not group.get("groups"):
            return None
        return group

    for key in ("where", "having"):
        if key in repaired:
            group = repair_group(repaired[key])
            if group is None:
                repaired.pop(key, None)
            else:
                repaired[key] = group
    if extreme_orders:
        repaired["order_by"] = extreme_orders
        repaired["limit"] = 1
    return repaired


def _quoted_table(name: str) -> exp.Table:
    return exp.Table(this=exp.Identifier(this=name, quoted=True))


def _quoted_column(column: SemanticColumn, table_name: str) -> exp.Column:
    return exp.Column(
        this=exp.Identifier(this=column.name, quoted=True),
        table=exp.Identifier(this=table_name, quoted=True),
    )


def _literal(value: JsonScalar) -> exp.Expression:
    if value is None:
        return exp.Null()
    if isinstance(value, bool):
        return exp.Boolean(this=value)
    if isinstance(value, str):
        return exp.Literal.string(value)
    return exp.convert(value)
