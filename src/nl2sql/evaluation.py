from __future__ import annotations

from collections import defaultdict
from decimal import Decimal, InvalidOperation
from typing import Any

import sqlglot
from sqlglot import exp

from nl2sql.models import GenerationResult, ValidationExample
from nl2sql.verification.sql import SqlVerifier

_QUANTITY_MARKERS = ("数量", "个数", "数目", "接口数", "插槽数", "网卡数", "端口数")
_REDUNDANT_MODEL_COLUMNS = {"品牌", "系列"}
_ERROR_PRIORITY = (
    "invalid_generation",
    "table_selection",
    "projection_missing",
    "predicate_column",
    "value_grounding",
    "sql_structure",
)
_STRUCTURAL_NODES = (
    exp.Join,
    exp.Group,
    exp.Having,
    exp.Order,
    exp.Limit,
    exp.Distinct,
    exp.Union,
    exp.Intersect,
    exp.Except,
    exp.Subquery,
    exp.And,
    exp.Or,
    exp.Not,
    exp.In,
    exp.Between,
    exp.Like,
    exp.EQ,
    exp.NEQ,
    exp.GT,
    exp.GTE,
    exp.LT,
    exp.LTE,
    exp.AggFunc,
)


def evaluate_results(
    examples: list[ValidationExample],
    results: list[GenerationResult],
    verifier: SqlVerifier,
) -> dict[str, Any]:
    result_by_id = {result.id: result for result in results}
    totals: dict[str, int] = defaultdict(int)
    by_type: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    attribution_totals: dict[str, int] = defaultdict(int)
    attribution_by_type: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    errors: list[dict[str, Any]] = []
    em_score_sum = 0.0
    latency_score_sum = 0.0

    for example in examples:
        result = result_by_id.get(example.id)
        if result is None:
            totals["missing"] += 1
            by_type[str(example.type)]["missing"] += 1
            continue
        totals["count"] += 1
        by_type[str(example.type)]["count"] += 1
        if result.validation.valid:
            totals["valid_sql"] += 1
            by_type[str(example.type)]["valid_sql"] += 1

        gold = verifier.validate(example.sql, execute=False)
        exact = result.validation.normalized_sql == gold.normalized_sql
        if exact:
            totals["normalized_exact"] += 1
            by_type[str(example.type)]["normalized_exact"] += 1

        em_score = competition_em_score(result.predicted_sql, example.sql)
        em_score_sum += em_score
        latency_score_sum += latency_score(result.latency_seconds)
        competition_exact = em_score == 1.0
        if competition_exact:
            totals["competition_tolerant_exact"] += 1
            by_type[str(example.type)]["competition_tolerant_exact"] += 1

        execution_match = False
        if result.validation.valid:
            try:
                predicted_rows = verifier.execute_rows(result.predicted_sql)
                gold_rows = verifier.execute_rows(example.sql)
                execution_match = predicted_rows == gold_rows
            except Exception:
                execution_match = False
        if execution_match:
            totals["execution_match"] += 1
            by_type[str(example.type)]["execution_match"] += 1
        error_labels: list[str] = []
        primary_error: str | None = None
        if not competition_exact:
            error_labels = classify_sql_error(
                result.predicted_sql,
                example.sql,
                generation_error=result.generation_error,
                validation_valid=result.validation.valid,
            )
            primary_error = next(
                (label for label in _ERROR_PRIORITY if label in error_labels),
                None,
            )
            attribution_totals["non_full_em_sample_count"] += 1
            attribution_by_type[str(example.type)]["non_full_em_sample_count"] += 1
            for label in error_labels:
                attribution_totals[f"multi_label.{label}"] += 1
                attribution_by_type[str(example.type)][f"multi_label.{label}"] += 1
            if primary_error is not None:
                attribution_totals[f"primary.{primary_error}"] += 1
                attribution_by_type[str(example.type)][f"primary.{primary_error}"] += 1
        if not exact or not execution_match:
            errors.append(
                {
                    "id": example.id,
                    "type": example.type,
                    "query": example.query,
                    "gold_sql": example.sql,
                    "predicted_sql": result.predicted_sql,
                    "normalized_exact": exact,
                    "competition_tolerant_exact": competition_exact,
                    "competition_em_score": em_score,
                    "execution_match": execution_match,
                    "error_labels": error_labels,
                    "primary_error": primary_error,
                    # Keep a bounded diagnostic sample in the metrics file so
                    # cloud runs can be audited even when only metrics.json is
                    # downloaded (the full raw text remains in the checkpoint).
                    "raw_text_preview": (result.raw_text or "")[:1000],
                    "generation_error": result.generation_error,
                    "input_tokens": result.input_tokens,
                    "generated_tokens": result.generated_tokens,
                    "validation": result.validation.model_dump(mode="json"),
                }
            )

    sample_count = len(examples)
    em_accuracy = em_score_sum / sample_count if sample_count else 0.0
    average_latency = latency_score_sum / sample_count if sample_count else 0.0
    return {
        "overall": dict(totals),
        "official_score": {
            "sample_count": sample_count,
            "em_score_sum": em_score_sum,
            "em_accuracy": em_accuracy,
            "latency_score_sum": latency_score_sum,
            "latency_score": average_latency,
            "score": preliminary_score(em_accuracy, average_latency),
        },
        "by_type": {
            key: dict(value)
            for key, value in sorted(by_type.items(), key=lambda item: int(item[0]))
        },
        "error_attribution": {
            "overall": dict(attribution_totals),
            "by_type": {
                key: dict(value)
                for key, value in sorted(attribution_by_type.items(), key=lambda item: int(item[0]))
            },
        },
        "errors": errors,
    }


def classify_sql_error(
    predicted_sql: str,
    gold_sql: str,
    *,
    generation_error: str | None = None,
    validation_valid: bool | None = None,
    dialect: str = "sqlite",
) -> list[str]:
    """Return diagnostic labels for a non-full-EM prediction.

    These labels are an experiment aid, not a clone of the organizer's hidden
    evaluator. Multiple labels may apply to the same prediction.
    """

    predicted = _parse_competition_sql(predicted_sql, dialect=dialect)
    gold = _parse_competition_sql(gold_sql, dialect=dialect)
    labels: set[str] = set()
    if generation_error or validation_valid is False or predicted is None:
        labels.add("invalid_generation")
    if predicted is None or gold is None:
        return [label for label in _ERROR_PRIORITY if label in labels]

    if _table_names(predicted) != _table_names(gold):
        labels.add("table_selection")
    if not _projection_covers(predicted, gold, dialect=dialect):
        labels.add("projection_missing")

    predicted_predicates = _predicate_expressions(predicted)
    gold_predicates = _predicate_expressions(gold)
    if _column_names(predicted_predicates) != _column_names(gold_predicates):
        labels.add("predicate_column")
    if _literal_values(predicted_predicates) != _literal_values(gold_predicates):
        labels.add("value_grounding")
    if _structure_signature(predicted) != _structure_signature(gold):
        labels.add("sql_structure")
    return [label for label in _ERROR_PRIORITY if label in labels]


def _table_names(expression: exp.Expression) -> set[str]:
    return {table.name.lower() for table in expression.find_all(exp.Table)}


def _projection_covers(
    predicted: exp.Expression,
    gold: exp.Expression,
    *,
    dialect: str,
) -> bool:
    return _align_select_projection_superset(predicted, gold, dialect=dialect) is not None


def _predicate_expressions(expression: exp.Expression) -> list[exp.Expression]:
    predicates: list[exp.Expression] = []
    for node_type in (exp.Where, exp.Having):
        predicates.extend(node.this for node in expression.find_all(node_type))
    predicates.extend(
        condition
        for join in expression.find_all(exp.Join)
        if (condition := join.args.get("on")) is not None
    )
    return predicates


def _column_names(expressions: list[exp.Expression]) -> set[str]:
    return {
        column.name.lower()
        for expression in expressions
        for column in expression.find_all(exp.Column)
    }


def _literal_values(expressions: list[exp.Expression]) -> set[tuple[bool, str]]:
    values: set[tuple[bool, str]] = set()
    for expression in expressions:
        for literal in expression.find_all(exp.Literal):
            value = literal.this
            if not literal.is_string:
                value = _normalize_number(value) or value
            values.add((literal.is_string, value))
    return values


def _structure_signature(expression: exp.Expression) -> tuple[tuple[str, int], ...]:
    counts: dict[str, int] = defaultdict(int)
    for node in expression.walk():
        if not isinstance(node, _STRUCTURAL_NODES):
            continue
        name = type(node).__name__
        if isinstance(node, (exp.GTE, exp.GT)):
            name = "GT"
        elif isinstance(node, (exp.LTE, exp.LT)):
            name = "LT"
        counts[name] += 1
    return tuple(sorted(counts.items()))


def latency_score(latency_seconds: float) -> float:
    """Return the organizer's per-query preliminary latency score."""

    if latency_seconds < 0:
        raise ValueError("latency_seconds must be non-negative")
    if latency_seconds <= 0.5:
        return 1.0
    if latency_seconds <= 1.0:
        return 1.0 - 0.5 * (latency_seconds - 0.5)
    if latency_seconds <= 2.0:
        return 0.5 - 0.25 * (latency_seconds - 1.0)
    return 0.0


def preliminary_score(em_accuracy: float, average_latency_score: float) -> float:
    """Combine EM and latency using the preliminary-round weights."""

    if not 0.0 <= em_accuracy <= 1.0:
        raise ValueError("em_accuracy must be between 0 and 1")
    if not 0.0 <= average_latency_score <= 1.0:
        raise ValueError("average_latency_score must be between 0 and 1")
    return em_accuracy * 0.8 + average_latency_score * 0.2


def competition_em_score(predicted_sql: str, gold_sql: str, *, dialect: str = "sqlite") -> float:
    """Approximate the organizer's documented AST-tolerant EM score."""

    predicted = _parse_competition_sql(predicted_sql, dialect=dialect)
    gold = _parse_competition_sql(gold_sql, dialect=dialect)
    if predicted is None or gold is None:
        return 0.0
    _normalize_table_aliases(predicted)
    _normalize_table_aliases(gold)
    _normalize_single_table_qualifiers(predicted)
    _normalize_single_table_qualifiers(gold)

    if _matching_model_filter(predicted, gold):
        _strip_redundant_model_filters(predicted)
        _strip_redundant_model_filters(gold)

    predicted_key = _competition_key(predicted, dialect=dialect, normalize_like=False)
    gold_key = _competition_key(gold, dialect=dialect, normalize_like=False)
    if predicted_key == gold_key:
        return 1.0

    aligned_predicted = _align_select_projection_superset(
        predicted,
        gold,
        dialect=dialect,
    )
    if aligned_predicted is None:
        return 0.0
    predicted = aligned_predicted
    predicted_key = _competition_key(predicted, dialect=dialect, normalize_like=False)
    if predicted_key == gold_key:
        return 1.0

    predicted_like = _like_signatures(predicted)
    gold_like = _like_signatures(gold)
    predicted_relaxed = _competition_key(predicted, dialect=dialect, normalize_like=True)
    gold_relaxed = _competition_key(gold, dialect=dialect, normalize_like=True)
    if predicted_relaxed != gold_relaxed:
        return 0.0
    if gold_like - predicted_like and not predicted_like - gold_like:
        return 0.8
    if predicted_like - gold_like and not gold_like - predicted_like:
        return 0.9
    return 0.0


def _align_select_projection_superset(
    predicted: exp.Expression,
    gold: exp.Expression,
    *,
    dialect: str,
) -> exp.Expression | None:
    """Replace a covering predicted projection with Gold for structural comparison."""

    aligned = predicted.copy()
    predicted_selects = list(aligned.find_all(exp.Select))
    gold_selects = list(gold.find_all(exp.Select))
    if len(predicted_selects) != len(gold_selects):
        return None

    for predicted_select, gold_select in zip(
        predicted_selects,
        gold_selects,
        strict=True,
    ):
        predicted_expressions = list(predicted_select.expressions)
        gold_expressions = list(gold_select.expressions)
        predicted_has_star = any(isinstance(item, exp.Star) for item in predicted_expressions)
        gold_has_star = any(isinstance(item, exp.Star) for item in gold_expressions)
        if gold_has_star and not predicted_has_star:
            return None
        if not predicted_has_star:
            predicted_keys = {
                _projection_key(item, dialect=dialect) for item in predicted_expressions
            }
            gold_keys = {_projection_key(item, dialect=dialect) for item in gold_expressions}
            if not predicted_keys >= gold_keys:
                return None
        predicted_select.set(
            "expressions",
            [item.copy() for item in gold_expressions],
        )
    return aligned


def _projection_key(expression: exp.Expression, *, dialect: str) -> str:
    normalized = expression.copy()
    for identifier in normalized.find_all(exp.Identifier):
        identifier.set("quoted", False)
    return normalized.sql(dialect=dialect, pretty=False)


def competition_normalize(sql: str, *, dialect: str = "sqlite") -> str | None:
    """Normalize differences the organizer explicitly treats as equivalent."""

    expression = _parse_competition_sql(sql, dialect=dialect)
    if expression is None:
        return None
    return _competition_key(expression, dialect=dialect, normalize_like=False)


def _parse_competition_sql(sql: str, *, dialect: str) -> exp.Expression | None:
    try:
        return sqlglot.parse_one(sql, read=dialect)
    except sqlglot.errors.SqlglotError:
        return None


def _competition_key(
    expression: exp.Expression,
    *,
    dialect: str,
    normalize_like: bool,
) -> str:
    expression = expression.copy()
    _normalize_extreme_queries(expression)
    _normalize_inner_join_order(expression)
    _normalize_single_table_qualifiers(expression)
    expression = _normalize_boolean_order(expression, dialect=dialect)

    for identifier in expression.find_all(exp.Identifier):
        identifier.set("quoted", False)

    def canonicalize(node: exp.Expression) -> exp.Expression:
        if isinstance(node, exp.Or):
            replacement = _single_column_or_as_in(node)
            if replacement is not None:
                return replacement
        if isinstance(node, exp.In) and all(
            isinstance(item, exp.Literal) for item in node.expressions
        ):
            if len(node.expressions) == 1:
                return exp.EQ(this=node.this.copy(), expression=node.expressions[0].copy())
            return exp.In(
                this=node.this.copy(),
                expressions=sorted(
                    (item.copy() for item in node.expressions),
                    key=lambda item: item.sql(dialect=dialect, pretty=False),
                ),
            )
        if (
            isinstance(node, exp.EQ)
            and isinstance(node.this, exp.Column)
            and isinstance(node.expression, exp.Column)
        ):
            columns = sorted(
                (node.this.copy(), node.expression.copy()),
                key=lambda item: item.sql(dialect=dialect, pretty=False),
            )
            return exp.EQ(this=columns[0], expression=columns[1])
        if isinstance(node, exp.Literal) and not node.is_string:
            normalized = _normalize_number(node.this)
            if normalized is not None:
                return exp.Literal.number(normalized)
        if normalize_like and isinstance(node, exp.Like):
            replacement = _like_as_equality(node)
            if replacement is not None:
                return replacement
        if isinstance(node, exp.GT) and _is_quantity_zero_comparison(node):
            return exp.GT(this=node.this.copy(), expression=exp.Literal.number("0"))
        if isinstance(node, exp.GTE) and _is_quantity_one_comparison(node):
            return exp.GT(this=node.this.copy(), expression=exp.Literal.number("0"))
        if isinstance(node, exp.GTE):
            return exp.GT(this=node.this.copy(), expression=node.expression.copy())
        if isinstance(node, exp.LTE):
            return exp.LT(this=node.this.copy(), expression=node.expression.copy())
        if isinstance(node, exp.Ordered):
            return exp.Ordered(
                this=node.this.copy(),
                desc=node.args.get("desc"),
            )
        return node

    return expression.transform(canonicalize).sql(dialect=dialect, pretty=False)


def _normalize_single_table_qualifiers(expression: exp.Expression) -> None:
    tables = list(expression.find_all(exp.Table))
    if len(tables) != 1:
        return
    table = tables[0]
    valid_qualifiers = {table.name.lower()}
    if table.alias:
        valid_qualifiers.add(table.alias.lower())
    for column in expression.find_all(exp.Column):
        if column.table and column.table.lower() in valid_qualifiers:
            column.set("table", None)


def _normalize_table_aliases(expression: exp.Expression) -> None:
    aliases: dict[str, str] = {}
    for table in expression.find_all(exp.Table):
        if table.alias:
            aliases[table.alias.lower()] = table.name
            table.set("alias", None)
    for column in expression.find_all(exp.Column):
        if column.table and column.table.lower() in aliases:
            column.set("table", exp.Identifier(this=aliases[column.table.lower()]))


def _normalize_boolean_order(expression: exp.Expression, *, dialect: str) -> exp.Expression:
    def canonicalize(node: exp.Expression) -> exp.Expression:
        if not isinstance(node, exp.And):
            return node
        conditions = _flatten_and(node)
        conditions.sort(
            key=lambda item: (
                _join_condition_key(item)
                if any(isinstance(node, exp.Column) for node in item.walk())
                else item.sql(dialect=dialect, pretty=False)
            )
        )
        current = conditions[0]
        for condition in conditions[1:]:
            current = exp.And(this=current, expression=condition)
        return current

    return expression.transform(canonicalize, copy=False)


def _flatten_and(expression: exp.Expression) -> list[exp.Expression]:
    if isinstance(expression, exp.And):
        return _flatten_and(expression.this) + _flatten_and(expression.expression)
    return [expression.copy()]


def _normalize_extreme_queries(expression: exp.Expression) -> None:
    for select in expression.find_all(exp.Select):
        if select.args.get("group") is not None or select.args.get("having") is not None:
            continue
        if select.args.get("distinct") is not None or len(select.expressions) != 1:
            continue
        projection = select.expressions[0]
        if not isinstance(projection, exp.Column):
            continue
        order = select.args.get("order")
        limit = select.args.get("limit")
        if not isinstance(order, exp.Order) or len(order.expressions) != 1:
            continue
        ordered = order.expressions[0]
        if not isinstance(ordered, exp.Ordered) or not isinstance(ordered.this, exp.Column):
            continue
        if _projection_key(projection, dialect="sqlite") != _projection_key(
            ordered.this, dialect="sqlite"
        ):
            continue
        if not isinstance(limit, exp.Limit):
            continue
        limit_value = limit.args.get("expression")
        if not isinstance(limit_value, exp.Literal) or _normalize_number(limit_value.this) != "1":
            continue
        aggregate_type = exp.Max if ordered.args.get("desc") else exp.Min
        select.set("expressions", [aggregate_type(this=projection.copy())])
        select.set("order", None)
        select.set("limit", None)


def _normalize_inner_join_order(expression: exp.Expression) -> None:
    for select in expression.find_all(exp.Select):
        from_clause = select.args.get("from_")
        joins = list(select.args.get("joins") or [])
        if not isinstance(from_clause, exp.From) or not isinstance(from_clause.this, exp.Table):
            continue
        if not joins or any(
            not isinstance(join.this, exp.Table)
            or join.args.get("on") is None
            or join.args.get("side") is not None
            or (join.args.get("kind") or "").upper() not in {"", "INNER"}
            or join.args.get("method") is not None
            for join in joins
        ):
            continue
        tables = [from_clause.this.copy(), *(join.this.copy() for join in joins)]
        conditions = [
            _normalize_boolean_order(join.args["on"].copy(), dialect="sqlite") for join in joins
        ]
        tables.sort(key=lambda item: item.sql(dialect="sqlite", pretty=False))
        conditions.sort(key=lambda item: _join_condition_key(item))
        select.set("from_", exp.From(this=tables[0]))
        select.set(
            "joins",
            [
                exp.Join(this=table, on=condition)
                for table, condition in zip(tables[1:], conditions, strict=True)
            ],
        )


def _join_condition_key(expression: exp.Expression) -> str:
    normalized = expression.copy().transform(lambda node: _ordered_column_equality(node) or node)
    return normalized.sql(dialect="sqlite", pretty=False)


def _ordered_column_equality(node: exp.Expression) -> exp.Expression | None:
    if (
        not isinstance(node, exp.EQ)
        or not isinstance(node.this, exp.Column)
        or not isinstance(node.expression, exp.Column)
    ):
        return None
    columns = sorted(
        (node.this.copy(), node.expression.copy()),
        key=lambda item: item.sql(dialect="sqlite", pretty=False),
    )
    return exp.EQ(this=columns[0], expression=columns[1])


def _single_column_or_as_in(node: exp.Or) -> exp.In | None:
    conditions = _flatten_or(node)
    pairs = [_column_literal_pair(condition) for condition in conditions]
    if any(pair is None for pair in pairs):
        return None
    resolved = [pair for pair in pairs if pair is not None]
    column_keys = {pair[0].sql(dialect="sqlite", pretty=False) for pair in resolved}
    if len(column_keys) != 1:
        return None
    literals = sorted(
        (pair[1].copy() for pair in resolved),
        key=lambda item: item.sql(dialect="sqlite", pretty=False),
    )
    return exp.In(this=resolved[0][0].copy(), expressions=literals)


def _flatten_or(expression: exp.Expression) -> list[exp.Expression]:
    if isinstance(expression, exp.Or):
        return _flatten_or(expression.this) + _flatten_or(expression.expression)
    return [expression]


def _normalize_number(value: str) -> str | None:
    try:
        number = Decimal(value)
    except InvalidOperation:
        return None
    if not number.is_finite():
        return None
    if number == 0:
        return "0"
    return format(number.normalize(), "f")


def _column_literal_pair(node: exp.Expression) -> tuple[exp.Column, exp.Literal] | None:
    left = node.args.get("this")
    right = node.args.get("expression")
    if isinstance(left, exp.Column) and isinstance(right, exp.Literal):
        return left, right
    if isinstance(right, exp.Column) and isinstance(left, exp.Literal):
        return right, left
    return None


def _is_quantity_column(column: exp.Column) -> bool:
    return any(marker in column.name for marker in _QUANTITY_MARKERS)


def _is_quantity_zero_comparison(node: exp.Expression) -> bool:
    pair = _column_literal_pair(node)
    return bool(
        pair
        and _is_quantity_column(pair[0])
        and not pair[1].is_string
        and _normalize_number(pair[1].this) == "0"
    )


def _is_quantity_one_comparison(node: exp.Expression) -> bool:
    pair = _column_literal_pair(node)
    return bool(
        pair
        and _is_quantity_column(pair[0])
        and not pair[1].is_string
        and _normalize_number(pair[1].this) == "1"
    )


def _equality_values(expression: exp.Expression, column_name: str) -> set[str]:
    values: set[str] = set()
    for equality in expression.find_all(exp.EQ):
        pair = _column_literal_pair(equality)
        if pair and pair[0].name == column_name and pair[1].is_string:
            values.add(pair[1].this)
    return values


def _matching_model_filter(predicted: exp.Expression, gold: exp.Expression) -> bool:
    predicted_models = _equality_values(predicted, "型号")
    gold_models = _equality_values(gold, "型号")
    return bool(predicted_models and predicted_models == gold_models)


def _flatten_and(expression: exp.Expression) -> list[exp.Expression]:
    if isinstance(expression, exp.And):
        return _flatten_and(expression.this) + _flatten_and(expression.expression)
    return [expression]


def _is_redundant_model_filter(expression: exp.Expression) -> bool:
    if not isinstance(expression, exp.EQ):
        return False
    pair = _column_literal_pair(expression)
    return bool(pair and pair[0].name in _REDUNDANT_MODEL_COLUMNS)


def _strip_redundant_model_filters(expression: exp.Expression) -> None:
    for select in expression.find_all(exp.Select):
        where = select.args.get("where")
        if not isinstance(where, exp.Where):
            continue
        conditions = [
            condition
            for condition in _flatten_and(where.this)
            if not _is_redundant_model_filter(condition)
        ]
        if not conditions:
            select.set("where", None)
            continue
        combined = conditions[0]
        for condition in conditions[1:]:
            combined = exp.and_(combined, condition)
        select.set("where", exp.Where(this=combined))


def _like_as_equality(like: exp.Like) -> exp.EQ | None:
    pair = _column_literal_pair(like)
    if pair is None or not pair[1].is_string:
        return None
    value = pair[1].this
    if len(value) < 2 or not value.startswith("%") or not value.endswith("%"):
        return None
    return exp.EQ(this=pair[0].copy(), expression=exp.Literal.string(value[1:-1]))


def _like_signatures(expression: exp.Expression) -> set[tuple[str, str]]:
    signatures: set[tuple[str, str]] = set()
    for like in expression.find_all(exp.Like):
        equality = _like_as_equality(like)
        if equality is None:
            continue
        pair = _column_literal_pair(equality)
        if pair is not None:
            signatures.add((pair[0].sql(pretty=False), pair[1].this))
    return signatures
