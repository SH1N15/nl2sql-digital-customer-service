from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass

import sqlglot
from sqlglot import exp

from nl2sql.models import GenerationResult, SqlValidation


@dataclass(frozen=True)
class SelectionDecision:
    result: GenerationResult
    reason: str
    votes: int


def select_consensus_candidate(
    base: GenerationResult,
    candidates: list[GenerationResult],
    *,
    min_votes: int = 2,
    validate_sql: Callable[[str], SqlValidation] | None = None,
) -> SelectionDecision:
    """Select a valid normalized-SQL consensus, otherwise retain the base result."""

    eligible = [
        candidate
        for candidate in candidates
        if candidate.validation.valid
        and candidate.validation.execution_ok is not False
        and candidate.validation.normalized_sql
    ]
    groups: dict[str, list[GenerationResult]] = defaultdict(list)
    for candidate in eligible:
        normalized = candidate.validation.normalized_sql
        if normalized:
            groups[normalized].append(candidate)
    if not groups:
        return SelectionDecision(base, "base:no-valid-candidate", 0)

    ranked = sorted(
        groups.values(),
        key=lambda group: (-len(group), group[0].cache_key),
    )
    winner = ranked[0]
    if len(winner) >= min_votes and not (len(ranked) > 1 and len(ranked[1]) == len(winner)):
        if winner[0].validation.normalized_sql == base.validation.normalized_sql:
            return SelectionDecision(base, "base:matches-consensus", len(winner))
        return SelectionDecision(winner[0], "candidate:normalized-consensus", len(winner))

    if validate_sql is not None:
        merged = _merge_projection_candidates(
            base,
            eligible,
            min_votes=min_votes,
            validate_sql=validate_sql,
        )
        if merged is not None:
            return merged
    if len(winner) < min_votes:
        return SelectionDecision(base, "base:no-consensus", len(winner))
    return SelectionDecision(base, "base:consensus-tie", len(winner))


def _merge_projection_candidates(
    base: GenerationResult,
    candidates: list[GenerationResult],
    *,
    min_votes: int,
    validate_sql: Callable[[str], SqlValidation],
) -> SelectionDecision | None:
    base_parsed = _top_level_select(base.predicted_sql)
    if base_parsed is None:
        return None
    base_expression, base_select, base_skeleton = base_parsed

    matching: list[tuple[GenerationResult, exp.Select]] = []
    for candidate in candidates:
        parsed = _top_level_select(candidate.predicted_sql)
        if parsed is not None and parsed[2] == base_skeleton:
            matching.append((candidate, parsed[1]))
    if len(matching) < min_votes:
        return None

    all_selects = [base_select, *(select for _, select in matching)]
    if any(_has_top_level_star(select) for select in all_selects):
        return None

    expressions: list[exp.Expression] = []
    seen: set[str] = set()
    for select in all_selects:
        for expression in select.expressions:
            key = _projection_key(expression)
            if key not in seen:
                seen.add(key)
                expressions.append(expression.copy())
    if len(expressions) == len(base_select.expressions):
        return None

    merged_expression = base_expression.copy()
    if not isinstance(merged_expression, exp.Select):
        return None
    merged_expression.set("expressions", expressions)
    merged_sql = merged_expression.sql(dialect="sqlite", pretty=False)
    validation = validate_sql(merged_sql)
    if not validation.valid or validation.execution_ok is False:
        return None

    digest = hashlib.sha256(merged_sql.encode("utf-8")).hexdigest()
    merged_result = base.model_copy(
        update={
            "predicted_sql": merged_sql,
            "prompt_version": "projection-union-v1",
            "cache_key": f"projection-union:{digest}",
            "validation": validation,
        }
    )
    return SelectionDecision(
        merged_result,
        "candidate:projection-union",
        len(matching),
    )


def _top_level_select(sql: str) -> tuple[exp.Expression, exp.Select, str] | None:
    try:
        expression = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return None
    if not isinstance(expression, exp.Select):
        return None
    skeleton = expression.copy()
    skeleton.set("expressions", [exp.Literal.number("1")])
    return expression, expression, skeleton.sql(dialect="sqlite", pretty=False)


def _has_top_level_star(select: exp.Select) -> bool:
    return any(expression.find(exp.Star) is not None for expression in select.expressions)


def _projection_key(expression: exp.Expression) -> str:
    normalized = expression.copy()
    for identifier in normalized.find_all(exp.Identifier):
        identifier.set("quoted", False)
    return normalized.sql(dialect="sqlite", pretty=False)
