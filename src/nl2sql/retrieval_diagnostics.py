from __future__ import annotations

from statistics import mean

import sqlglot
from sqlglot import exp

from nl2sql.models import ValidationExample
from nl2sql.retrieval import FewShotRetriever, text_tokens


def _sql_features(sql: str) -> tuple[set[str], set[str], set[str]]:
    try:
        expression = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return set(), set(), set()
    tables = {table.name.lower() for table in expression.find_all(exp.Table)}
    columns = {column.name.lower() for column in expression.find_all(exp.Column)}
    join_columns: set[str] = set()
    for join in expression.find_all(exp.Join):
        condition = join.args.get("on")
        if condition is not None:
            join_columns.update(column.name.lower() for column in condition.find_all(exp.Column))
    return tables, columns, join_columns


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def diagnose_example_retrieval(
    examples: list[ValidationExample],
    index_examples: list[ValidationExample],
    retriever: FewShotRetriever,
    *,
    top_k: int = 4,
) -> dict[str, object]:
    """Measure lexical coverage without consulting predicted SQL or model output.

    The table/column values are proxies: they measure whether retrieved Gold
    examples expose the target SQL's structures, not whether a model will use
    them correctly.
    """

    if not examples:
        raise ValueError("diagnostics require at least one evaluation example")
    if not index_examples:
        raise ValueError("diagnostics require at least one index example")
    evaluation_ids = {example.id for example in examples}
    index_ids = {example.id for example in index_examples}
    if evaluation_ids & index_ids:
        raise ValueError("evaluation and retrieval diagnostics IDs must be disjoint")
    index_terms = set().union(*(text_tokens(example.query) for example in index_examples))
    no_overlap_count = 0
    returned_counts: list[int] = []
    table_all_hits = 0
    table_count = 0
    column_hits = 0
    column_count = 0
    join_column_hits = 0
    join_column_count = 0
    details: list[dict[str, object]] = []

    for example in examples:
        query_terms = set(text_tokens(example.query))
        no_overlap = not query_terms.intersection(index_terms)
        no_overlap_count += int(no_overlap)
        retrieved = retriever.retrieve(example.query, top_k=top_k)
        returned_counts.append(len(retrieved))

        gold_tables, gold_columns, gold_join_columns = _sql_features(example.sql)
        retrieved_tables, retrieved_columns, retrieved_join_columns = set(), set(), set()
        for item in retrieved:
            tables, columns, join_columns = _sql_features(item.example.sql)
            retrieved_tables.update(tables)
            retrieved_columns.update(columns)
            retrieved_join_columns.update(join_columns)

        table_count += 1
        table_all_hits += int(bool(gold_tables) and gold_tables <= retrieved_tables)
        column_count += len(gold_columns)
        column_hits += len(gold_columns & retrieved_columns)
        join_column_count += len(gold_join_columns)
        join_column_hits += len(gold_join_columns & retrieved_join_columns)
        details.append(
            {
                "id": example.id,
                "query_token_count": len(query_terms),
                "no_shared_index_token": no_overlap,
                "retrieved_ids": [item.example.id for item in retrieved],
                "gold_tables": sorted(gold_tables),
                "table_proxy_recall": bool(gold_tables and gold_tables <= retrieved_tables),
            }
        )

    return {
        "sample_count": len(examples),
        "index_count": len(index_examples),
        "top_k": top_k,
        "retrieval": {
            "nonempty_count": sum(count > 0 for count in returned_counts),
            "nonempty_rate": _ratio(sum(count > 0 for count in returned_counts), len(examples)),
            "mean_returned": mean(returned_counts),
            "no_shared_index_token_count": no_overlap_count,
            "no_shared_index_token_rate": _ratio(no_overlap_count, len(examples)),
        },
        "proxy_recall": {
            "table_all_recall": _ratio(table_all_hits, table_count),
            "column_recall": _ratio(column_hits, column_count),
            "join_column_recall": _ratio(join_column_hits, join_column_count),
            "column_count": column_count,
            "join_column_count": join_column_count,
        },
        "details": details,
    }


def diagnostics_index_ids(
    examples: list[ValidationExample],
    ids: set[str],
) -> list[ValidationExample]:
    selected = [example for example in examples if example.id in ids]
    if {example.id for example in selected} != ids:
        raise ValueError("retrieval diagnostics index contains unknown example IDs")
    return selected
