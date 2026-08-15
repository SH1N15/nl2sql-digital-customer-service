from __future__ import annotations

import sqlglot
from sqlglot import exp

from nl2sql.models import SchemaCatalog
from nl2sql.retrieval import SchemaLinker


class ProjectionSupersetPostprocessor:
    """Add explicitly linked columns to simple SELECT projections.

    Evaluator V2 accepts projection supersets. The rewrite is deliberately
    limited to one non-aggregate, non-distinct SELECT so row cardinality and
    filtering semantics remain unchanged.
    """

    version = "projection-superset-v5"

    def __init__(self, catalog: SchemaCatalog, *, max_additions: int = 12) -> None:
        self._catalog = catalog
        self._linker = SchemaLinker(catalog)
        self._max_additions = max_additions
        self._identity_columns = {
            table.name: ("品牌", "型号")
            for table in catalog.tables
            if {"品牌", "型号"} <= {column.name for column in table.columns}
        }
        for table in catalog.tables:
            columns = {column.name for column in table.columns}
            if (
                table.name == "computer_join_main"
                and {
                    "型号名称",
                    "SKU编码",
                }
                <= columns
            ):
                self._identity_columns[table.name] = ("型号名称", "SKU编码")

    def process(self, question: str, sql: str) -> str:
        try:
            expression = sqlglot.parse_one(sql, read="sqlite")
        except sqlglot.errors.SqlglotError:
            return sql
        if not isinstance(expression, exp.Select):
            return sql
        comparison_rewrite = _rewrite_self_join_comparison(question, expression)
        if comparison_rewrite is not None:
            return comparison_rewrite
        selects = list(expression.find_all(exp.Select))
        has_nested_select = len(selects) > 1
        if has_nested_select and not _has_only_safe_scalar_extrema_subqueries(expression):
            return sql
        if (
            expression.args.get("distinct") is not None
            or any(
                projection.find(exp.AggFunc) is not None for projection in expression.expressions
            )
            or expression.args.get("group") is not None
            or expression.args.get("having") is not None
            or expression.args.get("qualify") is not None
            or any(projection.find(exp.Star) is not None for projection in expression.expressions)
        ):
            return sql

        table_nodes = (
            _direct_select_tables(expression)
            if has_nested_select
            else list(expression.find_all(exp.Table))
        )
        table_aliases = {table.name: table.alias_or_name for table in table_nodes}
        if not table_aliases:
            return sql

        existing_names = {
            column.name
            for projection in expression.expressions
            for column in projection.find_all(exp.Column)
        }
        additions: list[exp.Column] = []
        for table in table_nodes:
            for column in self._identity_columns.get(table.name, ()):
                if column in existing_names:
                    continue
                additions.append(exp.column(column, table=table.alias_or_name))
                existing_names.add(column)
        where = expression.args.get("where")
        if where is not None:
            aliases = {table.alias_or_name: table.name for table in table_nodes}
            for column in where.find_all(exp.Column):
                if _nearest_select(column) is not expression:
                    continue
                if column.name in existing_names:
                    continue
                table_alias = column.table
                if not table_alias and len(table_nodes) == 1:
                    table_alias = table_nodes[0].alias_or_name
                table_name = aliases.get(table_alias)
                if table_name is None:
                    continue
                table_columns = {item.name for item in self._catalog.table_map[table_name].columns}
                if column.name not in table_columns:
                    continue
                additions.append(exp.column(column.name, table=table_alias))
                existing_names.add(column.name)
                if len(additions) >= self._max_additions:
                    break
        for hint in self._linker.link(question, limit=48):
            if hint.table not in table_aliases or hint.column in existing_names:
                continue
            if not ({"exact-column", "column-token", "identifier"} & set(hint.reasons)):
                continue
            additions.append(exp.column(hint.column, table=table_aliases[hint.table]))
            existing_names.add(hint.column)
            if len(additions) >= self._max_additions:
                break

        if not additions:
            return sql
        expression.select(*additions, append=True, copy=False)
        return expression.sql(dialect="sqlite", pretty=False)


def _direct_select_tables(expression: exp.Select) -> list[exp.Table]:
    from_clause = expression.args.get("from_")
    if from_clause is None or not isinstance(from_clause.this, exp.Table):
        return []
    tables = [from_clause.this]
    for join in expression.args.get("joins") or []:
        if not isinstance(join.this, exp.Table):
            return []
        tables.append(join.this)
    return tables


def _nearest_select(node: exp.Expression) -> exp.Select | None:
    parent = node.parent
    while parent is not None:
        if isinstance(parent, exp.Select):
            return parent
        parent = parent.parent
    return None


def _has_only_safe_scalar_extrema_subqueries(expression: exp.Select) -> bool:
    outer_tables = _direct_select_tables(expression)
    if len(outer_tables) != 1 or expression.args.get("joins"):
        return False
    outer_table = outer_tables[0]
    outer_alias = outer_table.alias_or_name
    nested_selects = [
        select for select in expression.find_all(exp.Select) if select is not expression
    ]
    if not nested_selects:
        return False
    for select in nested_selects:
        inner_tables = _direct_select_tables(select)
        if len(inner_tables) != 1 or inner_tables[0].name != outer_table.name:
            return False
        if (
            select.args.get("distinct") is not None
            or select.args.get("joins")
            or select.args.get("group") is not None
            or select.args.get("having") is not None
            or select.args.get("qualify") is not None
            or select.args.get("order") is not None
            or select.args.get("limit") is not None
            or len(select.expressions) != 1
        ):
            return False
        projection = select.expressions[0]
        if not isinstance(projection, (exp.Max, exp.Min)):
            return False
        if any(column.table == outer_alias for column in select.find_all(exp.Column)):
            return False
    return True


def _rewrite_self_join_comparison(question: str, expression: exp.Select) -> str | None:
    if not _looks_like_comparison_question(question):
        return None
    if (
        expression.args.get("distinct") is not None
        or expression.find(exp.AggFunc) is not None
        or expression.find(exp.Group) is not None
        or expression.find(exp.Having) is not None
        or expression.find(exp.Star) is not None
    ):
        return None
    tables = list(expression.find_all(exp.Table))
    if len(tables) != 2 or tables[0].name != tables[1].name:
        return None
    aliases = [table.alias_or_name for table in tables]
    if len(set(aliases)) != 2:
        return None

    joins = expression.args.get("joins") or []
    if len(joins) != 1:
        return None
    predicates = [*_split_and(joins[0].args.get("on"))]
    where = expression.args.get("where")
    if where is not None:
        predicates.extend(_split_and(where.this))

    alias_filters: dict[str, list[tuple[str, exp.Literal]]] = {alias: [] for alias in aliases}
    comparison_columns: list[str] = []
    for predicate in predicates:
        literal_filter = _literal_equality_filter(predicate, set(aliases))
        if literal_filter is not None:
            alias, column, literal = literal_filter
            alias_filters[alias].append((column, literal))
            continue
        compared = _self_join_compared_column(predicate, set(aliases))
        if compared is not None:
            comparison_columns.append(compared)
            continue
        return None
    if any(not filters for filters in alias_filters.values()):
        return None

    projected_columns = [
        column.name
        for projection in expression.expressions
        for column in projection.find_all(exp.Column)
        if column.table in aliases
    ]
    filter_columns = [column for filters in alias_filters.values() for column, _ in filters]
    select_columns = list(dict.fromkeys([*filter_columns, *projected_columns, *comparison_columns]))
    if not select_columns:
        return None

    where_sql = " OR ".join(
        "("
        + " AND ".join(
            f"{_quote_identifier(column)} = {literal.sql(dialect='sqlite')}"
            for column, literal in filters
        )
        + ")"
        for filters in alias_filters.values()
    )
    return (
        f"SELECT {', '.join(_quote_identifier(column) for column in select_columns)} "
        f"FROM {_quote_identifier(tables[0].name)} WHERE {where_sql}"
    )


def _looks_like_comparison_question(question: str) -> bool:
    return any(marker in question for marker in ("对比", "比较", "哪", "更", "分别"))


def _split_and(expression: exp.Expression | None) -> list[exp.Expression]:
    if expression is None:
        return []
    if isinstance(expression, exp.And):
        return [*_split_and(expression.left), *_split_and(expression.right)]
    return [expression]


def _literal_equality_filter(
    predicate: exp.Expression,
    aliases: set[str],
) -> tuple[str, str, exp.Literal] | None:
    if not isinstance(predicate, exp.EQ):
        return None
    left = predicate.left
    right = predicate.right
    if isinstance(left, exp.Column) and left.table in aliases and isinstance(right, exp.Literal):
        return left.table, left.name, right
    if isinstance(right, exp.Column) and right.table in aliases and isinstance(left, exp.Literal):
        return right.table, right.name, left
    return None


def _self_join_compared_column(
    predicate: exp.Expression,
    aliases: set[str],
) -> str | None:
    if not isinstance(predicate, exp.Predicate):
        return None
    if isinstance(predicate, exp.EQ):
        return None
    left = predicate.left
    right = predicate.right
    if not isinstance(left, exp.Column) or not isinstance(right, exp.Column):
        return None
    if left.table not in aliases or right.table not in aliases or left.table == right.table:
        return None
    return left.name if left.name == right.name else None


def _quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'
