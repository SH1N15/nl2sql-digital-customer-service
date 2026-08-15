from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import sqlglot
from sqlglot import exp

from nl2sql.models import SchemaCatalog
from nl2sql.query_plan import QueryPlan
from nl2sql.retrieval import (
    TABLE_ALIASES,
    EntityMapping,
    FewShotRetriever,
    SchemaHint,
    SchemaLinker,
    ValueEntry,
    ValueGrounder,
    table_aliases_for,
)
from nl2sql.semantic import SemanticCatalog

PROMPT_VERSION = "baseline-v1"

SYSTEM_INSTRUCTIONS = """You are a precise Text-to-SQL compiler.
Return exactly one SQLite SELECT statement and nothing else.
Use only tables and columns present in the supplied DDL.
Never use INSERT, UPDATE, DELETE, CREATE, DROP, ALTER, PRAGMA, or multiple statements.
Preserve the requested projection, filters, ordering, limits, and boolean precedence.
Use double quotes for identifiers when needed, especially identifiers beginning with a digit.
Use single quotes only for literal values, never for column names.
"""

RETRIEVED_PROMPT_VERSION = "retrieved-v3-competition"
STRICT_RETRIEVED_PROMPT_VERSION = "retrieved-v4-strict-sql"
GROUNDED_RETRIEVED_PROMPT_VERSION = "retrieved-v4-predicate-grounding"
STRUCTURED_RETRIEVED_PROMPT_VERSION = "retrieved-v4-structure-aware"
LINKED_RETRIEVED_PROMPT_VERSION = "retrieved-v5-schema-linked"
COMPACT_LINKED_RETRIEVED_PROMPT_VERSION = "retrieved-v18-question-intent-linked"
SEMANTIC_PLAN_PROMPT_VERSION = "semantic-plan-v4-computer-family"

_STANDALONE_DOMAIN_ALIASES = {
    "air_conditioner": ("空调",),
    "desktop_computer": ("台式机", "台式电脑", "电脑主机", "主机"),
    "digital_camera": ("相机", "摄影", "卡片机", "微单", "单反"),
    "electric_vehicle": ("电动车", "电动自行车"),
    "headphones": ("耳机",),
}
_LAPTOP_ALIASES = ("笔记本", "笔记本电脑", "游戏本", "游戏笔记本")
_GENERIC_COMPUTER_ALIASES = ("电脑", "计算机")
_TRANSACTION_MARKERS = (
    "销售",
    "销量",
    "渠道",
    "促销",
    "交易",
    "业务日期",
    "库存",
    "仓库",
    "吊牌价",
    "券后价",
    "成交价",
    "成交均价",
    "最低成交价",
    "最高成交价",
)
_COMPUTER_JOIN_TABLES = {
    "computer_join_config",
    "computer_join_main",
    "computer_join_price",
}
_FIELD_NOISE = re.compile(r"[^a-z0-9\u4e00-\u9fff]+")
_FIELD_UNIT_SUFFIXES = ("ghz", "mhz", "tops", "wh", "nit", "ms", "gb")

RETRIEVED_SYSTEM_INSTRUCTIONS = (
    SYSTEM_INSTRUCTIONS
    + """
For list, comparison, or "有哪些/哪些/列出来" requests, include identifying columns
that let a user identify each row (brand, series, model, model name, or SKU when present),
in addition to explicitly requested attributes. Do not add arbitrary filter or sorting
columns solely because they appear in WHERE or ORDER BY.
Do not add IS NOT NULL predicates unless the question explicitly asks for non-null,
existing, or recorded values.
Use database enum values exactly. Capability or presence wording such as
支持、有、带有、具备 usually maps a boolean field to '是'.
Use LIKE '%value%' for semantic containment or scene wording such as "适合某场景",
"包含某内容", or "相关的", and use equality for an explicitly named enum value.
Treat examples as schema and annotation references, not as text to copy blindly.
"""
)

STRICT_RETRIEVED_SYSTEM_INSTRUCTIONS = (
    RETRIEVED_SYSTEM_INSTRUCTIONS
    + """
Emit one complete, compact, single-line SQL statement. Never emit Markdown,
comments, explanations, or an unfinished clause.
Do not add ORDER BY unless the question explicitly asks for ranking, sorting,
top/bottom, newest/oldest, highest/lowest, maximum/minimum, or an extreme row.
Do not add LIMIT unless the question requests a count of rows or an extreme row.
Prefer a direct single-table SELECT when it can answer the question; do not add
a JOIN, subquery, CTE, DISTINCT, GROUP BY, or HAVING without semantic necessity.
Every projected column and predicate must be justified by the question, except
the identifying columns explicitly allowed above.
"""
)

GROUNDED_RETRIEVED_SYSTEM_INSTRUCTIONS = (
    RETRIEVED_SYSTEM_INSTRUCTIONS
    + """
Before writing SQL, ground every requested condition to an exact table, column,
operator, and literal, then output only SQL. For each numeric value, use its unit
and nearby noun to choose the exact schema column; never substitute a related
specification column. Treat the supplied relevant-value hints as authoritative
table/column/value mappings when the question contains that value or an obvious
surface form of it. Preserve the database value's exact spelling and type.
Check that all predicate columns belong to the selected table or a necessary
joined table. Inclusive lower-bound wording such as at least, not less than,
reach, or N or above must use >=. In Chinese, 以上, 及以上, 至少, 不少于,
不低于, and 达到 are inclusive and must use >=. Inclusive upper-bound wording
such as at most, not more than, or N or below must use <=. In Chinese, 以下,
及以下, 至多, 不超过, and 不高于 are inclusive and must use <=. Use > or < only
when the wording is strictly greater or strictly less, such as 超过, 高于, 大于,
低于, or 小于. Never replace an inequality with =.
"""
)

LINKED_RETRIEVED_SYSTEM_INSTRUCTIONS = (
    GROUNDED_RETRIEVED_SYSTEM_INSTRUCTIONS
    + """
Use the ranked schema links as navigation hints, while treating the full DDL as
the authority. Prefer high-ranked predicate and projection columns. Include an
identifying column only when the question requests rows rather than an aggregate.
For multi-table queries, use only declared ID/SKU relationships and qualify every
ambiguous column.
"""
)

COMPACT_LINKED_SYSTEM_INSTRUCTIONS = (
    GROUNDED_RETRIEVED_SYSTEM_INSTRUCTIONS
    + """
Use the ranked schema links as navigation hints and the supplied DDL as the
authority. The DDL contains every column for a bounded set of routed tables.
Never invent an omitted table or column. For multi-table queries, use only
declared ID/SKU relationships and qualify every ambiguous column.
For explicit laptop questions, use the standalone laptop table for product
specifications, price and comparisons. For generic 电脑 or 计算机 questions, use
the computer_join_* business family and never invent a table named computer:
prefer computer_join_main for identity, specifications, 官方指导价 and 显卡型号;
join computer_join_config or computer_join_price only when their fields are
requested, using one of the supplied exact declared join keys. Use the standalone
desktop_computer table only for explicit 台式机/台式电脑 questions. Never mix these
table families. If the question gives an alphanumeric catalog component such as
4050, i7, Wi-Fi 6, or USB-C and a relevant-value hint is longer, prefer equality
with the canonical full hinted value. Use LIKE only when the question explicitly
asks for component containment. Never compare a partial component to an unrelated
column or apply this rule to numeric measures, IDs, titles, status, inventory, or
transaction fields.
For usage-scene or target-audience wording, use contains with a complete
component that exists in the relevant 适用场景 or 适用人群 catalog values instead
of copying a longer natural-language phrase. For example, a child bedroom
request uses 卧室 when that component exists in 适用场景.
Do not split descriptive modifiers such as child in child bedroom into separate
AND predicates unless each predicate is an independently requested catalog
component for that same field.
Ground product-category adjectives to the field whose catalog values express
that category. For example, wireless or Bluetooth headphones constrain
连接方式; wireless does not imply 无线充电支持 and is not a 佩戴方式.
For generic computer recommendations, do not project configuration fields such
as memory totals or drive-slot capacities unless the question requests them. If
such a field is requested, select it from computer_join_config through an exact
declared join key; never attach a configuration column to computer_join_main.
For a comparison, return one row per named product with its identifier and every
requested comparison field. Do not turn the comparison itself into a filter unless
the user explicitly asks to keep only products satisfying that relation.
For recommendations and filtered product lists, project the identifier, requested
answer fields, and the predicate or ordering fields needed to explain eligibility
and ranking. Do not project unrelated schema fields.
"""
)

SEMANTIC_PLAN_SYSTEM_INSTRUCTIONS = """You are a precise Text-to-QueryPlan compiler.
Return exactly one compact JSON object and nothing else. Never return SQL or Markdown.
Use only the supplied table IDs, column IDs and join edge IDs.
Preserve the requested projection, predicates, boolean precedence, aggregation,
grouping, ordering and limit. Do not invent identifiers or values.
The JSON version must be query-plan-v1. Omitted optional fields use their defaults.
Treat supplied entity/value mappings as canonical predicate literals. When a named
product is written as brand followed by model, filter the model column with the
mapped model suffix; do not copy the brand into the model literal or add a brand
predicate unless the question independently requests one.
For explicit laptop questions, use exactly the standalone laptop family unless
sales/channel/configuration facts require computer_join_*. For generic 电脑 or
计算机 questions, use computer_join_* and never invent a computer table. Prefer
computer_join_main when it already contains the requested fields, and use supplied
declared join edges for configuration or transaction fields. Explicit 台式机 uses
desktop_computer. Never combine these table families.
Select only columns explicitly requested or needed by predicates, grouping or
ordering. Never emit a full-table projection. For recommendations select at most
three useful output columns; for detailed specifications select at most eight.
"""


class PromptBuilder(Protocol):
    @property
    def version(self) -> str: ...

    def build(self, question: str) -> tuple[str, str]: ...


@dataclass(frozen=True)
class BaselinePromptBuilder:
    catalog: SchemaCatalog
    version: str = PROMPT_VERSION

    def build(self, question: str) -> tuple[str, str]:
        prompt = f"""SQL dialect: SQLite

Database DDL:
{self.catalog.ddl.strip()}

Natural-language question:
{question.strip()}

Output only the SQL statement."""
        return SYSTEM_INSTRUCTIONS, prompt


@dataclass(frozen=True)
class RetrievedPromptBuilder:
    catalog: SchemaCatalog
    retriever: FewShotRetriever
    value_grounder: ValueGrounder
    top_k: int = 4
    version: str = RETRIEVED_PROMPT_VERSION

    def build(self, question: str) -> tuple[str, str]:
        examples = self.retriever.retrieve(question, top_k=self.top_k)
        example_text = "\n\n".join(
            f"Example question:\n{item.example.query}\nExample SQL:\n{item.example.sql}"
            for item in examples
        )
        value_hints = self.value_grounder.hints(question)
        value_text = "\n".join(
            f'- "{item.table}"."{item.column}" has value {item.value!r}' for item in value_hints
        )
        if not value_text:
            value_text = "(no high-confidence value matches)"

        prompt = f"""SQL dialect: SQLite

Database DDL:
{self.catalog.ddl.strip()}

Retrieved development examples:
{example_text or "(none)"}

Relevant values found in the sample database:
{value_text}

Natural-language question:
{question.strip()}

Output only the SQL statement."""
        return RETRIEVED_SYSTEM_INSTRUCTIONS, prompt


@dataclass(frozen=True)
class StrictRetrievedPromptBuilder(RetrievedPromptBuilder):
    version: str = STRICT_RETRIEVED_PROMPT_VERSION

    def build(self, question: str) -> tuple[str, str]:
        _, prompt = super().build(question)
        return STRICT_RETRIEVED_SYSTEM_INSTRUCTIONS, prompt


@dataclass(frozen=True)
class GroundedRetrievedPromptBuilder(RetrievedPromptBuilder):
    version: str = GROUNDED_RETRIEVED_PROMPT_VERSION

    def build(self, question: str) -> tuple[str, str]:
        _, prompt = super().build(question)
        return GROUNDED_RETRIEVED_SYSTEM_INSTRUCTIONS, prompt


@dataclass(frozen=True)
class StructuredRetrievedPromptBuilder(RetrievedPromptBuilder):
    version: str = STRUCTURED_RETRIEVED_PROMPT_VERSION


@dataclass(frozen=True)
class LinkedRetrievedPromptBuilder(RetrievedPromptBuilder):
    version: str = LINKED_RETRIEVED_PROMPT_VERSION

    def build(self, question: str) -> tuple[str, str]:
        examples = self.retriever.retrieve(question, top_k=self.top_k)
        example_text = "\n\n".join(
            f"Example question:\n{item.example.query}\nExample SQL:\n{item.example.sql}"
            for item in examples
        )
        value_hints = self.value_grounder.hints(question)
        value_text = (
            "\n".join(
                f'- "{item.table}"."{item.column}" has value {item.value!r}' for item in value_hints
            )
            or "(no high-confidence value matches)"
        )

        linker = SchemaLinker(self.catalog)
        schema_hints = linker.link(question, value_hints=value_hints)
        schema_text = (
            "\n".join(
                f'- "{item.table}"."{item.column}" '
                f"score={item.score:.2f} reasons={','.join(item.reasons) or 'table'}"
                for item in schema_hints
            )
            or "(no high-confidence schema links)"
        )
        join_text = (
            "\n".join(
                f"- {item}" for item in linker.join_hints({hint.table for hint in schema_hints})
            )
            or "(no join expansion suggested)"
        )

        prompt = f"""SQL dialect: SQLite

Database DDL:
{self.catalog.ddl.strip()}

Ranked schema links:
{schema_text}

Relevant values found in the sample database:
{value_text}

Declared join hints:
{join_text}

Retrieved development examples:
{example_text or "(none)"}

Natural-language question:
{question.strip()}

Output only the SQL statement."""
        return LINKED_RETRIEVED_SYSTEM_INSTRUCTIONS, prompt


def _render_selected_schema(
    catalog: SchemaCatalog,
    schema_hints: list[SchemaHint],
    *,
    max_tables: int = 3,
    fallback_tables: tuple[str, ...] = (),
    preferred_tables: tuple[str, ...] = (),
    required_tables: tuple[str, ...] = (),
) -> tuple[str, set[str]]:
    table_scores: dict[str, float] = {}
    structural_signal = False
    for hint in schema_hints:
        value_only = set(hint.reasons) <= {"exact-value", "sample-value"}
        if not value_only:
            structural_signal = True
        table_scores[hint.table] = max(table_scores.get(hint.table, 0.0), hint.score)
    route_is_ambiguous = not structural_signal
    best_score = max(table_scores.values(), default=0.0)
    if sum(score >= best_score * 0.9 for score in table_scores.values()) >= 4:
        route_is_ambiguous = True
    ranked_tables = sorted(table_scores.items(), key=lambda item: (-item[1], item[0]))
    available_tables = {table.name for table in catalog.tables}
    selected_tables = {table for table in preferred_tables if table in available_tables}
    if not selected_tables and not route_is_ambiguous:
        selected_tables = {
            table
            for table, _score in ranked_tables[:max_tables]
            if _score >= max(1.0, best_score * 0.35)
        }
    if not selected_tables:
        selected_tables = {table for table in fallback_tables if table in available_tables}
    if not selected_tables and ranked_tables:
        selected_tables = {ranked_tables[0][0]}
    if not selected_tables and catalog.tables:
        selected_tables = {catalog.tables[0].name}
    if selected_tables and selected_tables <= _COMPUTER_JOIN_TABLES:
        selected_tables = _COMPUTER_JOIN_TABLES & available_tables
    required = {table for table in required_tables if table in available_tables}
    selected_tables = selected_tables | required
    if len(selected_tables) > max_tables:
        optional = selected_tables - required
        selected_tables = required | set(sorted(optional)[: max(0, max_tables - len(required))])

    statements: list[str] = []
    for table in catalog.tables:
        if table.name not in selected_tables:
            continue
        columns = []
        for column in table.columns:
            name = column.name.replace('"', '""')
            declared_type = column.declared_type.strip() or "TEXT"
            nullable = "" if column.nullable else " NOT NULL"
            columns.append(f'  "{name}" {declared_type}{nullable}')
        table_name = table.name.replace('"', '""')
        statements.append(f'CREATE TABLE "{table_name}" (\n' + ",\n".join(columns) + "\n);")
    return "\n\n".join(statements), selected_tables


def _explicit_table_route(
    question: str,
    catalog: SchemaCatalog,
    *,
    value_hints: Sequence[ValueEntry] = (),
) -> tuple[str, ...]:
    """Route explicit product domains without using training labels or IDs."""

    lowered = question.lower()
    explicit_domains = tuple(
        table
        for table, aliases in _STANDALONE_DOMAIN_ALIASES.items()
        if any(alias in lowered for alias in aliases)
    )
    if explicit_domains:
        return explicit_domains
    configured_domains = tuple(
        table.name
        for table in catalog.tables
        if table.name in catalog.table_aliases
        and any(alias.lower() in lowered for alias in table_aliases_for(catalog, table.name))
    )
    if configured_domains:
        return configured_domains
    hinted_tables = {hint.table for hint in value_hints}
    laptop_entity_hint = "laptop" in hinted_tables and bool(hinted_tables & _COMPUTER_JOIN_TABLES)
    laptop_wording = any(alias in lowered for alias in _LAPTOP_ALIASES)
    if not laptop_wording and any(alias in lowered for alias in _GENERIC_COMPUTER_ALIASES):
        return tuple(sorted(_COMPUTER_JOIN_TABLES))
    if laptop_wording or laptop_entity_hint:
        normalized_question = _FIELD_NOISE.sub("", lowered)
        laptop_columns = (
            {
                _normalized_field_surface(column.name)
                for column in catalog.table_map.get("laptop", ()).columns
            }
            if "laptop" in catalog.table_map
            else set()
        )
        join_columns = {
            _normalized_field_surface(column.name)
            for table in catalog.tables
            if table.name in _COMPUTER_JOIN_TABLES
            for column in table.columns
        }
        laptop_matches = {
            column
            for column in laptop_columns
            if len(column) >= 4 and column in normalized_question
        }
        join_matches = {
            column for column in join_columns if len(column) >= 4 and column in normalized_question
        }
        laptop_match = (len(laptop_matches), sum(map(len, laptop_matches)))
        join_match = (len(join_matches), sum(map(len, join_matches)))
        if (
            any(marker in lowered for marker in _TRANSACTION_MARKERS)
            or "配置里" in lowered
            or "对应的配置" in lowered
            or (join_match > (0, 0) and laptop_match == (0, 0))
        ):
            return tuple(sorted(_COMPUTER_JOIN_TABLES))
        return ("laptop",)
    return ()


def _normalized_field_surface(column: str) -> str:
    normalized = _FIELD_NOISE.sub("", column.lower())
    for suffix in _FIELD_UNIT_SUFFIXES:
        if normalized.endswith(suffix):
            return normalized[: -len(suffix)]
    return normalized


def _retrieved_table_route(
    catalog: SchemaCatalog,
    examples: list[object],
    *,
    max_tables: int = 3,
) -> tuple[str, ...]:
    """Choose bounded fallback tables from already-approved few-shot SQL."""

    available_tables = {table.name for table in catalog.tables}
    votes: Counter[str] = Counter()
    first_rank: dict[str, int] = {}
    for rank, item in enumerate(examples):
        example = getattr(item, "example", None)
        sql = getattr(example, "sql", "")
        try:
            expression = sqlglot.parse_one(sql, read="sqlite")
        except sqlglot.errors.ParseError:
            continue
        tables = {
            table.name for table in expression.find_all(exp.Table) if table.name in available_tables
        }
        for table in tables:
            votes[table] += 1
            first_rank.setdefault(table, rank)
    ranked = sorted(votes, key=lambda table: (-votes[table], first_rank[table], table))
    return tuple(ranked[:max_tables])


@dataclass(frozen=True)
class CompactLinkedRetrievedPromptBuilder(RetrievedPromptBuilder):
    """Linked prompt that keeps every column for only the best-matching tables."""

    version: str = COMPACT_LINKED_RETRIEVED_PROMPT_VERSION

    def build(self, question: str) -> tuple[str, str]:
        return self._build(question)

    def build_for_sql(self, question: str, sql: str) -> tuple[str, str]:
        """Build a compact prompt that can represent the supervised SQL target.

        Error-mined rows can expose a table-routing mistake. Their retrieved
        examples may therefore select a different table family than the Gold
        SQL. During SFT construction the target tables are authoritative; at
        inference time ``build`` retains the normal question-only routing.
        """
        try:
            expression = sqlglot.parse_one(sql, read="sqlite")
        except sqlglot.errors.SqlglotError:
            required_tables: tuple[str, ...] = ()
        else:
            available = {table.name for table in self.catalog.tables}
            required_tables = tuple(
                sorted(
                    {
                        table.name
                        for table in expression.find_all(exp.Table)
                        if table.name in available
                    }
                )
            )
        return self._build(question, required_tables=required_tables)

    def _build(
        self,
        question: str,
        *,
        required_tables: tuple[str, ...] = (),
    ) -> tuple[str, str]:
        examples = self.retriever.retrieve(question, top_k=min(self.top_k, 3))
        example_text = "\n\n".join(
            f"Example question:\n{item.example.query}\nExample SQL:\n{item.example.sql}"
            for item in examples
        )
        value_hints = self.value_grounder.hints(question)
        preferred_tables = _explicit_table_route(
            question,
            self.catalog,
            value_hints=value_hints,
        )
        displayed_value_hints = [
            item for item in value_hints if not preferred_tables or item.table in preferred_tables
        ]
        value_text = (
            "\n".join(
                f'- "{item.table}"."{item.column}" has value {item.value!r}'
                for item in displayed_value_hints[:8]
            )
            or "(no high-confidence value matches)"
        )

        linker = SchemaLinker(self.catalog)
        all_schema_hints = linker.link(
            question,
            value_hints=value_hints,
            limit=sum(len(table.columns) for table in self.catalog.tables),
        )
        schema_ddl, selected_tables = _render_selected_schema(
            self.catalog,
            all_schema_hints,
            max_tables=max(3, len(required_tables)),
            fallback_tables=_retrieved_table_route(self.catalog, examples),
            preferred_tables=preferred_tables,
            required_tables=required_tables,
        )
        displayed_hints = all_schema_hints[:16]
        schema_text = (
            "\n".join(
                f'- "{item.table}"."{item.column}" '
                f"score={item.score:.2f} reasons={','.join(item.reasons) or 'table'}"
                for item in displayed_hints
            )
            or "(no high-confidence schema links; retrieved-example routing is active)"
        )
        join_text = (
            "\n".join(f"- {item}" for item in linker.join_hints(selected_tables))
            or "(no join expansion suggested)"
        )

        prompt = f"""SQL dialect: SQLite

Authoritative schema for the selected tables:
{schema_ddl}

Ranked schema links:
{schema_text}

Relevant values found in the sample database:
{value_text}

Declared join hints:
{join_text}

Retrieved development examples:
{example_text or "(none)"}

Natural-language question:
{question.strip()}

Output only the SQL statement."""
        return COMPACT_LINKED_SYSTEM_INSTRUCTIONS, prompt


@dataclass(frozen=True)
class SemanticPlanPromptBuilder:
    catalog: SchemaCatalog
    semantic_catalog: SemanticCatalog
    retriever: FewShotRetriever
    value_grounder: ValueGrounder
    example_plans: dict[str, QueryPlan]
    top_k: int = 2
    version: str = SEMANTIC_PLAN_PROMPT_VERSION

    def build(self, question: str) -> tuple[str, str]:
        value_hints = self.value_grounder.hints(question)
        entity_mappings = self.value_grounder.identifier_mappings(question)
        linker = SchemaLinker(self.catalog)
        schema_hints = linker.link(
            question,
            value_hints=value_hints,
            limit=sum(len(table.columns) for table in self.catalog.tables),
        )
        selected_names = _select_semantic_plan_tables(question, schema_hints)
        selected_ids = {
            table.id for table in self.semantic_catalog.tables if table.name in selected_names
        }
        selected_column_ids = _select_semantic_plan_column_ids(
            self.semantic_catalog,
            selected_ids,
            schema_hints,
            value_hints,
            entity_mappings,
        )
        schema_text = _render_semantic_plan_schema(
            self.semantic_catalog, selected_ids, selected_column_ids
        )

        column_ids = {
            (table.name, column.name): column.id
            for table in self.semantic_catalog.tables
            for column in table.columns
        }
        ranked_text = (
            "\n".join(
                f"- {column_ids[(item.table, item.column)]} score={item.score:.1f}"
                for item in schema_hints[:20]
                if column_ids.get((item.table, item.column)) in selected_column_ids
            )
            or "(none)"
        )
        value_text = (
            "\n".join(
                f"- {column_ids[(item.table, item.column)]}={item.value!r}"
                for item in value_hints[:8]
                if column_ids.get((item.table, item.column)) in selected_column_ids
            )
            or "(none)"
        )
        entity_text = (
            "\n".join(
                f"- {column_ids[(item.table, item.column)]}={item.value!r} "
                f"(model suffix after brand {item.brand!r})"
                for item in entity_mappings
                if column_ids.get((item.table, item.column)) in selected_column_ids
            )
            or "(none)"
        )

        examples = []
        for item in self.retriever.retrieve(question, top_k=max(8, self.top_k * 3)):
            plan = self.example_plans.get(item.example.id)
            if plan is None:
                continue
            examples.append(
                "Question: "
                + item.example.query
                + "\nPlan: "
                + json.dumps(
                    plan.model_dump(mode="json", exclude_defaults=True, exclude_none=True),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            )
            if len(examples) >= self.top_k:
                break

        prompt = f"""Semantic schema:
{schema_text}

Ranked column IDs:
{ranked_text}

Grounded values:
{value_text}

Entity/value mappings:
{entity_text}

Retrieved plan examples:
{chr(10).join(examples) or "(none)"}

QueryPlan fields:
table_ids, join_edge_ids, select, where, group_by, having, order_by, limit, distinct.
Expression fields: column_id, coalesce_column_ids, aggregate, distinct, cast,
transforms, wildcard, output_alias. Predicate operators: eq, ne, gt, gte, lt,
lte, contains, not_contains, starts_with, ends_with, in, not_in, between,
not_between, is_null, is_not_null. Predicate groups use logic, predicates, groups.

Natural-language question:
{question.strip()}

Output only one compact QueryPlan JSON object."""
        return SEMANTIC_PLAN_SYSTEM_INSTRUCTIONS, prompt


def _select_semantic_plan_tables(question: str, schema_hints: list[SchemaHint]) -> set[str]:
    lowered = question.lower()
    unambiguous_domains = {
        "air_conditioner",
        "desktop_computer",
        "digital_camera",
        "electric_vehicle",
        "headphones",
    }
    domain_matches = {
        table
        for table in unambiguous_domains
        if any(alias.lower() in lowered for alias in TABLE_ALIASES.get(table, ()))
    }
    if domain_matches:
        return domain_matches

    join_tables = {
        "computer_join_config",
        "computer_join_main",
        "computer_join_price",
    }
    if any(alias in lowered for alias in _LAPTOP_ALIASES):
        transactional_markers = (
            "销售",
            "销量",
            "渠道",
            "库存",
            "促销",
            "零售",
            "交易",
            "下单",
            "订单",
        )
        if any(marker in lowered for marker in transactional_markers):
            return join_tables
        return {"laptop"}
    if any(alias in lowered for alias in _GENERIC_COMPUTER_ALIASES):
        return join_tables

    reason_weights = {
        "exact-value": 40.0,
        "sample-value": 10.0,
        "exact-column": 100.0,
        "column-token": 20.0,
    }
    table_scores: dict[str, float] = {}
    for hint in schema_hints:
        score = sum(reason_weights.get(reason, 0.0) for reason in hint.reasons)
        if score:
            table_scores[hint.table] = table_scores.get(hint.table, 0.0) + score
    ranked = sorted(table_scores, key=lambda table: (-table_scores[table], table))
    if not ranked:
        return set()
    best_score = table_scores[ranked[0]]
    selected = {table for table in ranked[:3] if table_scores[table] >= best_score * 0.75}
    if selected & join_tables:
        selected.update(join_tables)
        selected.discard("laptop")
    return selected


def _render_semantic_plan_schema(
    catalog: SemanticCatalog,
    selected_table_ids: set[str],
    selected_column_ids: set[str],
) -> str:
    lines: list[str] = []
    for table in catalog.tables:
        if table.id not in selected_table_ids:
            continue
        lines.append(f"TABLE {table.id}={table.name}")
        for column in table.columns:
            if column.id not in selected_column_ids:
                continue
            suffix = f":{column.unit}" if column.unit else ""
            lines.append(
                f"  {column.id}={column.name}:{column.declared_type}:{column.role}{suffix}"
            )
    for edge in catalog.joins:
        if {edge.left_table_id, edge.right_table_id} <= selected_table_ids:
            lines.append(
                f"JOIN {edge.id}={edge.left_column_id}={edge.right_column_id}:{edge.grain}"
            )
    return "\n".join(lines) or "(no confident schema route)"


def _select_semantic_plan_column_ids(
    catalog: SemanticCatalog,
    selected_table_ids: set[str],
    schema_hints: list[SchemaHint],
    value_hints: list[ValueEntry],
    entity_mappings: list[EntityMapping] | None = None,
    *,
    max_ranked_columns: int = 64,
) -> set[str]:
    table_ids = {table.name: table.id for table in catalog.tables}
    column_ids = {
        (table.name, column.name): column.id for table in catalog.tables for column in table.columns
    }
    selected: set[str] = set()
    for hint in schema_hints:
        column_id = column_ids.get((hint.table, hint.column))
        if (
            column_id is not None
            and table_ids[hint.table] in selected_table_ids
            and len(selected) < max_ranked_columns
        ):
            selected.add(column_id)
    for hint in value_hints:
        column_id = column_ids.get((hint.table, hint.column))
        if column_id is not None and table_ids[hint.table] in selected_table_ids:
            selected.add(column_id)
    for mapping in entity_mappings or []:
        column_id = column_ids.get((mapping.table, mapping.column))
        if column_id is not None and table_ids[mapping.table] in selected_table_ids:
            selected.add(column_id)
    for table in catalog.tables:
        if table.id in selected_table_ids:
            selected.update(column.id for column in table.columns if column.role == "identifier")
    for edge in catalog.joins:
        if {edge.left_table_id, edge.right_table_id} <= selected_table_ids:
            selected.update((edge.left_column_id, edge.right_column_id))
    return selected


@dataclass(frozen=True)
class RepairPromptBuilder:
    catalog: SchemaCatalog
    previous_sql: str
    validation_errors: list[str]
    version: str = "repair-v1"

    def build(self, question: str) -> tuple[str, str]:
        instructions = (
            SYSTEM_INSTRUCTIONS
            + """
The previous attempt failed validation. Correct its table and column choices using the DDL.
Preserve the user's requested semantics. Do not explain the correction.
"""
        )
        error_text = "\n".join(f"- {error}" for error in self.validation_errors)
        prompt = f"""SQL dialect: SQLite

Database DDL:
{self.catalog.ddl.strip()}

Natural-language question:
{question.strip()}

Previous SQL:
{self.previous_sql.strip() or "(no SQL was returned)"}

Validation errors:
{error_text}

Output only the corrected SQL statement."""
        return instructions, prompt
