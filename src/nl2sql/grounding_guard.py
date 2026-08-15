from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Protocol

import sqlglot
from sqlglot import exp

from nl2sql.models import SchemaCatalog
from nl2sql.retrieval import (
    BRAND_COLUMNS,
    CATALOG_COMPONENT_COLUMNS,
    IDENTIFYING_COLUMNS,
    MODEL_COLUMN_PRIORITY,
    SEMANTIC_COMPOUND_COLUMNS,
    TABLE_ALIASES,
    SchemaLinker,
    ValueGrounder,
    catalog_component_columns,
    catalog_semantic_columns,
)
from nl2sql.verification.sql import SqlVerifier

_ENTITY_SEGMENTS = re.compile(r"[、,，;；。!?！？]|和|与")
_NUMBER = r"-?\d+(?:\.\d+)?"
_UNIT = (
    r"(?:\s*(?:元|万|GB|TB|MB|GHz|MHz|Hz|nit|nits|mAh|Wh|km|kg|g|W|"
    r"瓦|小时|分钟|年|个|张|度|℃|%))?"
)
_LOWER_SUFFIX = re.compile(rf"(?P<value>{_NUMBER}){_UNIT}\s*(?:及)?以上", re.I)
_UPPER_SUFFIX = re.compile(rf"(?P<value>{_NUMBER}){_UNIT}\s*(?:及)?以下", re.I)
_LOWER_PREFIX = re.compile(
    rf"(?:至少|不低于|不少于|不小于|大于等于)\s*(?P<value>{_NUMBER})",
    re.I,
)
_UPPER_PREFIX = re.compile(
    rf"(?:至多|不超过|不高于|不大于)\s*(?P<value>{_NUMBER})",
    re.I,
)
_WITHIN_SUFFIX = re.compile(rf"(?P<value>{_NUMBER}){_UNIT}\s*以内", re.I)
_COMPOUND_VALUE_SEPARATOR = re.compile(r"[+＋/／、,，;；]")
_PLAIN_VERSION = re.compile(r"\d+(?:\.\d+)?")
_MISSING_VERSION_VALUES = frozenset(
    {"", "-", "--", "n/a", "na", "none", "null", "无", "未知", "不支持", "未标注", "暂无"}
)
_GENERIC_COMPUTER_TERMS = ("电脑", "计算机")
_EXPLICIT_COMPUTER_SUBDOMAINS = (
    "笔记本",
    "游戏本",
    "游戏笔记本",
    "台式机",
    "台式电脑",
    "电脑主机",
)
_COMPUTER_SOURCE_TABLES = frozenset({"computer", "desktop_computer", "laptop"})
_COMPUTER_JOIN_TABLES = frozenset(
    {"computer_join_main", "computer_join_config", "computer_join_price"}
)
_COMPUTER_MAIN_COLUMN_MAP = {
    "品牌": "品牌名称",
    "型号": "型号名称",
    "价格": "官方指导价",
    "价格_元": "官方指导价",
    "独立显卡品牌": "显卡品牌",
    "独立显卡型号": "显卡型号",
}
_MISSING_CATALOG_VALUES = frozenset(
    {"", "-", "--", "n/a", "na", "none", "null", "无", "暂无", "是", "否"}
)
_COLUMN_CONCEPT_STOP_NGRAMS = frozenset(
    {
        "无线",
        "是否",
        "支持",
        "适用",
        "商品",
        "产品",
        "耳机",
        "电脑",
        "相机",
        "空调",
    }
)

# Commerce aliases are a catalog adapter, not evaluation-specific exceptions.
# A group is activated only when one spelling exists in the current table.
_BRAND_ALIAS_GROUPS = (
    ("sony", "索尼"),
    ("canon", "佳能"),
    ("nikon", "尼康"),
    ("panasonic", "松下"),
    ("hasselblad", "哈苏"),
    ("olympus", "奥林巴斯"),
    ("apple", "苹果"),
    ("dell", "戴尔"),
    ("hp", "惠普"),
    ("asus", "华硕"),
    ("acer", "宏碁"),
    ("msi", "微星"),
    ("lenovo", "联想"),
    ("samsung", "三星"),
    ("gigabyte", "技嘉"),
    ("razer", "雷蛇"),
    ("microsoft", "微软"),
    ("alienware", "外星人"),
    ("honor", "荣耀"),
    ("xiaomi", "小米"),
    ("huawei", "华为"),
    ("audio-technica", "铁三角"),
)


@dataclass(frozen=True)
class GroundingRepair:
    sql: str
    reasons: tuple[str, ...]


class SqlPostprocessor(Protocol):
    version: str

    def process(self, question: str, sql: str) -> str: ...


class CompositeSqlPostprocessor:
    def __init__(self, *processors: SqlPostprocessor) -> None:
        self._processors = processors
        versions = [processor.version for processor in processors]
        self.version = "+".join(versions)

    def process(self, question: str, sql: str) -> str:
        candidate, _reasons = self.process_with_reasons(question, sql)
        return candidate

    def process_with_reasons(self, question: str, sql: str) -> tuple[str, list[str]]:
        candidate = sql
        reasons: list[str] = []
        for processor in self._processors:
            repair = getattr(processor, "repair", None)
            if callable(repair):
                result = repair(question, candidate)
                candidate = result.sql
                reasons.extend(result.reasons)
                continue
            processed = processor.process(question, candidate)
            if processed != candidate:
                reasons.append(processor.version)
            candidate = processed
        return candidate, list(dict.fromkeys(reasons))


class GroundedSqlPostprocessor:
    """Conservatively tighten generated SQL using explicit question evidence."""

    version = "customer-grounding-v7-question-intent"

    def __init__(self, catalog: SchemaCatalog, database_path: Path) -> None:
        self._catalog = catalog
        self._linker = SchemaLinker(catalog)
        self._value_grounder = ValueGrounder.from_sqlite(catalog, database_path)
        self._verifier = SqlVerifier(catalog, database_path=database_path)
        self._columns = {
            table.name: {column.name for column in table.columns} for table in catalog.tables
        }
        self._component_columns = catalog_component_columns(catalog)
        self._semantic_columns = catalog_semantic_columns(catalog)
        self._categorical_columns = {
            table.name: {
                column.name
                for column in table.columns
                if "TEXT" in column.declared_type.upper()
                and (
                    _is_semantic_categorical_column(column.name)
                    or (table.name, column.name) in self._component_columns
                    or (table.name, column.name) in self._semantic_columns
                )
            }
            for table in catalog.tables
        }
        self._brand_values = self._load_brand_values()
        self._brand_aliases = {
            table: brand_alias_lookup(values) for table, values in self._brand_values.items()
        }
        self._material_values = self._load_column_values(
            lambda _table, column: "材质" in column
        )
        self._version_values = self._load_column_values(
            lambda _table, column: "版本" in column
        )
        self._component_values = self._load_column_values(
            lambda table, column: (table, column) in self._component_columns
        )
        self._semantic_values = self._load_column_values(
            lambda table, column: (table, column) in self._semantic_columns
        )

    def process(self, question: str, sql: str) -> str:
        return self.repair(question, sql).sql

    def repair(self, question: str, sql: str) -> GroundingRepair:
        try:
            expression = sqlglot.parse_one(sql, read="sqlite")
        except sqlglot.errors.SqlglotError:
            return GroundingRepair(sql=sql, reasons=())
        if not isinstance(expression, exp.Query):
            return GroundingRepair(sql=sql, reasons=())

        reasons: list[str] = []
        if self._repair_fromless_explicit_domain(question, expression):
            reasons.append("fromless-explicit-domain-rebuild")
        if self._repair_generic_computer_table(question, expression):
            reasons.append("generic-computer-table-family")
        if self._repair_generic_computer_capacity_columns(question, expression):
            reasons.append("generic-computer-capacity-column")
        if self._repair_requested_computer_family_joins(question, expression):
            reasons.append("requested-computer-family-join")
        if self._repair_misplaced_categorical_literals(question, expression):
            reasons.append("categorical-literal-column-grounding")
        if self._repair_unrequested_not_null(question, expression):
            reasons.append("unrequested-not-null-pruning")
        if self._repair_unrequested_invalid_projections(question, expression):
            reasons.append("unrequested-invalid-projection")
        if _repair_inclusive_boundaries(question, expression):
            reasons.append("inclusive-boundary")
        if self._repair_compound_material_membership(question, expression):
            reasons.append("compound-material-membership")
        if self._repair_inclusive_versions(question, expression):
            reasons.append("inclusive-version-comparison")
        if self._repair_catalog_component(question, expression):
            reasons.append("catalog-component-canonicalization")
        if self._repair_semantic_component(question, expression):
            reasons.append("semantic-component-grounding")
        if self._repair_question_grounded_category_intent(question, expression):
            reasons.append("question-grounded-category-intent")
        if self._repair_unrequested_inferred_filters(question, expression):
            reasons.append("unrequested-inferred-filter-pruning")
        if self._repair_explicit_brands(question, expression):
            reasons.append("explicit-brand-identity")
        if not reasons:
            return GroundingRepair(sql=sql, reasons=())

        candidate = expression.sql(dialect="sqlite", pretty=False)
        if not self._verifier.validate(candidate).valid:
            return GroundingRepair(sql=sql, reasons=())
        return GroundingRepair(sql=candidate, reasons=tuple(reasons))

    def _repair_fromless_explicit_domain(
        self,
        question: str,
        expression: exp.Expression,
    ) -> bool:
        if not isinstance(expression, exp.Select):
            return False
        if list(expression.find_all(exp.Table)) or len(expression.expressions) < 5:
            return False
        lowered = question.casefold()
        standalone_tables = {
            "air_conditioner",
            "desktop_computer",
            "digital_camera",
            "electric_vehicle",
            "headphones",
            "laptop",
        }
        matched_tables = {
            table
            for table in standalone_tables
            if any(alias.casefold() in lowered for alias in TABLE_ALIASES.get(table, ()))
        }
        if len(matched_tables) != 1:
            return False
        table = next(iter(matched_tables))
        value_hints = [hint for hint in self._value_grounder.hints(question) if hint.table == table]
        if not value_hints:
            return False
        available = self._columns.get(table, set())
        projections = [
            column
            for column in (
                "品牌",
                "品牌名称",
                "型号",
                "型号名称",
                "系列",
                "系列名称",
            )
            if column in available and column in IDENTIFYING_COLUMNS
        ][:2]
        projections.extend(hint.column for hint in value_hints if hint.column not in projections)
        projections = list(dict.fromkeys(projections))[:4]
        if not projections:
            return False

        conditions: list[exp.Expression] = []
        for hint in value_hints:
            literal = (
                exp.Literal.string(hint.value)
                if isinstance(hint.value, str)
                else exp.Literal.number(hint.value)
            )
            conditions.append(
                exp.EQ(
                    this=exp.column(hint.column, table=table),
                    expression=literal,
                )
            )
        where = conditions[0]
        for condition in conditions[1:]:
            where = exp.and_(where, condition)
        expression.set(
            "expressions",
            [exp.column(column, table=table) for column in projections],
        )
        expression.set("from_", exp.From(this=exp.to_table(table)))
        expression.set("where", exp.Where(this=where))
        return True

    def _repair_generic_computer_table(
        self,
        question: str,
        expression: exp.Expression,
    ) -> bool:
        if not _is_generic_computer_question(question):
            return False
        tables = list(expression.find_all(exp.Table))
        if len(tables) != 1 or tables[0].name not in _COMPUTER_SOURCE_TABLES:
            return False
        target_columns = self._columns.get("computer_join_main", set())
        if not target_columns:
            return False
        source = tables[0]
        source_name = source.name
        source_alias = source.alias
        source_qualifier = source.alias_or_name
        mapped_columns: list[tuple[exp.Column, str]] = []
        for column in expression.find_all(exp.Column):
            mapped = _COMPUTER_MAIN_COLUMN_MAP.get(column.name, column.name)
            if mapped not in target_columns:
                return False
            if column.table and column.table not in {source_name, source_qualifier}:
                return False
            mapped_columns.append((column, mapped))
        if not self._computer_filter_literals_are_grounded(question, expression):
            return False

        source.set("this", exp.to_identifier("computer_join_main"))
        target_qualifier = source_alias or "computer_join_main"
        for column, mapped in mapped_columns:
            column.set("this", exp.to_identifier(mapped))
            if column.table:
                column.set("table", exp.to_identifier(target_qualifier))
        return True

    def _repair_generic_computer_capacity_columns(
        self,
        question: str,
        expression: exp.Expression,
    ) -> bool:
        if not _is_generic_computer_question(question):
            return False
        tables = list(expression.find_all(exp.Table))
        main = next(
            (table for table in tables if table.name == "computer_join_main"),
            None,
        )
        if main is None:
            return False
        lowered = question.casefold()
        mappings: dict[str, str] = {}
        if "内存" in lowered and not any(
            marker in lowered for marker in ("内存条", "插槽", "配置里")
        ):
            mappings["内存总容量GB"] = "标配内存GB"
        generic_storage = any(
            marker in lowered for marker in ("硬盘空间", "硬盘容量", "存储空间", "存储容量")
        )
        explicit_storage_slot = any(marker in lowered for marker in ("硬盘位", "硬盘槽", "配置里"))
        if generic_storage and not explicit_storage_slot:
            mappings.update(
                {
                    "硬盘位1容量GB": "标配硬盘容量GB",
                    "硬盘位2容量GB": "标配硬盘容量GB",
                }
            )
        changed = False
        for column in expression.find_all(exp.Column):
            target = mappings.get(column.name)
            if target is None:
                continue
            column.set("this", exp.to_identifier(target))
            if column.table:
                column.set("table", exp.to_identifier(main.alias_or_name))
            changed = True
        if changed and isinstance(expression, exp.Select):
            _deduplicate_direct_projections(expression)
        return changed

    def _repair_unrequested_invalid_projections(
        self,
        question: str,
        expression: exp.Expression,
    ) -> bool:
        if not isinstance(expression, exp.Select):
            return False
        if sum(1 for _select in expression.find_all(exp.Select)) != 1:
            return False
        tables = list(expression.find_all(exp.Table))
        aliases = {table.alias_or_name: table.name for table in tables}
        referenced_tables = set(aliases.values())
        if not referenced_tables:
            return False

        requested_columns = self._strongly_requested_columns(question)
        kept: list[exp.Expression] = []
        changed = False
        for projection in expression.expressions:
            projected = projection.this if isinstance(projection, exp.Alias) else projection
            if not isinstance(projected, exp.Column):
                kept.append(projection)
                continue
            if _column_is_valid_for_tables(
                projected,
                aliases=aliases,
                columns=self._columns,
            ):
                kept.append(projection)
                continue
            owners = {
                table for table, columns in self._columns.items() if projected.name in columns
            }
            if not owners or any((owner, projected.name) in requested_columns for owner in owners):
                kept.append(projection)
                continue
            # Only remove a misplaced projection from another catalog table.
            # Predicate/order/group references remain and make final validation
            # fail, which correctly sends requested cross-table fields to retry.
            if owners - referenced_tables:
                changed = True
                continue
            kept.append(projection)

        if not changed or not kept:
            return False
        expression.set("expressions", kept)
        return True

    def _repair_requested_computer_family_joins(
        self,
        question: str,
        expression: exp.Expression,
    ) -> bool:
        if not _is_generic_computer_question(question) or not isinstance(expression, exp.Select):
            return False
        if (
            expression.args.get("joins")
            or sum(1 for _select in expression.find_all(exp.Select)) != 1
        ):
            return False
        tables = list(expression.find_all(exp.Table))
        if len(tables) != 1 or tables[0].name != "computer_join_main":
            return False

        main_table = tables[0]
        main_qualifier = main_table.alias_or_name
        aliases = {main_qualifier: "computer_join_main"}
        requested_columns = self._strongly_requested_columns(question)
        relocated: dict[int, str] = {}
        required_tables: set[str] = set()
        for column in expression.find_all(exp.Column):
            if _column_is_valid_for_tables(
                column,
                aliases=aliases,
                columns=self._columns,
            ):
                continue
            owners = {
                table
                for table in _COMPUTER_JOIN_TABLES - {"computer_join_main"}
                if column.name in self._columns.get(table, set())
                and (table, column.name) in requested_columns
            }
            if len(owners) != 1:
                continue
            owner = next(iter(owners))
            relocated[id(column)] = owner
            required_tables.add(owner)
        if not required_tables:
            return False

        for column in expression.find_all(exp.Column):
            owner = relocated.get(id(column))
            if owner is not None:
                column.set("table", exp.to_identifier(owner))
            elif not column.table and column.name in self._columns.get("computer_join_main", set()):
                column.set("table", exp.to_identifier(main_qualifier))

        for table in sorted(required_tables):
            expression.append(
                "joins",
                exp.Join(
                    this=exp.to_table(table),
                    on=exp.EQ(
                        this=exp.column("SKU_ID", table=main_qualifier),
                        expression=exp.column("SKU_ID", table=table),
                    ),
                ),
            )
        return True

    def _strongly_requested_columns(self, question: str) -> set[tuple[str, str]]:
        return {
            (hint.table, hint.column)
            for hint in self._linker.link(
                question,
                limit=sum(len(table.columns) for table in self._catalog.tables),
            )
            if {
                "exact-column",
                "column-token",
                "field-alias",
                "exact-value",
                "sample-value",
            }
            & set(hint.reasons)
        }

    def _repair_misplaced_categorical_literals(
        self,
        question: str,
        expression: exp.Expression,
    ) -> bool:
        aliases = {table.alias_or_name: table.name for table in expression.find_all(exp.Table)}
        requested_columns = self._strongly_requested_columns(question)
        relocated: list[tuple[str, str, str]] = []
        changed = False
        for predicate in list(expression.find_all(exp.EQ)):
            parsed = _string_equality(predicate)
            if parsed is None:
                continue
            column, literal = parsed
            literal = literal.strip()
            if len(literal) < 2 or not _question_mentions(question, literal):
                continue
            table = _resolve_column_table(column, aliases, self._columns)
            if table is None or column.name not in self._categorical_columns.get(table, set()):
                continue
            current_values = self._value_grounder.values_for(table, column.name)
            if _catalog_values_support_literal(current_values, literal):
                continue
            candidates = [
                candidate
                for candidate in self._categorical_columns.get(table, set())
                if candidate != column.name
                and _catalog_values_support_literal(
                    self._value_grounder.values_for(table, candidate),
                    literal,
                )
            ]
            suffix = _categorical_column_suffix(column.name)
            same_suffix = [
                candidate
                for candidate in candidates
                if _categorical_column_suffix(candidate) == suffix
            ]
            if len(same_suffix) == 1:
                candidates = same_suffix
            if len(candidates) != 1:
                continue
            target = candidates[0]
            matched_values = _catalog_values_matching_literal(
                self._value_grounder.values_for(table, target),
                literal,
            )
            predicate.replace(
                exp.In(
                    this=exp.column(target, table=column.table or None),
                    expressions=[exp.Literal.string(value) for value in matched_values],
                )
            )
            relocated.append((table, literal, target))
            changed = True

        if not relocated:
            return changed
        for predicate in list(expression.find_all(exp.EQ)):
            parsed = _string_equality(predicate)
            if parsed is None:
                continue
            column, literal = parsed
            if literal not in {"是", "否"}:
                continue
            table = _resolve_column_table(column, aliases, self._columns)
            if table is None or (table, column.name) in requested_columns:
                continue
            collisions = [
                term
                for source_table, term, target in relocated
                if source_table == table
                and target != column.name
                and term.casefold() in column.name.casefold()
            ]
            if not collisions or _question_mentions_column_concept(question, column.name):
                continue
            if _remove_conjunct(predicate):
                changed = True
        return changed

    def _repair_unrequested_not_null(
        self,
        question: str,
        expression: exp.Expression,
    ) -> bool:
        if any(marker in question for marker in ("非空", "不为空", "有记录", "已记录")):
            return False
        aliases = {table.alias_or_name: table.name for table in expression.find_all(exp.Table)}
        requested_columns = self._strongly_requested_columns(question)
        changed = False
        for predicate in list(expression.find_all(exp.Not)):
            inner = predicate.this
            if (
                not isinstance(inner, exp.Is)
                or not isinstance(inner.this, exp.Column)
                or not isinstance(inner.expression, exp.Null)
            ):
                continue
            table = _resolve_column_table(inner.this, aliases, self._columns)
            if table is None or (table, inner.this.name) in requested_columns:
                continue
            if _remove_conjunct(predicate):
                changed = True
        return changed

    def _computer_filter_literals_are_grounded(
        self,
        question: str,
        expression: exp.Expression,
    ) -> bool:
        for predicate in expression.find_all(exp.Predicate):
            for literal in predicate.find_all(exp.Literal):
                value = str(literal.this)
                if literal.is_string:
                    value = value.strip("%")
                    if _question_mentions(question, value):
                        continue
                    columns = list(predicate.find_all(exp.Column))
                    if len(columns) != 1:
                        return False
                    target_column = _COMPUTER_MAIN_COLUMN_MAP.get(
                        columns[0].name,
                        columns[0].name,
                    )
                    catalog_values = self._component_values.get(
                        ("computer_join_main", target_column),
                        (),
                    )
                    if value not in catalog_values or not _question_mentions_component(
                        question, value
                    ):
                        return False
                    continue
                if (
                    re.search(
                        rf"(?<![\d.]){re.escape(value)}(?![\d.])",
                        question,
                    )
                    is None
                ):
                    return False
        return True

    def _repair_catalog_component(
        self,
        question: str,
        expression: exp.Expression,
    ) -> bool:
        aliases = {table.alias_or_name: table.name for table in expression.find_all(exp.Table)}
        changed = False
        for predicate in list(expression.find_all(exp.EQ)):
            column_and_literal = _string_equality(predicate)
            if column_and_literal is None:
                continue
            column, literal = column_and_literal
            if not _is_catalog_component(literal) or not _question_mentions(question, literal):
                continue
            table = _resolve_column_table(column, aliases, self._columns)
            if table is None or (table, column.name) not in self._component_columns:
                continue
            values = self._component_values.get((table, column.name), ())
            normalized = literal.casefold()
            if any(value.casefold() == normalized for value in values):
                continue
            matches = {
                value
                for value in values
                if value.strip().casefold() not in _MISSING_CATALOG_VALUES
                and _contains_ascii_component(value, literal)
            }
            if len(matches) != 1:
                continue
            canonical = next(iter(matches))
            predicate.replace(
                exp.EQ(
                    this=column.copy(),
                    expression=exp.Literal.string(canonical),
                )
            )
            changed = True
        return changed

    def _repair_semantic_component(
        self,
        question: str,
        expression: exp.Expression,
    ) -> bool:
        aliases = {table.alias_or_name: table.name for table in expression.find_all(exp.Table)}
        changed = False
        predicates = [
            *list(expression.find_all(exp.EQ)),
            *list(expression.find_all(exp.Like)),
        ]
        records: list[tuple[exp.Expression, exp.Column, str, str, set[str]]] = []
        for predicate in predicates:
            parsed = _semantic_string_predicate(predicate)
            if parsed is None:
                continue
            column, literal = parsed
            if not literal:
                continue
            table = _resolve_column_table(column, aliases, self._columns)
            if table is None or (table, column.name) not in self._semantic_columns:
                continue
            values = self._semantic_values.get((table, column.name), ())
            components = {
                component.strip()
                for value in values
                for component in _COMPOUND_VALUE_SEPARATOR.split(value)
                if component.strip().casefold() not in _MISSING_CATALOG_VALUES
            }
            records.append((predicate, column, literal, table, components))

        requested_columns = self._strongly_requested_columns(question)
        grounded_keys: set[tuple[str, str]] = set()
        for predicate, column, literal, table, components in records:
            component = None
            if _question_mentions(question, literal):
                matched = [
                    value for value in components if value.casefold() in literal.casefold()
                ]
                if matched:
                    longest = max(len(value) for value in matched)
                    best = {value for value in matched if len(value) == longest}
                    if len(best) == 1:
                        component = next(iter(best))
            elif (table, column.name) in requested_columns:
                anchor = _question_catalog_anchor(question, tuple(components))
                if anchor is not None and anchor.casefold() in literal.casefold():
                    component = anchor
            if component is None:
                continue
            grounded_keys.add((table, column.name))
            expected_pattern = f"%{component}%"
            if isinstance(predicate, exp.Like) and predicate.expression.this == expected_pattern:
                continue
            predicate.replace(
                exp.Like(
                    this=column.copy(),
                    expression=exp.Literal.string(expected_pattern),
                )
            )
            changed = True

        for predicate, column, literal, table, components in records:
            if (table, column.name) not in grounded_keys or predicate.parent is None:
                continue
            exact_component = any(
                component.casefold() == literal.casefold() for component in components
            )
            if exact_component and _question_mentions(question, literal):
                continue
            if _remove_conjunct(predicate):
                changed = True
        return changed

    def _repair_question_grounded_category_intent(
        self,
        question: str,
        expression: exp.Expression,
    ) -> bool:
        tables = list(expression.find_all(exp.Table))
        if len(tables) != 1:
            return False
        table = tables[0].name
        table_alias = tables[0].alias_or_name
        requested_columns = {
            column
            for requested_table, column in self._strongly_requested_columns(question)
            if requested_table == table
            and column in self._categorical_columns.get(table, set())
        }
        if not requested_columns:
            return False
        aliases = {tables[0].alias_or_name: table}
        constrained_columns = {
            column.name
            for predicate in expression.find_all(exp.Predicate)
            for column in predicate.find_all(exp.Column)
            if _resolve_column_table(column, aliases, self._columns) == table
        }
        conditions: list[exp.Expression] = []
        for column in sorted(requested_columns - constrained_columns):
            values = self._value_grounder.values_for(table, column)
            anchor = _question_catalog_anchor(question, values)
            if anchor is None:
                continue
            matched_values = _catalog_values_matching_literal(values, anchor)
            if not matched_values:
                continue
            conditions.append(
                exp.In(
                    this=exp.column(column, table=table_alias),
                    expressions=[exp.Literal.string(value) for value in matched_values],
                )
            )
        if not conditions:
            return False
        where = expression.args.get("where")
        combined = conditions[0]
        for condition in conditions[1:]:
            combined = exp.and_(combined, condition)
        if isinstance(where, exp.Where):
            combined = exp.and_(where.this.copy(), combined)
        expression.set("where", exp.Where(this=combined))
        return True

    def _repair_unrequested_inferred_filters(
        self,
        question: str,
        expression: exp.Expression,
    ) -> bool:
        tables = list(expression.find_all(exp.Table))
        if len(tables) != 1:
            return False
        aliases = {tables[0].alias_or_name: tables[0].name}
        requested_columns = self._strongly_requested_columns(question)
        predicates = list(expression.find_all(exp.Predicate))
        has_anchor = any(
            any(
                (_resolve_column_table(column, aliases, self._columns), column.name)
                in requested_columns
                for column in predicate.find_all(exp.Column)
            )
            for predicate in predicates
        )
        if not has_anchor:
            return False
        changed = False
        while True:
            removed = False
            for predicate in list(expression.find_all(exp.Predicate)):
                columns = list(predicate.find_all(exp.Column))
                if len(columns) != 1 or not _is_positive_and_conjunct(predicate):
                    continue
                column = columns[0]
                table = _resolve_column_table(column, aliases, self._columns)
                if table is None or (table, column.name) in requested_columns:
                    continue
                if _question_mentions_column_concept(question, column.name):
                    continue
                literals = list(predicate.find_all(exp.Literal))
                if literals and any(
                    _literal_is_question_grounded(question, item) for item in literals
                ):
                    continue
                if _remove_conjunct(predicate):
                    changed = True
                    removed = True
                    break
            if not removed:
                break
        return changed

    def _load_brand_values(self) -> dict[str, tuple[str, ...]]:
        result: dict[str, tuple[str, ...]] = {}
        for table in self._catalog.tables:
            brand_column = _first_column(table.name, self._columns, BRAND_COLUMNS)
            if brand_column is None:
                continue
            rows = self._verifier.execute_rows(
                f"SELECT DISTINCT {_quote_identifier(brand_column)} "
                f"FROM {_quote_identifier(table.name)} "
                f"WHERE {_quote_identifier(brand_column)} IS NOT NULL"
            )
            result[table.name] = tuple(
                sorted(
                    {str(row[0]).strip() for row in rows if str(row[0]).strip()},
                    key=lambda value: (-len(value), value.lower()),
                )
            )
        return result

    def _load_column_values(
        self,
        predicate: Callable[[str, str], bool],
    ) -> dict[tuple[str, str], tuple[str, ...]]:
        result: dict[tuple[str, str], tuple[str, ...]] = {}
        for table in self._catalog.tables:
            for column in table.columns:
                if not predicate(table.name, column.name):
                    continue
                rows = self._verifier.execute_rows(
                    f"SELECT DISTINCT {_quote_identifier(column.name)} "
                    f"FROM {_quote_identifier(table.name)} "
                    f"WHERE {_quote_identifier(column.name)} IS NOT NULL"
                )
                result[(table.name, column.name)] = tuple(
                    sorted({str(row[0]).strip() for row in rows if str(row[0]).strip()})
                )
        return result

    def _repair_compound_material_membership(
        self,
        question: str,
        expression: exp.Expression,
    ) -> bool:
        aliases = {table.alias_or_name: table.name for table in expression.find_all(exp.Table)}
        changed = False
        for predicate in list(expression.find_all(exp.EQ)):
            column_and_literal = _string_equality(predicate)
            if column_and_literal is None:
                continue
            column, literal = column_and_literal
            if "材质" not in column.name or not _question_mentions(question, literal):
                continue
            table = _resolve_column_table(column, aliases, self._columns)
            if table is None:
                continue
            values = self._material_values.get((table, column.name), ())
            normalized_literal = literal.strip().casefold()
            if (
                not normalized_literal
                or "%" in literal
                or "_" in literal
                or any(value.casefold() == normalized_literal for value in values)
                or not any(
                    normalized_literal
                    in {part.strip().casefold() for part in _COMPOUND_VALUE_SEPARATOR.split(value)}
                    for value in values
                )
            ):
                continue
            predicate.replace(
                exp.Like(
                    this=column.copy(),
                    expression=exp.Literal.string(f"%{literal}%"),
                )
            )
            changed = True
        return changed

    def _repair_inclusive_versions(
        self,
        question: str,
        expression: exp.Expression,
    ) -> bool:
        aliases = {table.alias_or_name: table.name for table in expression.find_all(exp.Table)}
        changed = False
        for predicate in list(expression.find_all(exp.Like)):
            if not isinstance(predicate.this, exp.Column):
                continue
            if (
                not isinstance(predicate.expression, exp.Literal)
                or not predicate.expression.is_string
            ):
                continue
            column = predicate.this
            pattern = str(predicate.expression.this)
            if "版本" not in column.name or not (pattern.startswith("%") and pattern.endswith("%")):
                continue
            version = pattern[1:-1]
            if _PLAIN_VERSION.fullmatch(version) is None:
                continue
            if not _question_requests_inclusive_version(question, column.name, version):
                continue
            table = _resolve_column_table(column, aliases, self._columns)
            if table is None:
                continue
            values = self._version_values.get((table, column.name), ())
            if not _supports_numeric_version_comparison(values):
                continue
            predicate.replace(
                exp.GTE(
                    this=exp.Cast(
                        this=column.copy(),
                        to=exp.DataType.build("REAL"),
                    ),
                    expression=exp.Literal.number(version),
                )
            )
            changed = True
        return changed

    def _repair_explicit_brands(self, question: str, expression: exp.Expression) -> bool:
        aliases = {table.alias_or_name: table.name for table in expression.find_all(exp.Table)}
        changed = False
        for predicate in list(expression.find_all((exp.In, exp.EQ))):
            identity = _model_predicate(predicate, aliases, self._columns)
            if identity is None:
                continue
            table, model_column, table_alias, values = identity
            brand_column = _first_column(table, self._columns, BRAND_COLUMNS)
            if brand_column is None:
                continue
            resolved = [
                self._brand_for_model(question, table, model)
                if model.lower() in question.lower()
                else None
                for model in values
            ]
            if not any(resolved):
                continue
            conditions: list[exp.Expression] = []
            for model, brand in zip(values, resolved, strict=True):
                model_match = exp.EQ(
                    this=exp.column(model_column, table=table_alias or None),
                    expression=exp.Literal.string(model),
                )
                if brand is None:
                    conditions.append(model_match)
                    continue
                conditions.append(
                    exp.and_(
                        exp.EQ(
                            this=exp.column(brand_column, table=table_alias or None),
                            expression=exp.Literal.string(brand),
                        ),
                        model_match,
                    )
                )
            replacement = conditions[0]
            for condition in conditions[1:]:
                replacement = exp.or_(replacement, condition)
            predicate.replace(replacement)
            changed = True
        return changed

    def _brand_for_model(self, question: str, table: str, model: str) -> str | None:
        lookup = self._brand_aliases.get(table, {})
        lowered_question = question.lower()
        lowered_model = model.lower()
        for segment in _ENTITY_SEGMENTS.split(lowered_question):
            model_at = segment.find(lowered_model)
            if model_at < 0:
                continue
            candidates = [
                (segment.rfind(alias, 0, model_at + 1), alias, actual)
                for alias, actual in lookup.items()
                if segment.rfind(alias, 0, model_at + 1) >= 0
            ]
            if candidates:
                return max(candidates, key=lambda item: (item[0], len(item[1])))[2]
        return None


def _model_predicate(
    predicate: exp.Expression,
    aliases: dict[str, str],
    columns: dict[str, set[str]],
) -> tuple[str, str, str, list[str]] | None:
    column: exp.Column
    literals: list[exp.Literal]
    if isinstance(predicate, exp.In) and isinstance(predicate.this, exp.Column):
        column = predicate.this
        literals = [item for item in predicate.expressions if isinstance(item, exp.Literal)]
        if len(literals) != len(predicate.expressions):
            return None
    elif (
        isinstance(predicate, exp.EQ)
        and isinstance(predicate.left, exp.Column)
        and isinstance(predicate.right, exp.Literal)
    ):
        column = predicate.left
        literals = [predicate.right]
    else:
        return None
    if not literals or any(not literal.is_string for literal in literals):
        return None

    table_alias = column.table
    if table_alias:
        table = aliases.get(table_alias)
    else:
        candidates = [
            table
            for table in aliases.values()
            if column.name in columns.get(table, set()) and column.name in MODEL_COLUMN_PRIORITY
        ]
        table = candidates[0] if len(candidates) == 1 else None
    if table is None or column.name not in MODEL_COLUMN_PRIORITY:
        return None
    return table, column.name, table_alias, [literal.this for literal in literals]


def _string_equality(predicate: exp.EQ) -> tuple[exp.Column, str] | None:
    if (
        isinstance(predicate.left, exp.Column)
        and isinstance(predicate.right, exp.Literal)
        and predicate.right.is_string
    ):
        return predicate.left, str(predicate.right.this)
    if (
        isinstance(predicate.right, exp.Column)
        and isinstance(predicate.left, exp.Literal)
        and predicate.left.is_string
    ):
        return predicate.right, str(predicate.left.this)
    return None


def _semantic_string_predicate(
    predicate: exp.Expression,
) -> tuple[exp.Column, str] | None:
    if isinstance(predicate, exp.EQ):
        return _string_equality(predicate)
    if (
        isinstance(predicate, exp.Like)
        and isinstance(predicate.this, exp.Column)
        and isinstance(predicate.expression, exp.Literal)
        and predicate.expression.is_string
    ):
        pattern = str(predicate.expression.this)
        if pattern.startswith("%") and pattern.endswith("%"):
            return predicate.this, pattern[1:-1]
    return None


def _remove_conjunct(predicate: exp.Expression) -> bool:
    node = predicate
    parent = node.parent
    while isinstance(parent, exp.Paren):
        node = parent
        parent = parent.parent
    if not isinstance(parent, exp.And):
        return False
    if parent.this is node:
        sibling = parent.expression
    elif parent.expression is node:
        sibling = parent.this
    else:
        return False
    parent.replace(sibling.copy())
    return True


def _is_positive_and_conjunct(predicate: exp.Expression) -> bool:
    parent = predicate.parent
    saw_and = False
    while isinstance(parent, (exp.And, exp.Paren)):
        saw_and = saw_and or isinstance(parent, exp.And)
        parent = parent.parent
    return saw_and and isinstance(parent, exp.Where)


def _literal_is_question_grounded(question: str, literal: exp.Literal) -> bool:
    value = str(literal.this).strip()
    if literal.is_string:
        value = value.strip("%")
        if len(value) < 2 or value.casefold() in _MISSING_CATALOG_VALUES:
            return False
        return _question_mentions(question, value)
    return re.search(rf"(?<![\d.]){re.escape(value)}(?![\d.])", question) is not None


def _question_catalog_anchor(
    question: str,
    values: tuple[str, ...],
) -> str | None:
    candidates: dict[str, tuple[str, ...]] = {}
    for segment in re.findall(r"[A-Za-z0-9.\-+]+|[\u4e00-\u9fff]+", question):
        minimum = 2 if not segment.isascii() else 3
        maximum = min(len(segment), 12)
        for size in range(minimum, maximum + 1):
            for start in range(0, len(segment) - size + 1):
                candidate = segment[start : start + size]
                matches = _catalog_values_matching_literal(values, candidate)
                if matches:
                    candidates[candidate] = matches
    if not candidates:
        return None
    longest = max(len(candidate) for candidate in candidates)
    best = {
        candidate: matches
        for candidate, matches in candidates.items()
        if len(candidate) == longest
    }
    if len({frozenset(matches) for matches in best.values()}) != 1:
        return None
    return sorted(best, key=lambda candidate: candidate.casefold())[0]


def _is_semantic_categorical_column(column: str) -> bool:
    return (
        column in CATALOG_COMPONENT_COLUMNS
        or column in SEMANTIC_COMPOUND_COLUMNS
        or any(marker in column for marker in ("类型", "方式", "协议", "标准"))
    )


def _catalog_values_support_literal(values: tuple[str, ...], literal: str) -> bool:
    return bool(_catalog_values_matching_literal(values, literal))


def _catalog_values_matching_literal(
    values: tuple[str, ...],
    literal: str,
) -> tuple[str, ...]:
    surfaces = (
        ("无线", "蓝牙", "2.4g", "wi-fi", "wifi")
        if literal.casefold() in {"无线", "wireless"}
        else (literal,)
    )
    return tuple(
        value
        for value in values
        if value.strip().casefold() not in _MISSING_CATALOG_VALUES
        and any(
            _contains_ascii_component(value, surface)
            if surface.isascii()
            else surface.casefold() in value.casefold()
            for surface in surfaces
        )
    )


def _categorical_column_suffix(column: str) -> str:
    for suffix in ("类型", "方式", "协议", "标准", "场景", "人群"):
        if column.endswith(suffix):
            return suffix
    return ""


def _question_mentions_column_concept(question: str, column: str) -> bool:
    concept = column
    for prefix in ("是否支持", "是否配备", "是否", "有无"):
        if concept.startswith(prefix):
            concept = concept[len(prefix) :]
            break
    for suffix in ("支持", "功能", "标识"):
        if concept.endswith(suffix):
            concept = concept[: -len(suffix)]
            break
    lowered_question = question.casefold()
    if len(concept) >= 2 and concept.casefold() in lowered_question:
        return True
    chinese = "".join(re.findall(r"[\u4e00-\u9fff]+", concept))
    matches = {
        chinese[start : start + size]
        for size in range(2, min(len(chinese), 6) + 1)
        for start in range(0, len(chinese) - size + 1)
        if chinese[start : start + size] not in _COLUMN_CONCEPT_STOP_NGRAMS
        and chinese[start : start + size].casefold() in lowered_question
    }
    return bool(matches)


def _resolve_column_table(
    column: exp.Column,
    aliases: dict[str, str],
    columns: dict[str, set[str]],
) -> str | None:
    if column.table:
        return aliases.get(column.table)
    candidates = [table for table in aliases.values() if column.name in columns.get(table, set())]
    return candidates[0] if len(set(candidates)) == 1 else None


def _column_is_valid_for_tables(
    column: exp.Column,
    *,
    aliases: dict[str, str],
    columns: dict[str, set[str]],
) -> bool:
    if column.table:
        table = aliases.get(column.table)
        return table is not None and column.name in columns.get(table, set())
    return any(column.name in columns.get(table, set()) for table in aliases.values())


def _deduplicate_direct_projections(expression: exp.Select) -> None:
    unique: list[exp.Expression] = []
    seen: set[str] = set()
    for projection in expression.expressions:
        key = projection.sql(dialect="sqlite", pretty=False)
        if key in seen:
            continue
        seen.add(key)
        unique.append(projection)
    expression.set("expressions", unique)


def _question_mentions(question: str, value: str) -> bool:
    if not value:
        return False
    if value.isascii() and value[0].isalnum() and value[-1].isalnum():
        return (
            re.search(
                rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])",
                question,
                re.I,
            )
            is not None
        )
    return value.casefold() in question.casefold()


def _is_generic_computer_question(question: str) -> bool:
    lowered = question.casefold()
    return any(term in lowered for term in _GENERIC_COMPUTER_TERMS) and not any(
        term in lowered for term in _EXPLICIT_COMPUTER_SUBDOMAINS
    )


def _is_catalog_component(value: str) -> bool:
    stripped = value.strip()
    alphanumeric = [character for character in stripped if character.isalnum()]
    short_model_token = (
        len(alphanumeric) == 2
        and any(character.isdigit() for character in alphanumeric)
        and any(character.isalpha() for character in alphanumeric)
    )
    return (
        (len(alphanumeric) >= 3 or short_model_token)
        and stripped.isascii()
        and "%" not in stripped
        and "_" not in stripped
    )


def _contains_ascii_component(catalog_value: str, component: str) -> bool:
    return (
        re.search(
            rf"(?<![A-Za-z0-9]){re.escape(component)}(?![A-Za-z0-9])",
            catalog_value,
            re.I,
        )
        is not None
    )


def _question_mentions_component(question: str, catalog_value: str) -> bool:
    for component in re.findall(r"[A-Za-z0-9]+", catalog_value):
        if len(component) < 3 and not (
            len(component) == 2
            and any(character.isdigit() for character in component)
            and any(character.isalpha() for character in component)
        ):
            continue
        if _question_mentions(question, component):
            return True
    return False


def _question_requests_inclusive_version(question: str, column: str, value: str) -> bool:
    labels = {column, column.replace("版本", "").strip()}
    labels.discard("")
    label_pattern = (
        "(?:"
        + "|".join(sorted((re.escape(label) for label in labels), key=len, reverse=True))
        + ")"
    )
    value_pattern = re.escape(value)
    return any(
        re.search(pattern, question, re.I) is not None
        for pattern in (
            rf"{label_pattern}\s*{value_pattern}\s*(?:及)?以上",
            rf"{label_pattern}\s*(?:至少|不低于|不少于|不小于|大于等于)\s*{value_pattern}",
        )
    )


def _supports_numeric_version_comparison(values: tuple[str, ...]) -> bool:
    numeric_values = 0
    for value in values:
        normalized = value.strip().casefold()
        if normalized in _MISSING_VERSION_VALUES:
            continue
        if _PLAIN_VERSION.fullmatch(normalized) is None:
            return False
        numeric_values += 1
    return numeric_values > 0


def _repair_inclusive_boundaries(question: str, expression: exp.Expression) -> bool:
    lower = _inclusive_values(question, (_LOWER_SUFFIX, _LOWER_PREFIX))
    upper = _inclusive_values(question, (_UPPER_SUFFIX, _UPPER_PREFIX, _WITHIN_SUFFIX))
    changed = False
    for predicate in list(expression.find_all((exp.GT, exp.LT))):
        if not isinstance(predicate.right, exp.Literal) or predicate.right.is_string:
            continue
        value = _decimal(predicate.right.this)
        if value is None:
            continue
        if isinstance(predicate, exp.GT) and value in lower:
            predicate.replace(
                exp.GTE(this=predicate.left.copy(), expression=predicate.right.copy())
            )
            changed = True
        elif isinstance(predicate, exp.LT) and value in upper:
            predicate.replace(
                exp.LTE(this=predicate.left.copy(), expression=predicate.right.copy())
            )
            changed = True
    return changed


def _inclusive_values(question: str, patterns: tuple[re.Pattern[str], ...]) -> set[Decimal]:
    values: set[Decimal] = set()
    for pattern in patterns:
        for match in pattern.finditer(question):
            value = _decimal(match.group("value"))
            if value is not None:
                values.add(value)
    return values


def _decimal(value: str) -> Decimal | None:
    try:
        return Decimal(value)
    except InvalidOperation:
        return None


def brand_alias_lookup(values: tuple[str, ...]) -> dict[str, str]:
    actual_by_normalized = {value.lower(): value for value in values}
    lookup = dict(actual_by_normalized)
    for group in _BRAND_ALIAS_GROUPS:
        actual = next(
            (
                actual_by_normalized[name.lower()]
                for name in group
                if name.lower() in actual_by_normalized
            ),
            None,
        )
        if actual is not None:
            lookup.update({name.lower(): actual for name in group})
    return lookup


def _first_column(
    table: str,
    columns: dict[str, set[str]],
    priorities: set[str] | tuple[str, ...],
) -> str | None:
    available = columns.get(table, set())
    return next((column for column in priorities if column in available), None)


def _quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'
