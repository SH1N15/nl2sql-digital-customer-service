from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import Field

from nl2sql.models import SchemaCatalog, StrictModel
from nl2sql.retrieval import (
    IDENTIFYING_COLUMNS,
    field_aliases_for,
    table_aliases_for,
    text_tokens,
)
from nl2sql.storage import stable_hash

ColumnRole = Literal["attribute", "identifier", "measure", "dimension"]

UNIT_SUFFIXES = {
    "元",
    "GB",
    "GHz",
    "Hz",
    "W",
    "Wh",
    "dB",
    "dBSPL",
    "fps",
    "h",
    "kg",
    "km",
    "m",
    "mAh",
    "min",
    "mm",
    "万",
    "万点",
    "平方米",
    "立方米每小时",
    "年",
    "张",
    "张每秒",
    "度",
    "摄氏度",
}

MEASURE_MARKERS = (
    "价格",
    "容量",
    "功率",
    "重量",
    "时长",
    "时间",
    "速度",
    "频率",
    "数量",
    "面积",
    "温度",
    "分辨率",
    "续航",
    "噪音",
)

# The source catalog only stores table adjacency. These named relations make
# every accepted competition JOIN explicit and force QueryPlan to select its
# grain instead of guessing a key at render time.
DECLARED_JOIN_KEYS: tuple[tuple[str, str, str, str], ...] = (
    ("computer_join_main", "computer_join_config", "笔记本ID", "notebook"),
    ("computer_join_main", "computer_join_config", "SKU_ID", "sku"),
    ("computer_join_main", "computer_join_price", "笔记本ID", "notebook"),
    ("computer_join_main", "computer_join_price", "SKU_ID", "sku"),
    ("computer_join_config", "computer_join_price", "配置ID", "configuration"),
    ("computer_join_config", "computer_join_price", "SKU_ID", "sku"),
)


class SemanticColumn(StrictModel):
    id: str
    table_id: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    tokens: list[str] = Field(default_factory=list)
    declared_type: str
    nullable: bool
    role: ColumnRole
    unit: str | None = None


class SemanticTable(StrictModel):
    id: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    columns: list[SemanticColumn]


class SemanticJoinEdge(StrictModel):
    id: str
    left_table_id: str
    right_table_id: str
    left_column_id: str
    right_column_id: str
    grain: str


class SemanticCatalog(StrictModel):
    version: str = "semantic-catalog-v1"
    source_schema_sha256: str
    tables: list[SemanticTable]
    joins: list[SemanticJoinEdge] = Field(default_factory=list)

    @property
    def table_map(self) -> dict[str, SemanticTable]:
        return {table.id: table for table in self.tables}

    @property
    def column_map(self) -> dict[str, SemanticColumn]:
        return {column.id: column for table in self.tables for column in table.columns}

    @property
    def join_map(self) -> dict[str, SemanticJoinEdge]:
        return {join.id: join for join in self.joins}


def build_semantic_catalog(catalog: SchemaCatalog) -> SemanticCatalog:
    tables: list[SemanticTable] = []
    table_ids: dict[str, str] = {}
    column_ids: dict[tuple[str, str], str] = {}

    for table_index, table in enumerate(catalog.tables):
        table_id = f"T{table_index}"
        table_ids[table.name] = table_id
        columns: list[SemanticColumn] = []
        for column_index, column in enumerate(table.columns):
            column_id = f"{table_id}.C{column_index}"
            column_ids[(table.name, column.name)] = column_id
            aliases, unit = _column_aliases_and_unit(column.name)
            aliases = sorted(
                set((*aliases, *field_aliases_for(catalog, table.name, column.name)))
            )
            columns.append(
                SemanticColumn(
                    id=column_id,
                    table_id=table_id,
                    name=column.name,
                    aliases=aliases,
                    tokens=sorted(set(text_tokens(" ".join(aliases)))),
                    declared_type=column.declared_type,
                    nullable=column.nullable,
                    role=_column_role(column.name, unit),
                    unit=unit,
                )
            )
        tables.append(
            SemanticTable(
                id=table_id,
                name=table.name,
                aliases=sorted(set((table.name, *table_aliases_for(catalog, table.name)))),
                columns=columns,
            )
        )

    joins: list[SemanticJoinEdge] = []
    for left_name, right_name, key_name, grain in DECLARED_JOIN_KEYS:
        left_table_id = table_ids.get(left_name)
        right_table_id = table_ids.get(right_name)
        left_column_id = column_ids.get((left_name, key_name))
        right_column_id = column_ids.get((right_name, key_name))
        if not all((left_table_id, right_table_id, left_column_id, right_column_id)):
            continue
        joins.append(
            SemanticJoinEdge(
                id=f"J{len(joins)}",
                left_table_id=left_table_id,
                right_table_id=right_table_id,
                left_column_id=left_column_id,
                right_column_id=right_column_id,
                grain=grain,
            )
        )

    return SemanticCatalog(
        source_schema_sha256=stable_hash(catalog.model_dump(mode="json")),
        tables=tables,
        joins=joins,
    )


def write_semantic_catalog(catalog: SemanticCatalog, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(catalog.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)


def _column_aliases_and_unit(name: str) -> tuple[list[str], str | None]:
    aliases = {name, name.replace("_", " ")}
    unit: str | None = None
    if "_" in name:
        base, suffix = name.rsplit("_", 1)
        if suffix in UNIT_SUFFIXES:
            aliases.add(base)
            unit = suffix
    compact = re.sub(r"[\s_]+", "", name)
    aliases.add(compact)
    return sorted(alias for alias in aliases if alias), unit


def _column_role(name: str, unit: str | None) -> ColumnRole:
    if name in IDENTIFYING_COLUMNS or name.endswith("ID") or name.endswith("编码"):
        return "identifier"
    if unit is not None or any(marker in name for marker in MEASURE_MARKERS):
        return "measure"
    if any(marker in name for marker in ("品牌", "系列", "类型", "状态", "方式", "等级")):
        return "dimension"
    return "attribute"
