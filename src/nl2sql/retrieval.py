from __future__ import annotations

import math
import re
import sqlite3
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import sqlglot
from sqlglot import exp

from nl2sql.models import SchemaCatalog, ValidationExample

ASCII_TOKEN = re.compile(r"[a-z0-9]+")
CHINESE_RUN = re.compile(r"[\u4e00-\u9fff]+")
IDENTIFYING_COLUMNS = {
    "品牌",
    "品牌名称",
    "系列",
    "系列名称",
    "型号",
    "型号名称",
    "型号编码",
    "商品编码",
    "SKU_ID",
    "SKU编码",
}
BRAND_COLUMNS = {"品牌", "品牌名称"}
MODEL_COLUMN_PRIORITY = ("型号", "型号名称", "型号编码")
ENTITY_SEGMENT_SPLIT = re.compile(r"[、,，;；。!?！？]|和|与")
ENTITY_TRAILING_PROSE = re.compile(r"(?:这(?:几|两|三)?款|这台|这辆|的|分别|各自|各有).*$")
NUMERIC_ENUM_SUFFIXES = ("等级", "级别")
NUMERIC_ENUM_DISTINCT_LIMIT = 12
ORDINAL_LEVEL_PATTERN = re.compile(r"(?P<ordinal>\d+|[一二三四五六七八九十两])级")
CHINESE_ORDINALS = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}
TABLE_ALIASES = {
    "air_conditioner": ("空调",),
    "desktop_computer": ("台式机", "台式电脑", "电脑主机"),
    "digital_camera": ("相机", "摄影", "卡片机", "微单", "单反"),
    "electric_vehicle": ("电动车", "电动自行车"),
    "headphones": ("耳机",),
    "laptop": ("笔记本", "笔记本电脑"),
    "computer_join_main": ("笔记本", "笔记本电脑", "电脑", "计算机"),
    "computer_join_config": ("笔记本配置", "配置"),
    "computer_join_price": ("销售", "库存", "价格", "渠道", "销量"),
}
FIELD_ALIASES = {
    ("computer_join_main", "品牌名称"): ("品牌",),
    ("computer_join_main", "型号名称"): ("型号",),
    ("computer_join_main", "官方指导价"): ("价格", "价位", "预算", "多少钱"),
    ("computer_join_main", "显卡品牌"): ("显卡品牌", "gpu品牌"),
    ("computer_join_main", "显卡型号"): ("显卡", "显卡型号", "gpu"),
    ("computer_join_main", "处理器型号"): ("处理器", "cpu", "cpu型号"),
    ("computer_join_main", "标配内存GB"): ("内存", "内存容量", "内存大小"),
    ("computer_join_main", "标配硬盘容量GB"): (
        "硬盘空间",
        "硬盘容量",
        "存储空间",
        "存储容量",
    ),
    ("computer_join_config", "独显型号"): (
        "独显",
        "独显型号",
        "独立显卡",
        "独立显卡型号",
        "gpu",
    ),
    ("computer_join_config", "独显显存容量GB"): ("显存", "显存容量"),
    ("computer_join_config", "CPU型号"): ("处理器", "cpu", "cpu型号"),
    ("computer_join_config", "核显型号"): ("核显", "核心显卡", "集成显卡"),
    ("computer_join_config", "内存总容量GB"): ("内存", "内存容量"),
    ("computer_join_config", "硬盘位1容量GB"): ("硬盘位1", "硬盘槽1"),
    ("computer_join_config", "硬盘位2容量GB"): ("硬盘位2", "硬盘槽2"),
    ("digital_camera", "原产地"): ("国产", "产地", "原产地"),
    ("headphones", "连接方式"): (
        "连接方式",
        "无线耳机",
        "有线耳机",
        "蓝牙耳机",
        "无线连接",
        "有线连接",
        "蓝牙连接",
    ),
    ("headphones", "佩戴方式"): ("佩戴方式", "入耳", "头戴", "耳挂", "颈挂"),
    ("headphones", "无线充电支持"): ("无线充电",),
    ("laptop", "适用人群"): ("游戏本", "游戏笔记本"),
}
CATALOG_COMPONENT_COLUMNS = frozenset(
    {
        "处理器型号",
        "CPU型号",
        "核显型号",
        "独显型号",
        "显卡型号",
        "独立显卡型号",
        "核心显卡型号",
        "显存类型",
        "内存类型",
        "硬盘类型",
        "硬盘接口类型",
        "硬盘位1类型",
        "硬盘位2类型",
        "无线网卡型号",
        "无线网卡标准",
        "蓝牙版本",
        "蓝牙芯片型号",
        "适配器接口类型",
        "声卡型号",
        "主板芯片组",
        "显卡接口",
        "屏幕面板类型",
        "压缩机类型",
        "冷媒类型",
        "过滤网类型",
        "显示屏类型",
        "防护等级",
        "传感器类型",
        "传感器尺寸",
        "镜头卡口类型",
        "视频格式",
        "存储卡类型",
        "电池型号",
        "USB接口类型",
        "HDMI接口",
        "防尘防水等级",
        "电机类型",
        "电池类型",
        "仪表盘类型",
        "前灯类型",
        "控制器类型",
        "防水等级",
        "驱动单元类型",
        "无线协议",
        "支持编解码格式",
        "有线接口类型",
        "充电接口类型",
        "防水防尘等级",
    }
)
SEMANTIC_COMPOUND_COLUMNS = frozenset({"适用场景", "适用人群"})
DECLARED_COMPUTER_JOIN_KEYS = (
    ("computer_join_main", "computer_join_config", "笔记本ID", "notebook"),
    ("computer_join_main", "computer_join_config", "SKU_ID", "sku"),
    ("computer_join_main", "computer_join_price", "笔记本ID", "notebook"),
    ("computer_join_main", "computer_join_price", "SKU_ID", "sku"),
    ("computer_join_config", "computer_join_price", "配置ID", "configuration"),
    ("computer_join_config", "computer_join_price", "SKU_ID", "sku"),
)
UNIT_COLUMN_MARKERS = {
    "元": ("价格", "价", "销售额", "成本", "毛利额"),
    "gb": ("gb", "容量"),
    "tb": ("tb", "容量"),
    "mb": ("mb", "缓存"),
    "ghz": ("ghz", "频率", "睿频"),
    "mhz": ("mhz", "频率"),
    "wh": ("wh", "电池容量"),
    "mah": ("mah", "电池容量"),
    "小时": ("小时", "_h", "时长", "续航", "充电时间"),
    "分钟": ("分钟", "min", "时间"),
    "英寸": ("英寸", "尺寸"),
    "毫米": ("mm", "毫米", "厚度", "长度", "宽度"),
    "mm": ("mm", "厚度", "长度", "宽度"),
    "kg": ("kg", "重量", "净重"),
    "公斤": ("kg", "重量", "净重"),
    "克": ("_g", "重量", "净重"),
    "平方米": ("平方米", "面积"),
    "hz": ("hz", "刷新率", "频率"),
    "w": ("_w", "功率", "制冷量", "制热量"),
}


def table_aliases_for(catalog: SchemaCatalog, table: str) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            (*TABLE_ALIASES.get(table, ()), *catalog.table_aliases.get(table, ()))
        )
    )


def field_aliases_for(
    catalog: SchemaCatalog,
    table: str,
    column: str,
) -> tuple[str, ...]:
    persisted = catalog.field_aliases.get(table, {}).get(column, ())
    return tuple(dict.fromkeys((*FIELD_ALIASES.get((table, column), ()), *persisted)))


def catalog_component_columns(catalog: SchemaCatalog) -> frozenset[tuple[str, str]]:
    return frozenset(
        (table.name, column.name)
        for table in catalog.tables
        for column in table.columns
        if column.name in CATALOG_COMPONENT_COLUMNS
        or column.name in catalog.component_columns.get(table.name, ())
    )


def catalog_semantic_columns(catalog: SchemaCatalog) -> frozenset[tuple[str, str]]:
    return frozenset(
        (table.name, column.name)
        for table in catalog.tables
        for column in table.columns
        if column.name in SEMANTIC_COMPOUND_COLUMNS
        or column.name in catalog.semantic_columns.get(table.name, ())
    )


def _question_mentions_unit(question: str, unit: str) -> bool:
    if not unit.isascii():
        return unit in question
    return (
        re.search(
            rf"(?i)(?:\d+(?:\.\d+)?\s*){re.escape(unit)}\b",
            question,
        )
        is not None
    )


def text_tokens(text: str) -> list[str]:
    normalized = text.lower()
    tokens = ASCII_TOKEN.findall(normalized)
    for run in CHINESE_RUN.findall(normalized):
        tokens.extend(
            run[index : index + size] for size in (2, 3) for index in range(len(run) - size + 1)
        )
    return tokens


@dataclass(frozen=True)
class RetrievedExample:
    example: ValidationExample
    score: float


class FewShotRetriever:
    def __init__(self, examples: list[ValidationExample]) -> None:
        if not examples:
            raise ValueError("Few-shot index requires at least one development example")
        self._examples = examples
        self._term_frequencies = [Counter(text_tokens(item.query)) for item in examples]
        self._document_lengths = [
            sum(frequencies.values()) for frequencies in self._term_frequencies
        ]
        self._average_length = sum(self._document_lengths) / len(self._document_lengths)
        self._document_frequencies: Counter[str] = Counter()
        for frequencies in self._term_frequencies:
            self._document_frequencies.update(frequencies.keys())

    def retrieve(self, question: str, *, top_k: int = 4) -> list[RetrievedExample]:
        query_terms = set(text_tokens(question))
        scored: list[RetrievedExample] = []
        for example, frequencies, length in zip(
            self._examples,
            self._term_frequencies,
            self._document_lengths,
            strict=True,
        ):
            if example.query.strip() == question.strip():
                continue
            score = sum(self._bm25(term, frequencies.get(term, 0), length) for term in query_terms)
            if score > 0:
                scored.append(RetrievedExample(example=example, score=score))
        scored.sort(key=lambda item: (-item.score, int(item.example.id)))
        return scored[:top_k]

    def _bm25(self, term: str, frequency: int, document_length: int) -> float:
        if not frequency:
            return 0.0
        document_count = len(self._examples)
        document_frequency = self._document_frequencies[term]
        inverse_frequency = math.log(
            1 + (document_count - document_frequency + 0.5) / (document_frequency + 0.5)
        )
        k1 = 1.5
        b = 0.75
        denominator = frequency + k1 * (1 - b + b * document_length / self._average_length)
        return inverse_frequency * frequency * (k1 + 1) / denominator


class StructureAwareFewShotRetriever(FewShotRetriever):
    """Rerank lexical candidates using query-visible SQL structure signals."""

    def retrieve(self, question: str, *, top_k: int = 4) -> list[RetrievedExample]:
        candidates = super().retrieve(question, top_k=max(24, top_k * 6))
        requested = _question_structure_features(question)
        if not requested:
            return candidates[:top_k]

        rescored: list[RetrievedExample] = []
        for candidate in candidates:
            available = _sql_structure_features(candidate.example.sql)
            overlap = len(requested & available)
            mismatch = len(requested ^ available)
            score = candidate.score + overlap * 3.0 - mismatch * 0.75
            rescored.append(RetrievedExample(example=candidate.example, score=score))
        rescored.sort(key=lambda item: (-item.score, int(item.example.id)))
        return rescored[:top_k]


def _question_structure_features(question: str) -> frozenset[str]:
    feature_terms = {
        "aggregate_count": ("多少", "数量", "数目", "几款", "几种", "总数"),
        "aggregate_avg": ("平均", "均值"),
        "aggregate_sum": ("总和", "合计", "累计"),
        "extreme_max": ("最高", "最大", "最多", "最贵", "最长"),
        "extreme_min": ("最低", "最小", "最少", "最便宜", "最短"),
        "group": ("各", "每个", "分别", "按类别", "按品牌", "按系列"),
        "order": ("排序", "升序", "降序", "从高到低", "从低到高", "排名"),
        "limit": ("前", "后", "top"),
        "having": ("平均值大于", "数量超过", "总数超过", "至少有"),
        "disjunction": ("或者", "或是", "任一", "其中一种"),
        "join": ("对应", "关联", "同时查询", "以及其"),
    }
    lowered = question.lower()
    return frozenset(
        feature
        for feature, terms in feature_terms.items()
        if any(term in lowered for term in terms)
    )


def _sql_structure_features(sql: str) -> frozenset[str]:
    try:
        expression = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.ParseError:
        return frozenset()
    features: set[str] = set()
    if expression.find(exp.Count) is not None:
        features.add("aggregate_count")
    if expression.find(exp.Avg) is not None:
        features.add("aggregate_avg")
    if expression.find(exp.Sum) is not None:
        features.add("aggregate_sum")
    if expression.find(exp.Max) is not None:
        features.add("extreme_max")
    if expression.find(exp.Min) is not None:
        features.add("extreme_min")
    for feature, node_type in (
        ("group", exp.Group),
        ("order", exp.Order),
        ("limit", exp.Limit),
        ("having", exp.Having),
        ("join", exp.Join),
    ):
        if expression.find(node_type) is not None:
            features.add(feature)
    if expression.find(exp.Or) is not None or expression.find(exp.In) is not None:
        features.add("disjunction")
    return frozenset(features)


@dataclass(frozen=True)
class SchemaHint:
    table: str
    column: str
    score: float
    reasons: tuple[str, ...]


class SchemaLinker:
    """Rank schema columns without removing the authoritative full DDL."""

    def __init__(self, catalog: SchemaCatalog) -> None:
        self._catalog = catalog

    def link(
        self,
        question: str,
        *,
        value_hints: list[ValueEntry] | None = None,
        limit: int = 24,
    ) -> list[SchemaHint]:
        lowered = question.lower()
        question_tokens = set(text_tokens(question))
        value_columns = {(hint.table, hint.column) for hint in (value_hints or [])}
        ranked: list[SchemaHint] = []
        table_scores: dict[str, float] = {}

        for table in self._catalog.tables:
            aliases = table_aliases_for(self._catalog, table.name)
            table_score = 8.0 if any(alias.casefold() in lowered for alias in aliases) else 0.0
            table_scores[table.name] = table_score
            for column in table.columns:
                reasons: list[str] = []
                score = table_score
                column_lower = column.name.lower()
                field_aliases = field_aliases_for(self._catalog, table.name, column.name)
                if any(alias.casefold() in lowered for alias in field_aliases):
                    score += 18.0
                    reasons.append("field-alias")
                if column_lower in lowered:
                    score += 15.0
                    reasons.append("exact-column")
                column_tokens = set(text_tokens(column.name))
                if column_tokens:
                    overlap = len(column_tokens & question_tokens) / len(column_tokens)
                    if overlap >= 0.35:
                        score += overlap * 6.0
                        reasons.append("column-token")
                if (table.name, column.name) in value_columns:
                    score += 20.0
                    reasons.append("exact-value")
                for unit, markers in UNIT_COLUMN_MARKERS.items():
                    if _question_mentions_unit(lowered, unit) and any(
                        marker in column_lower for marker in markers
                    ):
                        score += 5.0
                        reasons.append(f"unit:{unit}")
                        break
                for sample in column.sample_values:
                    if isinstance(sample, str) and len(sample) >= 2 and sample.lower() in lowered:
                        score += 12.0
                        reasons.append("sample-value")
                        break
                if score > 0:
                    ranked.append(SchemaHint(table.name, column.name, score, tuple(reasons)))

        top_tables = {
            table
            for table, _ in sorted(table_scores.items(), key=lambda item: (-item[1], item[0]))[:3]
            if table_scores[table] > 0
        }
        # A column-only match still identifies its table even when the question
        # does not contain a known domain alias.
        top_tables.update(hint.table for hint in ranked)
        for table in self._catalog.tables:
            if table.name not in top_tables:
                continue
            existing = {(hint.table, hint.column) for hint in ranked}
            for column in table.columns:
                if column.name in IDENTIFYING_COLUMNS and (table.name, column.name) not in existing:
                    ranked.append(SchemaHint(table.name, column.name, 1.0, ("identifier",)))

        ranked.sort(key=lambda hint: (-hint.score, hint.table, hint.column))
        return ranked[:limit]

    def join_hints(self, linked_tables: set[str]) -> list[str]:
        hints: set[str] = set()
        for left, right, key, grain in DECLARED_COMPUTER_JOIN_KEYS:
            if {left, right} <= linked_tables:
                hints.add(f'"{left}"."{key}" = "{right}"."{key}" ({grain} grain)')
        for table in linked_tables:
            for neighbor in self._catalog.joins.get(table, []):
                has_exact_hint = any(
                    {table, neighbor} == {left, right}
                    for left, right, _key, _grain in DECLARED_COMPUTER_JOIN_KEYS
                )
                if not has_exact_hint and (neighbor in linked_tables or len(linked_tables) == 1):
                    hints.add(f'"{table}" may join "{neighbor}" using declared ID/SKU keys')
        return sorted(hints)


@dataclass(frozen=True)
class ValueEntry:
    table: str
    column: str
    value: str | int | float
    tokens: frozenset[str]


@dataclass(frozen=True)
class EntityMapping:
    table: str
    column: str
    value: str
    brand: str


class ValueGrounder:
    def __init__(
        self,
        entries: list[ValueEntry],
        *,
        component_columns: frozenset[tuple[str, str]] | None = None,
    ) -> None:
        self._entries = entries
        self._component_columns = component_columns or frozenset(
            (entry.table, entry.column)
            for entry in entries
            if entry.column in CATALOG_COMPONENT_COLUMNS
        )

    @classmethod
    def from_sqlite(
        cls,
        catalog: SchemaCatalog,
        database_path: Path,
        *,
        distinct_limit: int = 100,
    ) -> ValueGrounder:
        if distinct_limit < 1:
            raise ValueError("distinct_limit must be positive")
        uri = database_path.resolve().as_uri() + "?mode=ro"
        connection = sqlite3.connect(uri, uri=True, timeout=5)
        entries: list[ValueEntry] = []
        try:
            connection.execute("PRAGMA query_only = ON")
            for table in catalog.tables:
                for column in table.columns:
                    query = (
                        f'SELECT DISTINCT "{column.name.replace(chr(34), chr(34) * 2)}" '
                        f'FROM "{table.name.replace(chr(34), chr(34) * 2)}" '
                        f'WHERE "{column.name.replace(chr(34), chr(34) * 2)}" IS NOT NULL '
                        f"LIMIT {distinct_limit + 1}"
                    )
                    raw_values = [row[0] for row in connection.execute(query)]
                    truncated = len(raw_values) > distinct_limit
                    sampled_values = raw_values[:distinct_limit]
                    numeric_enum = not truncated and _is_low_cardinality_integer_enum(
                        column.name,
                        column.declared_type,
                        sampled_values,
                    )
                    for raw_value in sampled_values:
                        if numeric_enum and isinstance(raw_value, int):
                            entries.append(
                                ValueEntry(
                                    table=table.name,
                                    column=column.name,
                                    value=raw_value,
                                    tokens=frozenset(),
                                )
                            )
                            continue
                        if not isinstance(raw_value, str):
                            continue
                        value = raw_value.strip()
                        if len(value) < 2 or len(value) > 100:
                            continue
                        entries.append(
                            ValueEntry(
                                table=table.name,
                                column=column.name,
                                value=value,
                                tokens=frozenset(text_tokens(value)),
                            )
                        )
        finally:
            connection.close()
        return cls(entries, component_columns=catalog_component_columns(catalog))

    def hints(self, question: str, *, limit: int = 12) -> list[ValueEntry]:
        normalized = question.lower()
        question_tokens = set(text_tokens(question))
        values_by_column: dict[tuple[str, str], tuple[str, ...]] = {}
        grouped_values: dict[tuple[str, str], list[str]] = {}
        for entry in self._entries:
            if isinstance(entry.value, str):
                grouped_values.setdefault((entry.table, entry.column), []).append(
                    entry.value.lower()
                )
        values_by_column = {
            key: tuple(sorted(set(values), key=len, reverse=True))
            for key, values in grouped_values.items()
        }
        scored: list[tuple[float, ValueEntry]] = []
        for entry in self._entries:
            if not isinstance(entry.value, str):
                if _is_numeric_ordinal_enum_match(
                    entry.column,
                    entry.value,
                    normalized,
                ):
                    scored.append((11.0, entry))
                continue
            value = entry.value.lower()
            column_values = values_by_column[(entry.table, entry.column)]
            if _is_value_surface_alias_match(entry, normalized):
                score = 11.5
            elif _is_value_match(
                value,
                normalized,
                column_values=column_values,
            ):
                score = 10.0 + min(len(value), 30) / 30
            elif _is_unique_enum_surface_match(
                value,
                normalized,
                column_values=column_values,
            ):
                score = 9.5 + min(len(value), 30) / 30
            elif _is_shadowed_short_value(
                value,
                normalized,
                column_values=column_values,
            ):
                continue
            elif (
                (entry.table, entry.column) in self._component_columns
                and _is_unique_ascii_component_match(
                value,
                normalized,
                column_values=column_values,
                )
            ):
                score = 8.5
            elif entry.tokens:
                overlap = len(entry.tokens & question_tokens) / len(entry.tokens)
                if overlap < 0.5:
                    continue
                score = overlap
            else:
                continue
            scored.append((score, entry))
        scored.sort(
            key=lambda item: (
                -item[0],
                item[1].table,
                item[1].column,
                repr(item[1].value),
            )
        )

        unique: list[ValueEntry] = []
        seen: set[tuple[str, str, str | int | float]] = set()
        for _, entry in scored:
            key = (entry.table, entry.column, entry.value)
            if key not in seen:
                seen.add(key)
                unique.append(entry)
            if len(unique) == limit:
                break
        return unique

    def values_for(self, table: str, column: str) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    entry.value
                    for entry in self._entries
                    if entry.table == table
                    and entry.column == column
                    and isinstance(entry.value, str)
                },
                key=lambda value: (value.casefold(), value),
            )
        )

    def identifier_mappings(self, question: str, *, limit: int = 12) -> list[EntityMapping]:
        """Derive model literals from generic ``brand + model`` mentions."""

        model_columns: dict[str, str] = {}
        available_columns = {(entry.table, entry.column) for entry in self._entries}
        for table in sorted({entry.table for entry in self._entries}):
            for column in MODEL_COLUMN_PRIORITY:
                if (table, column) in available_columns:
                    model_columns[table] = column
                    break

        brands = sorted(
            {
                (entry.table, entry.value)
                for entry in self._entries
                if entry.column in BRAND_COLUMNS
                and entry.table in model_columns
                and isinstance(entry.value, str)
            },
            key=lambda item: (-len(item[1]), item[0], item[1]),
        )
        mappings: list[EntityMapping] = []
        seen: set[tuple[str, str, str]] = set()
        for segment in ENTITY_SEGMENT_SPLIT.split(question):
            lowered_segment = segment.lower()
            for table, brand in brands:
                start = lowered_segment.find(brand.lower())
                if start < 0:
                    continue
                value = segment[start + len(brand) :].strip(" :-—_/")
                value = ENTITY_TRAILING_PROSE.sub("", value).strip()
                if not _plausible_model_suffix(value):
                    continue
                key = (table, model_columns[table], value.lower())
                if key in seen:
                    continue
                seen.add(key)
                mappings.append(
                    EntityMapping(
                        table=table,
                        column=model_columns[table],
                        value=value,
                        brand=brand,
                    )
                )
                if len(mappings) == limit:
                    return mappings
        return mappings


def _is_value_match(
    value: str,
    normalized_question: str,
    *,
    column_values: tuple[str, ...],
) -> bool:
    """Match literal values without accepting short prefixes inside identifiers."""
    if not value:
        return False
    if value not in normalized_question:
        return False
    if len(value) >= 4:
        return True
    if value.isascii():
        return (
            re.search(
                rf"(?<![a-z0-9]){re.escape(value)}(?![a-z0-9])",
                normalized_question,
            )
            is not None
        )
    return not _is_shadowed_short_value(
        value,
        normalized_question,
        column_values=column_values,
    )


def _is_value_surface_alias_match(
    entry: ValueEntry,
    normalized_question: str,
) -> bool:
    return (
        entry.column in {"原产地", "产地"}
        and str(entry.value).strip() == "中国"
        and "国产" in normalized_question
    )


def _is_low_cardinality_integer_enum(
    column: str,
    declared_type: str,
    values: list[object],
) -> bool:
    return (
        any(column.endswith(suffix) for suffix in NUMERIC_ENUM_SUFFIXES)
        and "INT" in declared_type.upper()
        and 0 < len(values) <= NUMERIC_ENUM_DISTINCT_LIMIT
        and all(isinstance(value, int) and not isinstance(value, bool) for value in values)
    )


def _is_numeric_ordinal_enum_match(
    column: str,
    value: int | float,
    normalized_question: str,
) -> bool:
    if not isinstance(value, int) or isinstance(value, bool):
        return False
    suffix = next(
        (candidate for candidate in NUMERIC_ENUM_SUFFIXES if column.endswith(candidate)),
        None,
    )
    if suffix is None:
        return False
    surface = column[: -len(suffix)].lower()
    if len(surface) < 2:
        return False
    surface_positions = [
        match.start() for match in re.finditer(re.escape(surface), normalized_question)
    ]
    if not surface_positions:
        return False
    for match in ORDINAL_LEVEL_PATTERN.finditer(normalized_question):
        ordinal_text = match.group("ordinal")
        ordinal = (
            int(ordinal_text) if ordinal_text.isdigit() else CHINESE_ORDINALS.get(ordinal_text)
        )
        if ordinal != value:
            continue
        if any(
            max(match.end(), position + len(surface)) - min(match.start(), position)
            <= len(match.group(0)) + len(surface) + 3
            for position in surface_positions
        ):
            return True
    return False


def _is_shadowed_short_value(
    value: str,
    normalized_question: str,
    *,
    column_values: tuple[str, ...],
) -> bool:
    """Return whether a short CJK value is only a prefix of a longer match."""
    if value.isascii() or len(value) >= 4 or value not in normalized_question:
        return False
    # If a longer value from the same column is present, prefer that value and
    # suppress the shorter prefix (e.g. "苹果" vs "苹果手机").
    return any(
        len(candidate) > len(value) and candidate in normalized_question
        for candidate in column_values
    )


def _is_unique_enum_surface_match(
    value: str,
    normalized_question: str,
    *,
    column_values: tuple[str, ...],
) -> bool:
    if value.isascii() or len(value) < 3 or len(value) > 8:
        return False
    surface = value[1:]
    if len(surface) < 2 or surface not in normalized_question:
        return False
    return sum(candidate.endswith(surface) for candidate in column_values) == 1


def _is_unique_ascii_component_match(
    value: str,
    normalized_question: str,
    *,
    column_values: tuple[str, ...],
) -> bool:
    """Match a model-like ASCII component to one catalog value in a column."""

    components = _ascii_component_surfaces(value)
    for component in components:
        if (
            re.search(
                rf"(?<![a-z0-9]){re.escape(component)}(?![a-z0-9])",
                normalized_question,
            )
            is None
        ):
            continue
        matching_values = {
            candidate
            for candidate in column_values
            if re.search(
                rf"(?<![a-z0-9]){re.escape(component)}(?![a-z0-9])",
                candidate,
            )
        }
        if len(matching_values) == 1:
            return True
    return False


def _ascii_component_surfaces(value: str) -> set[str]:
    components = {
        token
        for token in ASCII_TOKEN.findall(value)
        if len(token) >= 3
        or (
            len(token) == 2
            and any(character.isdigit() for character in token)
            and any(character.isalpha() for character in token)
        )
    }
    for match in re.finditer(
        r"[a-z0-9]+(?:[- ._/]+[a-z0-9]+)+",
        value,
        re.I,
    ):
        surface = match.group(0).strip().lower()
        alphanumeric = [character for character in surface if character.isalnum()]
        if len(alphanumeric) >= 3:
            components.add(surface)
    return components


def _plausible_model_suffix(value: str) -> bool:
    if not 1 < len(value) <= 64:
        return False
    blocked_prefixes = ("品牌", "系列", "产品", "相机", "耳机", "电动车", "空调")
    if value.startswith(blocked_prefixes):
        return False
    return any(character.isdigit() or character.isalpha() for character in value)
