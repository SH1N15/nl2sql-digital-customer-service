from __future__ import annotations

import json
import uuid
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Literal, Protocol

from pydantic import Field

from nl2sql.config import AnswerStyle
from nl2sql.generation.backend import ModelBackend
from nl2sql.grounded_execution import GroundedExecution, GroundedSqlExecutor
from nl2sql.models import GenerationResult, SchemaCatalog, StrictModel
from nl2sql.pipeline import QuestionLike
from nl2sql.retrieval import MODEL_COLUMN_PRIORITY, table_aliases_for
from nl2sql.verification.sql import SqlVerifier

CustomerRoute = Literal[
    "product_fact",
    "comparison",
    "recommendation",
    "clarification",
    "unsupported",
]

_DOMAIN_ALIASES = {
    "air_conditioner": ("空调",),
    "desktop_computer": ("台式机", "台式电脑", "电脑主机"),
    "digital_camera": ("相机", "微单", "单反", "卡片机"),
    "electric_vehicle": ("电动车", "电动自行车"),
    "headphones": ("耳机",),
    "laptop": ("笔记本", "笔记本电脑"),
}
_COMPARISON_MARKERS = ("对比", "比较", "区别", "差别", "哪个", "哪台", "哪款")
_RECOMMENDATION_MARKERS = ("推荐", "预算", "性价比", "适合")
_UNSUPPORTED_MARKERS = ("订单", "物流", "退款", "退货", "发货")
_TRANSACTION_MARKERS = ("销售", "渠道", "促销", "交易", "销量", "业务日期", "仓库")
_FIELD_MARKERS = {
    "价格": ("价格_元", "官方指导价", "日常销售价"),
    "售价": ("价格_元", "官方指导价", "日常销售价"),
    "库存": ("库存数量", "可售库存量", "期末库存量"),
    "现货": ("是否现货",),
    "续航": ("续航时间_小时", "耳机续航时长_h", "续航里程_km", "续航张数_张"),
    "内存": ("内存容量_GB", "标配内存GB"),
    "硬盘": ("硬盘容量_GB", "标配硬盘容量GB", "固态硬盘容量_GB"),
    "重量": ("整机重量_kg", "产品净重_kg", "耳机重量_g", "机身重量_g"),
    "降噪": ("主动降噪", "通话降噪"),
    "能效": ("能效等级",),
    "制冷": ("制冷量_W",),
    "适用面积": ("适用面积_平方米",),
}
_MAX_EVIDENCE_ITEMS = 20
_MAX_TRACE_RECORDS = 512
_DISPLAY_UNITS = (
    ("_立方米每小时", "立方米/小时"),
    ("_平方米", "平方米"),
    ("_张每秒", "张/秒"),
    ("_小时", "小时"),
    ("_分钟", "分钟"),
    ("_nits", "nits"),
    ("_GHz", "GHz"),
    ("_MHz", "MHz"),
    ("_mAh", "mAh"),
    ("_Wh", "Wh"),
    ("_GB", "GB"),
    ("_TB", "TB"),
    ("_km", "km"),
    ("_kg", "kg"),
    ("_dB", "dB"),
    ("_Hz", "Hz"),
    ("_元", "元"),
    ("_W", "W"),
    ("_g", "g"),
    ("_h", "小时"),
    ("_℃", "℃"),
    ("_张", "张"),
)


class Evidence(StrictModel):
    title: str
    fields: dict[str, str | int | float | None]


class ChatRequest(StrictModel):
    session_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=1000)
    answer_style: AnswerStyle = "fast"


class ChatResponse(StrictModel):
    answer: str
    route: CustomerRoute
    evidence: list[Evidence] = Field(default_factory=list)
    clarification: list[str] = Field(default_factory=list)
    result_count: int = Field(default=0, ge=0)
    trace_id: str


class TraceRecord(StrictModel):
    trace_id: str
    route: CustomerRoute
    matched_models: list[str] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)
    sql_executed: bool = False
    generated_sql: str | None = None
    guard_status: str | None = None
    guard_reasons: list[str] = Field(default_factory=list)
    missing_models: list[str] = Field(default_factory=list)
    answer_style: AnswerStyle = "fast"
    answer_model: str | None = None
    answer_model_latency_seconds: float | None = None
    answer_fallback_reason: str | None = None


@dataclass(frozen=True)
class ProductMatch:
    table: str
    model_column: str
    model: str


class SqlGenerator(Protocol):
    def generate_one(self, question: QuestionLike) -> GenerationResult: ...


@dataclass(frozen=True)
class CustomerQuestion:
    id: str
    query: str


@dataclass(frozen=True)
class AnswerRewriteResult:
    answer: str
    style: AnswerStyle
    model_name: str | None = None
    latency_seconds: float | None = None
    fallback_reason: str | None = None


class EvidenceAnswerRewriter:
    """Use a small model to select a safe answer style, never to write facts."""

    _INSTRUCTIONS = """你是商品客服的语气选择器，不是商品知识模型。
你不能编写任何商品名、型号、数字、参数、版本或事实。
只输出严格 JSON，且只能包含两个字段：
{"opening_style":"warm|direct","closing_style":"none|continue"}。
不要输出 SQL、Markdown、解释或分析。"""

    RESPONSE_FORMAT = {
        "type": "json_schema",
        "json_schema": {
            "name": "answer_style",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {
                    "opening_style": {"type": "string", "enum": ["warm", "direct"]},
                    "closing_style": {"type": "string", "enum": ["none", "continue"]},
                },
                "required": ["opening_style", "closing_style"],
                "additionalProperties": False,
            },
        },
    }

    def __init__(self, backend: ModelBackend) -> None:
        self._backend = backend

    def rewrite(
        self,
        *,
        question: str,
        route: CustomerRoute,
        evidence: list[Evidence],
        result_count: int,
        fallback_answer: str,
    ) -> AnswerRewriteResult:
        prompt = json.dumps(
            {
                "route": route,
                "result_count": result_count,
                "evidence_item_count": len(evidence),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        response = None
        try:
            response = self._backend.generate(
                instructions=self._INSTRUCTIONS,
                prompt=prompt,
            )
            opening_style, closing_style = _parse_answer_styles(response.text)
            answer = _compose_natural_answer(
                route,
                evidence,
                result_count=result_count,
                opening_style=opening_style,
                closing_style=closing_style,
            )
        except Exception as exc:
            return AnswerRewriteResult(
                answer=fallback_answer,
                style="fast",
                model_name=self._backend.model_name,
                latency_seconds=(response.latency_seconds if response is not None else None),
                fallback_reason=_answer_fallback_reason(exc),
            )
        return AnswerRewriteResult(
            answer=answer,
            style="natural",
            model_name=self._backend.model_name,
            latency_seconds=response.latency_seconds,
        )


class GroundedAnswerComposer:
    """Render customer-facing text from verified evidence only."""

    def compose(
        self,
        route: CustomerRoute,
        evidence: list[Evidence],
        *,
        result_count: int | None = None,
    ) -> str:
        total = len(evidence) if result_count is None else result_count
        if not evidence:
            return "商品库中没有找到匹配结果；请确认型号或调整筛选条件。"

        rendered = [self._render_item(item) for item in evidence]
        omitted = max(0, total - len(evidence))
        suffix = f" 另有 {omitted} 款未在当前页面展开。" if omitted else ""
        if route == "comparison":
            return f"共查到 {total} 款商品，按相同字段列出：\n" + "\n".join(rendered) + suffix
        if route == "recommendation":
            ranked = [f"{index}. {item}" for index, item in enumerate(rendered, start=1)]
            return (
                f"按查询条件共筛选到 {total} 款，以下保持查询结果顺序：\n"
                + "\n".join(ranked)
                + suffix
            )
        if len(evidence) == 1:
            return f"查到 {rendered[0]}。"
        numbered = [f"{index}. {item}" for index, item in enumerate(rendered, start=1)]
        return f"共查到 {total} 款商品：\n" + "\n".join(numbered) + suffix

    @staticmethod
    def _render_item(item: Evidence) -> str:
        facts = [
            f"{_display_field_name(key)}：{_display_field_value(key, value)}"
            for key, value in item.fields.items()
            if value is not None and not _is_identity_column(key)
        ]
        return f"{item.title}：{'；'.join(facts)}" if facts else item.title


class CustomerServiceAgent:
    """Conservative product-consulting agent backed by verified read-only SQL.

    The deterministic mode intentionally serves only unambiguous named products.
    A fine-tuned NL2SQL generator will later implement safe constrained retrieval
    and recommendation queries behind the same response contract.
    """

    def __init__(
        self,
        catalog: SchemaCatalog,
        database_path: Path,
        *,
        answer_rewriter: EvidenceAnswerRewriter | None = None,
        max_trace_records: int = _MAX_TRACE_RECORDS,
    ) -> None:
        self._catalog = catalog
        self._verifier = SqlVerifier(catalog, database_path=database_path)
        self._columns = {
            table.name: {column.name for column in table.columns} for table in catalog.tables
        }
        self._model_values = self._build_model_values()
        self._answer_rewriter = answer_rewriter
        self._traces: OrderedDict[str, TraceRecord] = OrderedDict()
        self._max_trace_records = max(1, max_trace_records)
        self._lock = Lock()

    def respond(self, request: ChatRequest) -> ChatResponse:
        message = request.message.strip()
        trace_id = uuid.uuid4().hex
        route = self._route(message)
        matches = self._matches(message)
        if route == "unsupported":
            return self._store(
                ChatResponse(
                    answer="我目前只支持商品参数、价格、库存、对比和推荐咨询，暂不处理订单或物流问题。",
                    route="unsupported",
                    trace_id=trace_id,
                ),
                TraceRecord(trace_id=trace_id, route="unsupported"),
            )
        if route == "recommendation" and not matches:
            return self._clarify(
                trace_id,
                "为了给出有依据的推荐，请告诉我商品品类、预算，以及最看重的 1—2 项条件。",
                ["商品品类", "预算", "核心条件（如续航、重量、降噪或库存）"],
                matches,
            )
        if route == "comparison" and len(matches) < 2:
            return self._clarify(
                trace_id,
                "请提供至少两个明确的商品型号，我才能按相同字段为你比较。",
                ["第一个商品型号", "第二个商品型号"],
                matches,
            )
        if len(matches) == 0:
            return self._clarify(
                trace_id,
                "请告诉我具体的商品型号或品类；我会基于商品库中的数据回答。",
                ["商品型号或品类"],
                matches,
            )
        if len(matches) > 1 and route == "product_fact":
            return self._clarify(
                trace_id,
                "我找到了多个可能的商品，请确认具体型号后再查询。",
                ["具体型号"],
                matches,
            )
        if route == "recommendation":
            return self._clarify(
                trace_id,
                "我已识别到商品信息，但条件推荐将在微调 SQL 工具接入后提供。"
                "请先给出预算和排序偏好。",
                ["预算", "排序偏好"],
                matches,
            )
        return self._lookup(
            trace_id,
            route,
            message,
            matches,
            answer_style=request.answer_style,
        )

    def trace(self, trace_id: str) -> TraceRecord | None:
        with self._lock:
            return self._traces.get(trace_id)

    def _route(self, message: str) -> CustomerRoute:
        return _route_message(message)

    def _build_model_values(self) -> dict[str, list[ProductMatch]]:
        values: dict[str, list[ProductMatch]] = defaultdict(list)
        for table in self._catalog.tables:
            model_column = next(
                (name for name in MODEL_COLUMN_PRIORITY if name in self._columns[table.name]),
                None,
            )
            if model_column is None:
                continue
        # ValueGrounder keeps a private index; query the source through the same
        # verifier connection instead of duplicating an unsafe SQL executor.
        for table in self._catalog.tables:
            model_column = next(
                (name for name in MODEL_COLUMN_PRIORITY if name in self._columns[table.name]),
                None,
            )
            if model_column is None:
                continue
            quoted_table = _quote_identifier(table.name)
            quoted_column = _quote_identifier(model_column)
            rows = self._verifier.execute_rows(
                f"SELECT DISTINCT {quoted_column} FROM {quoted_table} "
                f"WHERE {quoted_column} IS NOT NULL"
            )
            for (value,) in rows:
                if isinstance(value, str) and value.strip():
                    values[value.lower()].append(
                        ProductMatch(table.name, model_column, value.strip())
                    )
        return values

    def _matches(self, message: str) -> list[ProductMatch]:
        lowered = message.lower()
        matches = [
            match
            for model, candidates in self._model_values.items()
            if len(model) >= 3 and model in lowered
            for match in candidates
        ]
        preferred_tables = self._preferred_tables(lowered)
        if preferred_tables:
            preferred = [match for match in matches if match.table in preferred_tables]
            if preferred:
                matches = preferred
        unique = {(match.table, match.model_column, match.model): match for match in matches}
        return sorted(unique.values(), key=lambda match: (match.table, match.model))

    def _preferred_tables(self, lowered_message: str) -> set[str]:
        if any(marker in lowered_message for marker in _TRANSACTION_MARKERS):
            return {
                "computer_join_main",
                "computer_join_config",
                "computer_join_price",
            }
        if "笔记本" in lowered_message or "笔记本电脑" in lowered_message:
            return {"laptop"}
        preferred = {
            table
            for table, aliases in _DOMAIN_ALIASES.items()
            if any(alias in lowered_message for alias in aliases)
        }
        preferred.update(
            table.name
            for table in self._catalog.tables
            if table.name in self._catalog.table_aliases
            and any(
                alias.casefold() in lowered_message
                for alias in table_aliases_for(self._catalog, table.name)
            )
        )
        return preferred

    def _lookup(
        self,
        trace_id: str,
        route: CustomerRoute,
        message: str,
        matches: list[ProductMatch],
        *,
        answer_style: AnswerStyle,
    ) -> ChatResponse:
        table_names = {match.table for match in matches}
        if len(table_names) != 1:
            return self._clarify(
                trace_id,
                "这些商品来自不同品类；请说明希望比较的字段或先选择一个品类。",
                ["比较字段或目标品类"],
                matches,
            )
        table = next(iter(table_names))
        requested_columns = self._requested_columns(table, message)
        model_column = matches[0].model_column
        columns = _unique_preserving_order(["品牌", model_column, *requested_columns])
        columns = [column for column in columns if column in self._columns[table]]
        literals = ", ".join(_quote_literal(match.model) for match in matches)
        sql = (
            f"SELECT {', '.join(_quote_identifier(column) for column in columns)} "
            f"FROM {_quote_identifier(table)} "
            f"WHERE {_quote_identifier(model_column)} IN ({literals})"
        )
        validation = self._verifier.validate(sql)
        trace = TraceRecord(
            trace_id=trace_id,
            route=route,
            matched_models=[match.model for match in matches],
            validation_errors=validation.errors,
            sql_executed=validation.valid,
            generated_sql=sql,
            guard_status="answer" if validation.valid else "invalid_sql",
        )
        if not validation.valid:
            return self._store(
                ChatResponse(
                    answer="这次查询未能通过安全校验，请换一种描述或提供更明确的型号。",
                    route="clarification",
                    clarification=["具体型号"],
                    trace_id=trace_id,
                ),
                trace,
            )
        rows = self._verifier.execute_rows(sql)
        evidence = [
            Evidence(
                title=f"{row[0]} {row[1]}",
                fields={column: value for column, value in zip(columns, row, strict=True)},
            )
            for row in rows
        ]
        answer_result = _render_answer(
            route=route,
            question=message,
            evidence=evidence,
            result_count=len(rows),
            requested_style=answer_style,
            rewriter=self._answer_rewriter,
        )
        trace.answer_style = answer_result.style
        trace.answer_model = answer_result.model_name
        trace.answer_model_latency_seconds = answer_result.latency_seconds
        trace.answer_fallback_reason = answer_result.fallback_reason
        return self._store(
            ChatResponse(
                answer=answer_result.answer,
                route=route,
                evidence=evidence,
                result_count=len(rows),
                trace_id=trace_id,
            ),
            trace,
        )

    def _requested_columns(self, table: str, message: str) -> list[str]:
        columns = self._columns[table]
        selected = [
            candidate
            for marker, candidates in _FIELD_MARKERS.items()
            if marker in message
            for candidate in candidates
            if candidate in columns
        ]
        if selected:
            return _unique_preserving_order(selected)
        return [column for column in ("价格_元", "库存数量") if column in columns]

    def _clarify(
        self,
        trace_id: str,
        answer: str,
        fields: list[str],
        matches: list[ProductMatch],
    ) -> ChatResponse:
        return self._store(
            ChatResponse(
                answer=answer,
                route="clarification",
                clarification=fields,
                trace_id=trace_id,
            ),
            TraceRecord(
                trace_id=trace_id,
                route="clarification",
                matched_models=[match.model for match in matches],
            ),
        )

    def _store(self, response: ChatResponse, trace: TraceRecord) -> ChatResponse:
        with self._lock:
            self._traces[trace.trace_id] = trace
            self._traces.move_to_end(trace.trace_id)
            while len(self._traces) > self._max_trace_records:
                self._traces.popitem(last=False)
        return response


class Nl2SqlCustomerServiceAgent:
    """v5 SQL proposal plus grounded execution and customer-safe abstention."""

    def __init__(
        self,
        catalog: SchemaCatalog,
        database_path: Path,
        pipeline: SqlGenerator,
        *,
        answer_rewriter: EvidenceAnswerRewriter | None = None,
        max_trace_records: int = _MAX_TRACE_RECORDS,
    ) -> None:
        self._pipeline = pipeline
        self._executor = GroundedSqlExecutor(catalog, database_path)
        self._answer_rewriter = answer_rewriter
        self._traces: OrderedDict[str, TraceRecord] = OrderedDict()
        self._max_trace_records = max(1, max_trace_records)
        self._lock = Lock()

    def respond(self, request: ChatRequest) -> ChatResponse:
        message = request.message.strip()
        trace_id = uuid.uuid4().hex
        route = _route_message(message)
        if route == "unsupported":
            return self._store(
                ChatResponse(
                    answer="我目前只支持商品参数、价格、库存、对比和推荐咨询，暂不处理订单或物流问题。",
                    route="unsupported",
                    trace_id=trace_id,
                ),
                TraceRecord(trace_id=trace_id, route="unsupported"),
            )

        generated = self._pipeline.generate_one(CustomerQuestion(id=trace_id, query=message))
        outcome = self._executor.execute(message, generated.predicted_sql)
        trace = TraceRecord(
            trace_id=trace_id,
            route=route,
            validation_errors=outcome.validation.errors,
            sql_executed=outcome.status not in {"invalid_sql", "constraint_mismatch"},
            generated_sql=outcome.sql,
            guard_status=outcome.status,
            guard_reasons=list(
                dict.fromkeys([*generated.postprocess_reasons, *outcome.reason_codes])
            ),
            missing_models=outcome.missing_models,
        )
        if outcome.status == "invalid_sql":
            return self._store(
                ChatResponse(
                    answer="这次查询没有通过安全校验，请换一种描述或提供更明确的商品型号。",
                    route="clarification",
                    clarification=["商品品类", "具体型号或筛选条件"],
                    trace_id=trace_id,
                ),
                trace,
            )
        if outcome.status == "constraint_mismatch":
            return self._store(
                ChatResponse(
                    answer=(
                        "问题中的数值条件与生成查询的单位或比较方式不一致，"
                        "为避免返回不符合条件的商品，请确认数值和单位后重试。"
                    ),
                    route="clarification",
                    clarification=["数值范围", "单位或版本条件"],
                    trace_id=trace_id,
                ),
                trace,
            )
        if outcome.status == "no_match":
            missing = "、".join(outcome.missing_models)
            if missing:
                answer = (
                    f"当前商品库中没有找到型号“{missing}”。请检查型号名称，或告诉我品类和筛选条件。"
                )
            else:
                answer = (
                    "当前没有商品同时满足这些条件。你可以放宽预算、库存、规格或场景条件，"
                    "我再帮你重新筛选。"
                )
            return self._store(
                ChatResponse(
                    answer=answer,
                    route=route,
                    clarification=["确认商品型号或调整筛选条件"],
                    trace_id=trace_id,
                ),
                trace,
            )

        result_count = len(outcome.rows)
        evidence = _execution_evidence(outcome, limit=_MAX_EVIDENCE_ITEMS)
        if outcome.status == "partial_comparison":
            found = "、".join(outcome.returned_models) or "部分记录"
            missing = "、".join(outcome.missing_models)
            return self._store(
                ChatResponse(
                    answer=(
                        f"目前只查到 {found}；商品库未找到 {missing}。"
                        "数据不完整，因此暂不判断哪款更优。"
                    ),
                    route=route,
                    evidence=evidence,
                    clarification=["确认缺失型号或改为比较已查到的商品"],
                    result_count=result_count,
                    trace_id=trace_id,
                ),
                trace,
            )
        answer_result = _render_answer(
            route=route,
            question=message,
            evidence=evidence,
            result_count=result_count,
            requested_style=request.answer_style,
            rewriter=self._answer_rewriter,
        )
        trace.answer_style = answer_result.style
        trace.answer_model = answer_result.model_name
        trace.answer_model_latency_seconds = answer_result.latency_seconds
        trace.answer_fallback_reason = answer_result.fallback_reason
        return self._store(
            ChatResponse(
                answer=answer_result.answer,
                route=route,
                evidence=evidence,
                result_count=result_count,
                trace_id=trace_id,
            ),
            trace,
        )

    def trace(self, trace_id: str) -> TraceRecord | None:
        with self._lock:
            return self._traces.get(trace_id)

    def _store(self, response: ChatResponse, trace: TraceRecord) -> ChatResponse:
        with self._lock:
            self._traces[trace.trace_id] = trace
            self._traces.move_to_end(trace.trace_id)
            while len(self._traces) > self._max_trace_records:
                self._traces.popitem(last=False)
        return response


def _route_message(message: str) -> CustomerRoute:
    if any(marker in message for marker in _UNSUPPORTED_MARKERS):
        return "unsupported"
    if any(marker in message for marker in _COMPARISON_MARKERS):
        return "comparison"
    if any(marker in message for marker in _RECOMMENDATION_MARKERS):
        return "recommendation"
    return "product_fact"


def _execution_evidence(
    outcome: GroundedExecution,
    *,
    limit: int = _MAX_EVIDENCE_ITEMS,
) -> list[Evidence]:
    evidence: list[Evidence] = []
    for row_number, row in enumerate(outcome.rows[:limit], start=1):
        fields = _unique_row_fields(outcome.columns, row)
        identity_values = [
            str(value)
            for column, value in zip(outcome.columns, row, strict=True)
            if value is not None and _is_identity_column(column)
        ]
        title = " ".join(dict.fromkeys(identity_values)) or f"结果 {row_number}"
        evidence.append(Evidence(title=title, fields=fields))
    return evidence


def _unique_row_fields(
    columns: list[str], row: list[str | int | float | None]
) -> dict[str, str | int | float | None]:
    fields: dict[str, str | int | float | None] = {}
    occurrences: dict[str, int] = defaultdict(int)
    for column, value in zip(columns, row, strict=True):
        occurrences[column] += 1
        suffix = f" ({occurrences[column]})" if occurrences[column] > 1 else ""
        fields[f"{column}{suffix}"] = value
    return fields


def _is_identity_column(column: str) -> bool:
    unqualified = column.rsplit(".", maxsplit=1)[-1].strip('"`[]')
    return unqualified in {"品牌", "品牌名称", *MODEL_COLUMN_PRIORITY}


def _quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _quote_literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _unique_preserving_order(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _display_field_name(field: str) -> str:
    unqualified = field.rsplit(".", maxsplit=1)[-1].strip('"`[]')
    duplicate_suffix = ""
    if unqualified.endswith(")") and " (" in unqualified:
        unqualified, duplicate_suffix = unqualified.rsplit(" (", maxsplit=1)
        duplicate_suffix = f" ({duplicate_suffix}"
    for suffix, _unit in _DISPLAY_UNITS:
        if unqualified.endswith(suffix):
            unqualified = unqualified[: -len(suffix)]
            break
    return unqualified.replace("_", " ") + duplicate_suffix


def _display_field_value(field: str, value: str | int | float | None) -> str:
    if value is None:
        return "暂无数据"
    if isinstance(value, float) and value.is_integer():
        rendered = str(int(value))
    elif isinstance(value, (int, float)):
        rendered = f"{value:g}"
    else:
        rendered = str(value)
    unqualified = field.rsplit(".", maxsplit=1)[-1].split(" (", maxsplit=1)[0]
    unit = next((unit for suffix, unit in _DISPLAY_UNITS if unqualified.endswith(suffix)), "")
    return f"{rendered} {unit}" if unit else rendered


def _format_answer(
    route: CustomerRoute,
    evidence: list[Evidence],
    *,
    result_count: int | None = None,
) -> str:
    return GroundedAnswerComposer().compose(
        route,
        evidence,
        result_count=result_count,
    )


def _render_answer(
    *,
    route: CustomerRoute,
    question: str,
    evidence: list[Evidence],
    result_count: int,
    requested_style: AnswerStyle,
    rewriter: EvidenceAnswerRewriter | None,
) -> AnswerRewriteResult:
    fallback = _format_answer(route, evidence, result_count=result_count)
    if requested_style != "natural":
        return AnswerRewriteResult(answer=fallback, style="fast")
    if rewriter is None:
        return AnswerRewriteResult(
            answer=fallback,
            style="fast",
            fallback_reason="answer-model-unconfigured",
        )
    return rewriter.rewrite(
        question=question,
        route=route,
        evidence=evidence,
        result_count=result_count,
        fallback_answer=fallback,
    )


def _parse_answer_styles(text: str) -> tuple[str, str]:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            stripped = "\n".join(lines[1:-1]).strip()
    payload = json.loads(stripped)
    if not isinstance(payload, dict) or set(payload) != {"opening_style", "closing_style"}:
        raise ValueError("answer model must return exactly two style fields")
    opening_style = payload["opening_style"]
    closing_style = payload["closing_style"]
    if opening_style not in {"warm", "direct"}:
        raise ValueError("answer model returned an unsupported opening style")
    if closing_style not in {"none", "continue"}:
        raise ValueError("answer model returned an unsupported closing style")
    return opening_style, closing_style


def _answer_fallback_reason(exc: Exception) -> str:
    error_type = type(exc).__name__
    if isinstance(exc, ValueError):
        detail = " ".join(str(exc).split())[:160]
        if detail:
            return f"{error_type}: {detail}"
    return error_type


def _compose_natural_answer(
    route: CustomerRoute,
    evidence: list[Evidence],
    *,
    result_count: int,
    opening_style: str,
    closing_style: str,
) -> str:
    deterministic = _format_answer(route, evidence, result_count=result_count)
    opening = "我帮你查了一下：\n" if opening_style == "warm" else "查询结果如下：\n"
    closing = "\n如果还想了解其他参数，可以继续告诉我。" if closing_style == "continue" else ""
    return opening + deterministic + closing
