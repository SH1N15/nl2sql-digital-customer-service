import sqlite3
from pathlib import Path

from nl2sql.customer_service import (
    ChatRequest,
    CustomerQuestion,
    CustomerServiceAgent,
    Evidence,
    EvidenceAnswerRewriter,
    GroundedAnswerComposer,
    Nl2SqlCustomerServiceAgent,
)
from nl2sql.generation.backend import BackendResponse
from nl2sql.models import ColumnSchema, GenerationResult, SchemaCatalog, SqlValidation


class FakePipeline:
    def __init__(self, sql: str, *, postprocess_reasons: list[str] | None = None) -> None:
        self.sql = sql
        self.postprocess_reasons = postprocess_reasons or []
        self.questions: list[CustomerQuestion] = []

    def generate_one(self, question: CustomerQuestion) -> GenerationResult:
        self.questions.append(question)
        return GenerationResult(
            id=question.id,
            query=question.query,
            predicted_sql=self.sql,
            latency_seconds=0.01,
            provider="test",
            model="test",
            reasoning_effort="none",
            prompt_version="test",
            cache_key="test",
            validation=SqlValidation(
                valid=True,
                parse_ok=True,
                readonly=True,
                identifiers_ok=True,
            ),
            postprocess_reasons=self.postprocess_reasons,
        )


class FakeAnswerBackend:
    identity = "test-answer"
    model_name = "Qwen3.5-0.8B"
    reasoning_effort = "none"

    def __init__(self, text: str, *, error: Exception | None = None) -> None:
        self.text = text
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def generate(self, *, instructions: str, prompt: str) -> BackendResponse:
        self.calls.append((instructions, prompt))
        if self.error is not None:
            raise self.error
        return BackendResponse(text=self.text, latency_seconds=0.02)


def _catalog_and_database(tmp_path: Path) -> tuple[SchemaCatalog, Path]:
    catalog = SchemaCatalog.model_validate(
        {
            "ddl": (
                'CREATE TABLE "laptop" ("品牌" TEXT, "型号" TEXT, '
                '"价格_元" INTEGER, "内存容量_GB" INTEGER);'
            ),
            "tables": [
                {
                    "name": "laptop",
                    "row_count": 2,
                    "columns": [
                        {"name": "品牌", "declared_type": "TEXT", "nullable": True},
                        {"name": "型号", "declared_type": "TEXT", "nullable": True},
                        {"name": "价格_元", "declared_type": "INTEGER", "nullable": True},
                        {"name": "内存容量_GB", "declared_type": "INTEGER", "nullable": True},
                    ],
                }
            ],
        }
    )
    path = tmp_path / "products.sqlite3"
    connection = sqlite3.connect(path)
    connection.execute(
        'CREATE TABLE "laptop" ("品牌" TEXT, "型号" TEXT, "价格_元" INTEGER, "内存容量_GB" INTEGER)'
    )
    connection.executemany(
        'INSERT INTO "laptop" VALUES (?, ?, ?, ?)',
        [("小米", "XMA2001-GN", 3999, 8), ("小米", "RedmiBook 13", 3999, 16)],
    )
    connection.commit()
    connection.close()
    return catalog, path


def _agent(tmp_path: Path) -> CustomerServiceAgent:
    catalog, path = _catalog_and_database(tmp_path)
    return CustomerServiceAgent(catalog, path)


def _nl2sql_agent(
    tmp_path: Path,
    sql: str,
    *,
    answer_rewriter: EvidenceAnswerRewriter | None = None,
) -> tuple[Nl2SqlCustomerServiceAgent, FakePipeline]:
    catalog, path = _catalog_and_database(tmp_path)
    pipeline = FakePipeline(sql)
    return (
        Nl2SqlCustomerServiceAgent(
            catalog,
            path,
            pipeline,
            answer_rewriter=answer_rewriter,
        ),
        pipeline,
    )


def test_agent_returns_verified_product_evidence(tmp_path: Path) -> None:
    response = _agent(tmp_path).respond(
        ChatRequest(session_id="s", message="XMA2001-GN 的价格和内存是多少？")
    )
    assert response.route == "product_fact"
    assert response.evidence[0].fields["价格_元"] == 3999
    assert response.evidence[0].fields["内存容量_GB"] == 8
    assert response.result_count == 1
    assert "价格：3999 元" in response.answer
    assert "内存容量：8 GB" in response.answer


def test_answer_composer_describes_every_comparison_candidate() -> None:
    evidence = [
        Evidence(title="小米 A", fields={"品牌": "小米", "型号": "A", "价格_元": 3999}),
        Evidence(title="联想 B", fields={"品牌": "联想", "型号": "B", "价格_元": 4299}),
    ]

    answer = GroundedAnswerComposer().compose("comparison", evidence)

    assert "小米 A：价格：3999 元" in answer
    assert "联想 B：价格：4299 元" in answer
    assert "更好" not in answer


def test_answer_composer_preserves_recommendation_order_and_reports_omitted() -> None:
    evidence = [
        Evidence(title="商品 A", fields={"价格_元": 2999}),
        Evidence(title="商品 B", fields={"价格_元": 3999}),
    ]

    answer = GroundedAnswerComposer().compose(
        "recommendation",
        evidence,
        result_count=5,
    )

    assert answer.index("1. 商品 A") < answer.index("2. 商品 B")
    assert "另有 3 款" in answer


def test_agent_routes_explicit_laptop_to_standalone_table(tmp_path: Path) -> None:
    response = _agent(tmp_path).respond(
        ChatRequest(session_id="s", message="小米 XMA2001-GN 笔记本的价格是多少？")
    )
    assert response.route == "product_fact"
    assert response.evidence[0].title == "小米 XMA2001-GN"


def test_plain_result_list_is_not_misclassified_as_recommendation(tmp_path: Path) -> None:
    response = _agent(tmp_path).respond(
        ChatRequest(session_id="s", message="XMA2001-GN 的参数有哪些？")
    )

    assert response.route == "product_fact"


def test_agent_requests_two_models_for_comparison(tmp_path: Path) -> None:
    response = _agent(tmp_path).respond(ChatRequest(session_id="s", message="比较 XMA2001-GN"))
    assert response.route == "clarification"
    assert "第二个商品型号" in response.clarification


def test_agent_does_not_answer_unsupported_order_requests(tmp_path: Path) -> None:
    response = _agent(tmp_path).respond(
        ChatRequest(session_id="s", message="我的订单什么时候发货？")
    )
    assert response.route == "unsupported"
    assert not response.evidence


def test_nl2sql_agent_returns_grounded_evidence_and_trace(tmp_path: Path) -> None:
    agent, pipeline = _nl2sql_agent(
        tmp_path,
        'SELECT "品牌", "型号", "价格_元" FROM "laptop" WHERE "型号" = \'XMA2001-GN\'',
    )
    pipeline.postprocess_reasons = ["explicit-brand-identity"]

    response = agent.respond(ChatRequest(session_id="s", message="XMA2001-GN 多少钱？"))
    trace = agent.trace(response.trace_id)

    assert response.route == "product_fact"
    assert response.evidence[0].title == "小米 XMA2001-GN"
    assert response.evidence[0].fields["价格_元"] == 3999
    assert pipeline.questions[0].query == "XMA2001-GN 多少钱？"
    assert trace is not None
    assert trace.guard_status == "answer"
    assert trace.generated_sql == pipeline.sql
    assert trace.guard_reasons == ["explicit-brand-identity"]


def test_nl2sql_agent_can_naturalize_verified_evidence(tmp_path: Path) -> None:
    backend = FakeAnswerBackend('{"opening_style":"warm","closing_style":"continue"}')
    agent, _pipeline = _nl2sql_agent(
        tmp_path,
        'SELECT "品牌", "型号", "价格_元" FROM "laptop" WHERE "型号" = \'XMA2001-GN\'',
        answer_rewriter=EvidenceAnswerRewriter(backend),
    )

    response = agent.respond(
        ChatRequest(
            session_id="s",
            message="XMA2001-GN 多少钱？",
            answer_style="natural",
        )
    )
    trace = agent.trace(response.trace_id)

    assert response.answer == (
        "我帮你查了一下：\n"
        "查到 小米 XMA2001-GN：价格：3999 元。\n"
        "如果还想了解其他参数，可以继续告诉我。"
    )
    assert len(backend.calls) == 1
    assert "predicted_sql" not in backend.calls[0][1]
    assert "XMA2001-GN" not in backend.calls[0][1]
    assert "3999" not in backend.calls[0][1]
    assert trace is not None
    assert trace.answer_style == "natural"
    assert trace.answer_model == "Qwen3.5-0.8B"
    assert trace.answer_model_latency_seconds == 0.02
    assert trace.answer_fallback_reason is None


def test_natural_answer_hallucination_falls_back_to_fast_answer(tmp_path: Path) -> None:
    backend = FakeAnswerBackend(
        '{"answer":"这款小米 XMA2001-GN 手机以 3999 元发售，当前为未激活版本。"}'
    )
    agent, _pipeline = _nl2sql_agent(
        tmp_path,
        'SELECT "品牌", "型号", "价格_元" FROM "laptop" WHERE "型号" = \'XMA2001-GN\'',
        answer_rewriter=EvidenceAnswerRewriter(backend),
    )

    response = agent.respond(
        ChatRequest(session_id="s", message="XMA2001-GN 多少钱？", answer_style="natural")
    )
    trace = agent.trace(response.trace_id)

    assert "3999 元" in response.answer
    assert "手机" not in response.answer
    assert "未激活版本" not in response.answer
    assert trace is not None
    assert trace.answer_style == "fast"
    assert trace.answer_fallback_reason == (
        "ValueError: answer model must return exactly two style fields"
    )


def test_natural_answer_without_configured_model_falls_back(tmp_path: Path) -> None:
    agent, _pipeline = _nl2sql_agent(
        tmp_path,
        'SELECT "品牌", "型号", "价格_元" FROM "laptop" WHERE "型号" = \'XMA2001-GN\'',
    )

    response = agent.respond(
        ChatRequest(session_id="s", message="XMA2001-GN 多少钱？", answer_style="natural")
    )
    trace = agent.trace(response.trace_id)

    assert "3999 元" in response.answer
    assert trace is not None
    assert trace.answer_style == "fast"
    assert trace.answer_fallback_reason == "answer-model-unconfigured"


def test_nl2sql_agent_reports_verified_empty_result(tmp_path: Path) -> None:
    agent, _pipeline = _nl2sql_agent(
        tmp_path,
        'SELECT "品牌", "型号" FROM "laptop" WHERE "型号" = \'不存在型号\'',
    )

    response = agent.respond(ChatRequest(session_id="s", message="不存在型号有货吗？"))
    trace = agent.trace(response.trace_id)

    assert not response.evidence
    assert "没有找到" in response.answer
    assert trace is not None
    assert trace.guard_status == "no_match"
    assert trace.guard_reasons == ["verified-empty-result"]
    assert trace.missing_models == ["不存在型号"]


def test_verified_empty_result_does_not_call_answer_model(tmp_path: Path) -> None:
    backend = FakeAnswerBackend("not used")
    agent, _pipeline = _nl2sql_agent(
        tmp_path,
        'SELECT "品牌", "型号" FROM "laptop" WHERE "型号" = \'不存在型号\'',
        answer_rewriter=EvidenceAnswerRewriter(backend),
    )

    response = agent.respond(
        ChatRequest(session_id="s", message="不存在型号有货吗？", answer_style="natural")
    )

    assert "没有找到型号" in response.answer
    assert backend.calls == []


def test_verified_filter_empty_result_has_customer_facing_answer(tmp_path: Path) -> None:
    agent, _pipeline = _nl2sql_agent(
        tmp_path,
        'SELECT "品牌", "型号" FROM "laptop" WHERE "价格_元" > 99999',
    )

    response = agent.respond(
        ChatRequest(session_id="s", message="价格超过 99999 元的笔记本有哪些？")
    )

    assert response.result_count == 0
    assert "没有商品同时满足这些条件" in response.answer
    assert response.route == "product_fact"


def test_nl2sql_agent_refuses_incomplete_comparison(tmp_path: Path) -> None:
    agent, _pipeline = _nl2sql_agent(
        tmp_path,
        (
            'SELECT "品牌", "型号", "价格_元" FROM "laptop" '
            "WHERE \"型号\" IN ('XMA2001-GN', '不存在型号')"
        ),
    )

    response = agent.respond(ChatRequest(session_id="s", message="比较 XMA2001-GN 和不存在型号"))
    trace = agent.trace(response.trace_id)

    assert response.route == "comparison"
    assert len(response.evidence) == 1
    assert "暂不判断哪款更优" in response.answer
    assert trace is not None
    assert trace.guard_status == "partial_comparison"
    assert trace.missing_models == ["不存在型号"]


def test_nl2sql_agent_rejects_invalid_sql(tmp_path: Path) -> None:
    agent, _pipeline = _nl2sql_agent(tmp_path, 'DELETE FROM "laptop"')

    response = agent.respond(ChatRequest(session_id="s", message="XMA2001-GN 多少钱？"))
    trace = agent.trace(response.trace_id)

    assert response.route == "clarification"
    assert not response.evidence
    assert trace is not None
    assert trace.guard_status == "invalid_sql"
    assert trace.sql_executed is False


def test_nl2sql_agent_does_not_call_model_for_unsupported_request(tmp_path: Path) -> None:
    agent, pipeline = _nl2sql_agent(tmp_path, 'SELECT * FROM "laptop"')

    response = agent.respond(ChatRequest(session_id="s", message="我的订单什么时候发货？"))

    assert response.route == "unsupported"
    assert pipeline.questions == []


def test_nl2sql_agent_clarifies_constraint_mismatch(tmp_path: Path) -> None:
    catalog, path = _catalog_and_database(tmp_path)
    connection = sqlite3.connect(path)
    connection.execute('ALTER TABLE "laptop" ADD COLUMN "固态硬盘容量_GB" INTEGER')
    connection.execute('UPDATE "laptop" SET "固态硬盘容量_GB" = 1000')
    connection.commit()
    connection.close()
    pipeline = FakePipeline('SELECT "型号" FROM "laptop" WHERE "固态硬盘容量_GB" >= 1024')
    expanded_catalog = catalog.model_copy(
        update={
            "tables": [
                catalog.tables[0].model_copy(
                    update={
                        "columns": [
                            *catalog.tables[0].columns,
                            ColumnSchema(
                                name="固态硬盘容量_GB",
                                declared_type="INTEGER",
                                nullable=True,
                            ),
                        ]
                    }
                )
            ]
        }
    )
    agent = Nl2SqlCustomerServiceAgent(expanded_catalog, path, pipeline)

    response = agent.respond(ChatRequest(session_id="s", message="固态硬盘容量1TB及以上的笔记本"))
    trace = agent.trace(response.trace_id)

    assert response.route == "clarification"
    assert trace is not None
    assert trace.guard_status == "constraint_mismatch"
    assert trace.sql_executed is False


def test_agent_evicts_oldest_trace_when_store_is_full(tmp_path: Path) -> None:
    catalog, path = _catalog_and_database(tmp_path)
    agent = CustomerServiceAgent(catalog, path, max_trace_records=1)

    first = agent.respond(ChatRequest(session_id="s", message="XMA2001-GN 的价格是多少？"))
    second = agent.respond(ChatRequest(session_id="s", message="RedmiBook 13 的价格是多少？"))

    assert agent.trace(first.trace_id) is None
    assert agent.trace(second.trace_id) is not None
