import asyncio
import sqlite3
from pathlib import Path

import httpx

from nl2sql.customer_service import CustomerQuestion
from nl2sql.models import GenerationResult, SchemaCatalog, SqlValidation
from nl2sql.service import create_app


class FakePipeline:
    def generate_one(self, question: CustomerQuestion) -> GenerationResult:
        return GenerationResult(
            id=question.id,
            query=question.query,
            predicted_sql=(
                'SELECT "品牌", "型号", "价格_元", "内存容量_GB" '
                'FROM "laptop" WHERE "型号" = \'XMA2001-GN\''
            ),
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
        )


def _application(tmp_path: Path):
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
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(catalog.model_dump_json(), encoding="utf-8")
    database_path = tmp_path / "products.sqlite3"
    connection = sqlite3.connect(database_path)
    connection.execute(
        'CREATE TABLE "laptop" ("品牌" TEXT, "型号" TEXT, "价格_元" INTEGER, "内存容量_GB" INTEGER)'
    )
    connection.executemany(
        'INSERT INTO "laptop" VALUES (?, ?, ?, ?)',
        [("小米", "XMA2001-GN", 3999, 8), ("小米", "RedmiBook 13", 4299, 16)],
    )
    connection.commit()
    connection.close()
    return create_app(catalog_path=catalog_path, database_path=database_path)


def _request(app, method: str, path: str, **kwargs) -> httpx.Response:
    async def send() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(send())


def test_service_serves_verified_product_and_trace(tmp_path: Path) -> None:
    app = _application(tmp_path)

    assert _request(app, "GET", "/healthz").json() == {"status": "ok"}
    page = _request(app, "GET", "/").text
    assert "商品咨询" in page
    assert "trace-disclosure" in page
    assert "loading-message" in page
    assert "textContent" in page
    assert "innerHTML" not in page
    response = _request(
        app,
        "POST",
        "/api/chat",
        json={"session_id": "session-1", "message": "小米 XMA2001-GN 笔记本的价格和内存是多少？"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["route"] == "product_fact"
    assert body["evidence"][0]["fields"]["价格_元"] == 3999
    assert body["evidence"][0]["fields"]["内存容量_GB"] == 8
    assert body["result_count"] == 1
    trace = _request(app, "GET", f"/api/traces/{body['trace_id']}")
    assert trace.status_code == 200
    assert trace.json()["sql_executed"] is True
    assert trace.json()["validation_errors"] == []
    assert trace.json()["generated_sql"].startswith("SELECT")
    assert trace.json()["guard_status"] == "answer"


def test_service_clarifies_ambiguity_rejects_orders_and_handles_missing_trace(
    tmp_path: Path,
) -> None:
    app = _application(tmp_path)

    ambiguous = _request(
        app,
        "POST",
        "/api/chat",
        json={"session_id": "session-1", "message": "XMA2001-GN 和 RedmiBook 13 的价格是多少？"},
    )
    assert ambiguous.status_code == 200
    assert ambiguous.json()["route"] == "clarification"
    assert ambiguous.json()["evidence"] == []

    unsupported = _request(
        app,
        "POST",
        "/api/chat",
        json={"session_id": "session-1", "message": "我的订单什么时候发货？"},
    )
    assert unsupported.status_code == 200
    assert unsupported.json()["route"] == "unsupported"
    assert unsupported.json()["evidence"] == []
    missing = _request(app, "GET", "/api/traces/not-found")
    assert missing.status_code == 404
    assert missing.json() == {"detail": "trace not found"}


def test_service_can_run_nl2sql_agent_with_grounded_trace(tmp_path: Path) -> None:
    _application(tmp_path)
    app = create_app(
        catalog_path=tmp_path / "catalog.json",
        database_path=tmp_path / "products.sqlite3",
        agent_mode="nl2sql",
        pipeline=FakePipeline(),
    )
    response = _request(
        app,
        "POST",
        "/api/chat",
        json={"session_id": "session-1", "message": "XMA2001-GN 多少钱？"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["evidence"][0]["fields"]["价格_元"] == 3999
    trace = _request(app, "GET", f"/api/traces/{body['trace_id']}").json()
    assert trace["generated_sql"] is not None
    assert trace["guard_status"] == "answer"


def test_service_rejects_invalid_chat_payload(tmp_path: Path) -> None:
    app = _application(tmp_path)

    empty = _request(
        app,
        "POST",
        "/api/chat",
        json={"session_id": "session-1", "message": ""},
    )
    extra = _request(
        app,
        "POST",
        "/api/chat",
        json={"session_id": "session-1", "message": "查询商品", "unexpected": True},
    )

    assert empty.status_code == 422
    assert extra.status_code == 422
