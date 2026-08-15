from __future__ import annotations

from pathlib import Path
from typing import Literal

from nl2sql.catalog_update import recover_interrupted_catalog_update
from nl2sql.customer_service import (
    ChatRequest,
    ChatResponse,
    CustomerServiceAgent,
    EvidenceAnswerRewriter,
    Nl2SqlCustomerServiceAgent,
    SqlGenerator,
    TraceRecord,
)
from nl2sql.models import SchemaCatalog


def create_app(
    *,
    catalog_path: Path,
    database_path: Path,
    agent_mode: Literal["deterministic", "nl2sql"] = "deterministic",
    pipeline: SqlGenerator | None = None,
    answer_rewriter: EvidenceAnswerRewriter | None = None,
):
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import FileResponse
    except ImportError as exc:
        raise RuntimeError('Install the service runtime with: pip install -e ".[service]"') from exc

    if catalog_path.parent.resolve() == database_path.parent.resolve():
        recover_interrupted_catalog_update(catalog_path.parent)
    catalog = SchemaCatalog.model_validate_json(catalog_path.read_text(encoding="utf-8"))
    if agent_mode == "nl2sql":
        if pipeline is None:
            raise ValueError("pipeline is required when agent_mode='nl2sql'")
        agent = Nl2SqlCustomerServiceAgent(
            catalog,
            database_path,
            pipeline,
            answer_rewriter=answer_rewriter,
        )
    else:
        agent = CustomerServiceAgent(
            catalog,
            database_path,
            answer_rewriter=answer_rewriter,
        )
    app = FastAPI(title="商品咨询客服 Agent", version="0.1.0")
    web_path = Path(__file__).with_name("web") / "index.html"

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(web_path)

    @app.get("/healthz")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        return agent.respond(request)

    @app.get("/api/traces/{trace_id}", response_model=TraceRecord)
    def trace(trace_id: str) -> TraceRecord:
        value = agent.trace(trace_id)
        if value is None:
            raise HTTPException(status_code=404, detail="trace not found")
        return value

    return app
