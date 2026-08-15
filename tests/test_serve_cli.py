from pathlib import Path

import pytest
import typer

import nl2sql.cli as cli
import nl2sql.service as service


def test_serve_nl2sql_builds_pipeline_and_injects_it(monkeypatch, tmp_path: Path) -> None:
    pipeline = object()
    captured: dict[str, object] = {}
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:8000/v1")

    def fake_pipeline(settings):
        captured["settings"] = settings
        return pipeline

    def fake_create_app(**kwargs):
        captured.update(kwargs)
        return "application"

    monkeypatch.setattr(cli, "_pipeline", fake_pipeline)
    monkeypatch.setattr(service, "create_app", fake_create_app)
    monkeypatch.setattr(
        "uvicorn.run",
        lambda application, **kwargs: captured.update(application=application, **kwargs),
    )

    cli.serve_command(
        host="127.0.0.1",
        port=8123,
        data_artifacts=tmp_path / "data",
        agent_mode="nl2sql",
        prompt_strategy="retrieved-compact-linked",
        reload=False,
    )

    assert captured["agent_mode"] == "nl2sql"
    assert captured["pipeline"] is pipeline
    assert captured["catalog_path"] == tmp_path / "data" / "schema_catalog.json"
    assert captured["database_path"] == tmp_path / "data" / "competition.sqlite3"
    assert captured["application"] == "application"
    assert captured["settings"].artifacts_dir == tmp_path


def test_serve_rejects_semantic_plan_without_grounding_chain() -> None:
    with pytest.raises(typer.BadParameter, match="semantic-plan"):
        cli.serve_command(
            host="127.0.0.1",
            port=8123,
            data_artifacts=Path("artifacts/data"),
            agent_mode="nl2sql",
            prompt_strategy="semantic-plan",
            reload=False,
        )
