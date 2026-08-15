import json
import sqlite3
from hashlib import sha256
from pathlib import Path

import pytest
from openpyxl import Workbook
from typer.testing import CliRunner

import nl2sql.cli as cli
from nl2sql.catalog_update import (
    CatalogUpdateConfig,
    _copy_database,
    recover_interrupted_catalog_update,
    update_catalog,
)
from nl2sql.customer_service import _route_message
from nl2sql.generation.prompts import (
    CompactLinkedRetrievedPromptBuilder,
    _explicit_table_route,
)
from nl2sql.grounding_guard import GroundedSqlPostprocessor
from nl2sql.models import ColumnSchema, SchemaCatalog, TableSchema, ValidationExample
from nl2sql.retrieval import FewShotRetriever, SchemaLinker, ValueGrounder
from nl2sql.semantic import build_semantic_catalog


def _hash(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _prepared_artifacts(tmp_path: Path) -> tuple[Path, Path, Path]:
    artifacts_dir = tmp_path / "artifacts"
    data_dir = artifacts_dir / "data"
    data_dir.mkdir(parents=True)
    database_path = data_dir / "competition.sqlite3"
    connection = sqlite3.connect(database_path)
    try:
        connection.execute('CREATE TABLE "inventory" ("型号" TEXT, "价格_元" REAL)')
        connection.execute('INSERT INTO "inventory" VALUES ("old-1", 99.0)')
        connection.commit()
    finally:
        connection.close()
    catalog = SchemaCatalog(
        ddl='CREATE TABLE "inventory" ("型号" TEXT, "价格_元" REAL);',
        tables=[
            TableSchema(
                name="inventory",
                row_count=1,
                columns=[
                    ColumnSchema(
                        name="型号",
                        declared_type="TEXT",
                        nullable=True,
                        sample_values=["old-1"],
                    ),
                    ColumnSchema(
                        name="价格_元",
                        declared_type="REAL",
                        nullable=True,
                        sample_values=[99.0],
                    ),
                ],
            )
        ],
    )
    catalog_path = data_dir / "schema_catalog.json"
    catalog_path.write_text(catalog.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return artifacts_dir, database_path, catalog_path


def _smartphone_config(tmp_path: Path) -> Path:
    path = tmp_path / "smartphone.json"
    path.write_text(
        json.dumps(
            {
                "table_name": "smartphone",
                "aliases": ["手机", "智能手机"],
                "columns": [
                    {"name": "品牌", "type": "TEXT"},
                    {"name": "型号", "type": "TEXT"},
                    {"name": "处理器型号", "type": "TEXT"},
                    {"name": "价格_元", "type": "REAL"},
                    {"name": "库存数量", "type": "INTEGER"},
                    {"name": "推荐用途", "type": "TEXT"},
                ],
                "field_aliases": {
                    "处理器型号": ["处理器", "芯片", "SoC"],
                    "价格_元": ["价格", "预算"],
                },
                "component_columns": ["处理器型号"],
                "semantic_columns": ["推荐用途"],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _smartphone_csv(tmp_path: Path, *, price: str = "3999") -> Path:
    path = tmp_path / "smartphone.csv"
    path.write_text(
        "品牌,型号,处理器型号,价格_元,库存数量,推荐用途\n"
        f"小米,14,Qualcomm Snapdragon 8 Gen 3,{price},8,摄影/游戏\n",
        encoding="utf-8",
    )
    return path


def test_catalog_update_dry_run_does_not_mutate_live_artifacts(tmp_path: Path) -> None:
    artifacts_dir, database_path, catalog_path = _prepared_artifacts(tmp_path)
    before = (_hash(database_path), _hash(catalog_path))

    report = update_catalog(
        input_path=_smartphone_csv(tmp_path),
        config_path=_smartphone_config(tmp_path),
        artifacts_dir=artifacts_dir,
        dry_run=True,
    )

    assert report["status"] == "validated"
    assert report["table_name"] == "smartphone"
    assert (_hash(database_path), _hash(catalog_path)) == before
    assert not (artifacts_dir / "data" / "backups").exists()
    assert not (artifacts_dir / "data" / ".catalog-update.lock").exists()


def test_catalog_update_adds_table_metadata_and_runtime_grounding(tmp_path: Path) -> None:
    artifacts_dir, database_path, catalog_path = _prepared_artifacts(tmp_path)

    report = update_catalog(
        input_path=_smartphone_csv(tmp_path),
        config_path=_smartphone_config(tmp_path),
        artifacts_dir=artifacts_dir,
    )

    catalog = SchemaCatalog.model_validate_json(catalog_path.read_text(encoding="utf-8"))
    assert report["status"] == "completed"
    assert Path(report["backup_dir"]).is_dir()
    assert catalog.table_aliases["smartphone"] == ["手机", "智能手机"]
    assert catalog.field_aliases["smartphone"]["处理器型号"] == ["处理器", "芯片", "SoC"]
    assert catalog.component_columns["smartphone"] == ["处理器型号"]
    assert catalog.semantic_columns["smartphone"] == ["推荐用途"]
    semantic_catalog = build_semantic_catalog(catalog)
    semantic_phone = next(table for table in semantic_catalog.tables if table.name == "smartphone")
    semantic_processor = next(
        column for column in semantic_phone.columns if column.name == "处理器型号"
    )
    assert "手机" in semantic_phone.aliases
    assert "芯片" in semantic_processor.aliases
    with sqlite3.connect(database_path) as connection:
        assert connection.execute('SELECT COUNT(*) FROM "smartphone"').fetchone() == (1,)

    hints = SchemaLinker(catalog).link("预算 5000 元的手机，芯片要好", limit=100)
    by_column = {(hint.table, hint.column): hint for hint in hints}
    assert "field-alias" in by_column[("smartphone", "处理器型号")].reasons
    assert _explicit_table_route("推荐一台手机", catalog) == ("smartphone",)
    grounded = ValueGrounder.from_sqlite(catalog, database_path).hints(
        "Snapdragon 8 Gen 3 手机"
    )
    assert any(
        hint.table == "smartphone"
        and hint.column == "处理器型号"
        and hint.value == "Qualcomm Snapdragon 8 Gen 3"
        for hint in grounded
    )
    postprocessor = GroundedSqlPostprocessor(catalog, database_path)
    component_sql = postprocessor.process(
        "Snapdragon 8 Gen 3 手机",
        'SELECT "型号" FROM "smartphone" WHERE "处理器型号" = \'Snapdragon 8 Gen 3\'',
    )
    semantic_sql = postprocessor.process(
        "适合游戏的手机",
        'SELECT "型号" FROM "smartphone" WHERE "推荐用途" = \'游戏\'',
    )
    assert "Qualcomm Snapdragon 8 Gen 3" in component_sql
    assert '"推荐用途" LIKE \'%游戏%\'' in semantic_sql

    example = ValidationExample(
        id="1",
        query="库存商品",
        sql='SELECT "型号" FROM "inventory"',
        table="inventory",
        type=1,
        used=0,
    )
    builder = CompactLinkedRetrievedPromptBuilder(
        catalog=catalog,
        retriever=FewShotRetriever([example]),
        value_grounder=ValueGrounder.from_sqlite(catalog, database_path),
    )
    _instructions, prompt = builder.build("推荐一台手机")
    assert 'CREATE TABLE "smartphone"' in prompt
    assert 'CREATE TABLE "inventory"' not in prompt


def test_catalog_update_requires_replace_and_preserves_metadata(tmp_path: Path) -> None:
    artifacts_dir, database_path, catalog_path = _prepared_artifacts(tmp_path)
    config_path = _smartphone_config(tmp_path)
    input_path = _smartphone_csv(tmp_path)
    update_catalog(
        input_path=input_path,
        config_path=config_path,
        artifacts_dir=artifacts_dir,
    )
    before = (_hash(database_path), _hash(catalog_path))

    with pytest.raises(ValueError, match="--replace"):
        update_catalog(
            input_path=input_path,
            config_path=config_path,
            artifacts_dir=artifacts_dir,
        )
    assert (_hash(database_path), _hash(catalog_path)) == before

    replacement = tmp_path / "replacement.csv"
    replacement.write_text(
        "品牌,型号,处理器型号,价格_元,库存数量,推荐用途\n"
        "华为,Mate 70,麒麟 9020,5999,3,商务\n",
        encoding="utf-8",
    )
    report = update_catalog(
        input_path=replacement,
        config_path=config_path,
        artifacts_dir=artifacts_dir,
        replace=True,
    )
    assert report["mode"] == "replace"
    with sqlite3.connect(database_path) as connection:
        assert connection.execute('SELECT "型号" FROM "smartphone"').fetchone() == ("Mate 70",)


def test_invalid_typed_value_leaves_live_artifacts_unchanged(tmp_path: Path) -> None:
    artifacts_dir, database_path, catalog_path = _prepared_artifacts(tmp_path)
    before = (_hash(database_path), _hash(catalog_path))

    with pytest.raises(ValueError, match="not a REAL"):
        update_catalog(
            input_path=_smartphone_csv(tmp_path, price="三千九百九十九"),
            config_path=_smartphone_config(tmp_path),
            artifacts_dir=artifacts_dir,
        )

    assert (_hash(database_path), _hash(catalog_path)) == before
    assert not (artifacts_dir / "data" / "backups").exists()


@pytest.mark.parametrize("column", ["型号", "product_title", "product_code", "sku_id"])
def test_manifest_rejects_identity_columns_as_fuzzy_metadata(column: str) -> None:
    with pytest.raises(ValueError, match="identity, title, ID, and code"):
        CatalogUpdateConfig.model_validate(
            {
                "table_name": "smartphone",
                "columns": [{"name": column, "type": "TEXT"}],
                "component_columns": [column],
            }
        )


def test_interrupted_pair_replacement_rolls_back_from_transaction_marker(
    tmp_path: Path,
) -> None:
    artifacts_dir, database_path, catalog_path = _prepared_artifacts(tmp_path)
    report = update_catalog(
        input_path=_smartphone_csv(tmp_path),
        config_path=_smartphone_config(tmp_path),
        artifacts_dir=artifacts_dir,
    )
    backup_dir = Path(report["backup_dir"])
    catalog_path.write_bytes((backup_dir / catalog_path.name).read_bytes())
    transaction_path = artifacts_dir / "data" / ".catalog-update-transaction.json"
    transaction_path.write_text(
        json.dumps(
            {
                "backup_dir": str(backup_dir),
                "database_before_sha256": report["database_before_sha256"],
                "catalog_before_sha256": report["catalog_before_sha256"],
                "database_after_sha256": report["database_after_sha256"],
                "catalog_after_sha256": report["catalog_after_sha256"],
            }
        ),
        encoding="utf-8",
    )

    outcome = recover_interrupted_catalog_update(artifacts_dir / "data")

    assert outcome == "rolled-back"
    assert _hash(database_path) == report["database_before_sha256"]
    assert _hash(catalog_path) == report["catalog_before_sha256"]
    assert not transaction_path.exists()


def test_sqlite_snapshot_backup_includes_committed_wal_rows(tmp_path: Path) -> None:
    source = tmp_path / "wal-source.sqlite3"
    destination = tmp_path / "wal-snapshot.sqlite3"
    writer = sqlite3.connect(source)
    try:
        assert writer.execute("PRAGMA journal_mode = WAL").fetchone() == ("wal",)
        writer.execute("PRAGMA wal_autocheckpoint = 0")
        writer.execute("CREATE TABLE products (id INTEGER)")
        writer.execute("INSERT INTO products VALUES (1)")
        writer.commit()
        assert Path(f"{source}-wal").is_file()

        _copy_database(source, destination)

        snapshot = sqlite3.connect(destination)
        try:
            assert snapshot.execute("SELECT id FROM products").fetchall() == [(1,)]
            assert snapshot.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        finally:
            snapshot.close()
    finally:
        writer.close()


def test_catalog_update_accepts_single_sheet_xlsx(tmp_path: Path) -> None:
    artifacts_dir, database_path, _catalog_path = _prepared_artifacts(tmp_path)
    config_path = _smartphone_config(tmp_path)
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "phones"
    sheet.append(["品牌", "型号", "处理器型号", "价格_元", "库存数量", "推荐用途"])
    sheet.append(["荣耀", "Magic7", "Snapdragon 8 Elite", 4499.0, 5, "摄影"])
    input_path = tmp_path / "smartphone.xlsx"
    workbook.save(input_path)

    update_catalog(
        input_path=input_path,
        config_path=config_path,
        artifacts_dir=artifacts_dir,
    )

    with sqlite3.connect(database_path) as connection:
        assert connection.execute('SELECT "型号" FROM "smartphone"').fetchone() == ("Magic7",)


def test_catalog_update_cli_writes_report_and_old_catalogs_remain_readable(
    tmp_path: Path,
) -> None:
    artifacts_dir, _database_path, catalog_path = _prepared_artifacts(tmp_path)
    old_payload = json.loads(catalog_path.read_text(encoding="utf-8"))
    assert SchemaCatalog.model_validate(old_payload).table_aliases == {}
    report_path = tmp_path / "report.json"

    result = CliRunner().invoke(
        cli.app,
        [
            "catalog-update",
            "--input-path",
            str(_smartphone_csv(tmp_path)),
            "--config-path",
            str(_smartphone_config(tmp_path)),
            "--artifacts-dir",
            str(artifacts_dir),
            "--report-output",
            str(report_path),
            "--dry-run",
        ],
    )

    assert result.exit_code == 0, result.output
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "validated"
    assert report["report_path"] == str(report_path)
    assert _route_message("这款手机多少钱") == "product_fact"


def test_committed_cli_update_uses_canonical_report_when_requested_path_fails(
    tmp_path: Path,
) -> None:
    artifacts_dir, _database_path, _catalog_path = _prepared_artifacts(tmp_path)
    unwritable_as_file = tmp_path / "report-directory"
    unwritable_as_file.mkdir()

    result = CliRunner().invoke(
        cli.app,
        [
            "catalog-update",
            "--input-path",
            str(_smartphone_csv(tmp_path)),
            "--config-path",
            str(_smartphone_config(tmp_path)),
            "--artifacts-dir",
            str(artifacts_dir),
            "--report-output",
            str(unwritable_as_file),
        ],
    )

    assert result.exit_code == 0, result.output
    assert "Canonical report" in result.output
    backups = list((artifacts_dir / "data" / "backups").glob("*/catalog-update-report.json"))
    assert len(backups) == 1
