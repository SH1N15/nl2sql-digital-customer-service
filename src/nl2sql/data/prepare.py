from __future__ import annotations

import io
import json
import os
import sqlite3
import zipfile
from collections.abc import Iterable
from datetime import date, datetime
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from nl2sql.data.records import load_validation_examples
from nl2sql.data.split import build_stratified_split, write_split_manifest
from nl2sql.models import ColumnSchema, SchemaCatalog, TableSchema

EXPECTED_TABLES = {
    "air_conditioner",
    "computer_join_config",
    "computer_join_main",
    "computer_join_price",
    "desktop_computer",
    "digital_camera",
    "electric_vehicle",
    "headphones",
    "laptop",
}


def quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _json_value(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def _archive_members(archive: zipfile.ZipFile) -> tuple[str, dict[str, str]]:
    members = [
        name
        for name in archive.namelist()
        if not name.startswith("__MACOSX/") and "/__MACOSX/" not in name
    ]
    ddl_members = [name for name in members if name.lower().endswith("_ddl.txt")]
    workbook_members = [name for name in members if name.lower().endswith(".xlsx")]
    if len(ddl_members) != 1:
        raise ValueError(f"Expected one DDL member, found {ddl_members}")
    by_table = {Path(name).stem: name for name in workbook_members}
    if set(by_table) != EXPECTED_TABLES or len(workbook_members) != len(EXPECTED_TABLES):
        raise ValueError(f"Unexpected workbook set: {sorted(by_table)}")
    return ddl_members[0], by_table


def _table_columns(connection: sqlite3.Connection, table_name: str) -> list[tuple[str, str]]:
    rows = connection.execute(f"PRAGMA table_info({quote_identifier(table_name)})").fetchall()
    return [(str(row[1]), str(row[2]).upper()) for row in rows]


def _sample_values(rows: list[tuple[Any, ...]], column_index: int, limit: int = 3) -> list[Any]:
    values: list[Any] = []
    seen: set[str] = set()
    for row in rows:
        value = row[column_index]
        if value is None:
            continue
        normalized = _json_value(value)
        marker = json.dumps(normalized, ensure_ascii=False, sort_keys=True)
        if marker in seen:
            continue
        seen.add(marker)
        values.append(normalized)
        if len(values) == limit:
            break
    return values


def _read_workbook(
    raw_workbook: bytes,
    *,
    table_name: str,
    expected_columns: list[str],
) -> list[tuple[Any, ...]]:
    workbook = load_workbook(io.BytesIO(raw_workbook), read_only=True, data_only=True)
    try:
        if workbook.sheetnames != [table_name]:
            raise ValueError(
                f"Workbook {table_name} must contain one sheet named {table_name}, "
                f"found {workbook.sheetnames}"
            )
        sheet = workbook[table_name]
        iterator = sheet.iter_rows(values_only=True)
        header = list(next(iterator))
        if header != expected_columns:
            raise ValueError(f"Header mismatch for {table_name}")
        rows = [tuple(row) for row in iterator]
        if len(rows) != 20:
            raise ValueError(f"Expected 20 rows in {table_name}, found {len(rows)}")
        if any(len(row) != len(expected_columns) for row in rows):
            raise ValueError(f"Row width mismatch in {table_name}")
        return rows
    finally:
        workbook.close()


def _assert_join_samples(connection: sqlite3.Connection) -> None:
    main_skus = {
        row[0] for row in connection.execute('SELECT "SKU_ID" FROM "computer_join_main"').fetchall()
    }
    config_skus = {
        row[0]
        for row in connection.execute('SELECT "SKU_ID" FROM "computer_join_config"').fetchall()
    }
    if len(main_skus) != 20 or main_skus != config_skus:
        raise ValueError("Main/config SKU_ID samples must contain the same 20 values")
    price_stats = connection.execute(
        'SELECT COUNT(DISTINCT "SKU_ID"), COUNT(DISTINCT "交易记录ID") FROM "computer_join_price"'
    ).fetchone()
    if price_stats != (1, 20):
        raise ValueError(f"Unexpected price sample key statistics: {price_stats}")


def _assert_gold_sql(connection: sqlite3.Connection, data_dir: Path) -> None:
    failures: list[str] = []
    for example in load_validation_examples(data_dir):
        try:
            connection.execute(example.sql).fetchall()
        except sqlite3.Error as exc:
            failures.append(f"{example.id}: {exc}")
    if failures:
        raise ValueError(f"Official validation SQL failed in SQLite: {failures[:5]}")


def prepare_competition_data(
    *,
    data_dir: Path,
    artifacts_dir: Path,
) -> SchemaCatalog:
    archives = sorted(data_dir.glob("*ddl.zip"))
    if len(archives) != 1:
        raise FileNotFoundError(f"Expected one *ddl.zip in {data_dir}, found {archives}")

    output_dir = artifacts_dir / "data"
    output_dir.mkdir(parents=True, exist_ok=True)
    database_path = output_dir / "competition.sqlite3"
    temporary_database = output_dir / "competition.sqlite3.tmp"
    if temporary_database.exists():
        temporary_database.unlink()

    table_schemas: list[TableSchema] = []
    try:
        with zipfile.ZipFile(archives[0]) as archive:
            ddl_member, workbooks = _archive_members(archive)
            ddl = archive.read(ddl_member).decode("utf-8")
            connection = sqlite3.connect(temporary_database)
            try:
                connection.executescript(ddl)
                created_tables = {
                    str(row[0])
                    for row in connection.execute(
                        "SELECT name FROM sqlite_master WHERE type = 'table'"
                    ).fetchall()
                }
                if created_tables != EXPECTED_TABLES:
                    raise ValueError(f"DDL created unexpected tables: {sorted(created_tables)}")

                for table_name in sorted(EXPECTED_TABLES):
                    declared_columns = _table_columns(connection, table_name)
                    if len(declared_columns) != 70:
                        raise ValueError(
                            f"Expected 70 columns in {table_name}, found {len(declared_columns)}"
                        )
                    column_names = [name for name, _ in declared_columns]
                    rows = _read_workbook(
                        archive.read(workbooks[table_name]),
                        table_name=table_name,
                        expected_columns=column_names,
                    )
                    placeholders = ", ".join("?" for _ in column_names)
                    quoted_columns = ", ".join(quote_identifier(name) for name in column_names)
                    connection.executemany(
                        f"INSERT INTO {quote_identifier(table_name)} "
                        f"({quoted_columns}) VALUES ({placeholders})",
                        rows,
                    )
                    row_count = connection.execute(
                        f"SELECT COUNT(*) FROM {quote_identifier(table_name)}"
                    ).fetchone()[0]
                    if row_count != 20:
                        raise ValueError(f"Expected 20 imported rows in {table_name}")
                    table_schemas.append(
                        TableSchema(
                            name=table_name,
                            row_count=row_count,
                            columns=[
                                ColumnSchema(
                                    name=name,
                                    declared_type=declared_type,
                                    nullable=True,
                                    sample_values=_sample_values(rows, index),
                                )
                                for index, (name, declared_type) in enumerate(declared_columns)
                            ],
                        )
                    )

                _assert_join_samples(connection)
                _assert_gold_sql(connection, data_dir)
                connection.commit()
            finally:
                connection.close()
    except Exception:
        if temporary_database.exists():
            temporary_database.unlink()
        raise

    os.replace(temporary_database, database_path)
    catalog = SchemaCatalog(
        ddl=ddl,
        tables=table_schemas,
        joins={
            "computer_join_main": ["computer_join_config", "computer_join_price"],
            "computer_join_config": ["computer_join_main", "computer_join_price"],
            "computer_join_price": ["computer_join_main", "computer_join_config"],
        },
    )
    catalog_path = output_dir / "schema_catalog.json"
    catalog_path.write_text(
        json.dumps(catalog.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    examples = load_validation_examples(data_dir)
    write_split_manifest(build_stratified_split(examples), output_dir / "split_manifest.json")
    return catalog


def table_names(catalog: SchemaCatalog) -> Iterable[str]:
    return (table.name for table in catalog.tables)
