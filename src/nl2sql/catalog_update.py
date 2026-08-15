from __future__ import annotations

import csv
import json
import math
import os
import re
import shutil
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from openpyxl import load_workbook
from pydantic import Field, field_validator, model_validator

from nl2sql.data.prepare import quote_identifier
from nl2sql.models import ColumnSchema, SchemaCatalog, StrictModel, TableSchema
from nl2sql.retrieval import IDENTIFYING_COLUMNS

TABLE_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,63}\Z")
RESERVED_TABLE_NAMES = frozenset(
    {
        "index",
        "schema_catalog",
        "select",
        "table",
        "trigger",
        "view",
    }
)
INTEGER_TEXT = re.compile(r"[+-]?\d+\Z")
TRANSACTION_FILE = ".catalog-update-transaction.json"


class CatalogColumnConfig(StrictModel):
    name: str
    type: Literal["TEXT", "INTEGER", "REAL"]

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        if value != value.strip() or not value or len(value) > 128:
            raise ValueError("column names must be non-empty, trimmed, and at most 128 characters")
        if any(ord(character) < 32 for character in value):
            raise ValueError("column names must not contain control characters")
        return value


class CatalogUpdateConfig(StrictModel):
    table_name: str
    aliases: list[str] = Field(default_factory=list)
    columns: list[CatalogColumnConfig] = Field(min_length=1)
    field_aliases: dict[str, list[str]] = Field(default_factory=dict)
    component_columns: list[str] = Field(default_factory=list)
    semantic_columns: list[str] = Field(default_factory=list)

    @field_validator("table_name")
    @classmethod
    def validate_table_name(cls, value: str) -> str:
        lowered = value.casefold()
        if not TABLE_NAME.fullmatch(value):
            raise ValueError("table_name must be an ASCII identifier up to 64 characters")
        if lowered.startswith("sqlite_") or lowered in RESERVED_TABLE_NAMES:
            raise ValueError(f"reserved table name: {value}")
        return value

    @field_validator("aliases")
    @classmethod
    def validate_aliases(cls, value: list[str]) -> list[str]:
        return _validated_terms(value, label="table alias")

    @model_validator(mode="after")
    def validate_column_metadata(self) -> CatalogUpdateConfig:
        names = [column.name for column in self.columns]
        if len(names) != len(set(names)):
            raise ValueError("columns must have unique names")
        available = set(names)
        unknown_alias_columns = set(self.field_aliases) - available
        unknown_component_columns = set(self.component_columns) - available
        unknown_semantic_columns = set(self.semantic_columns) - available
        if unknown_alias_columns:
            raise ValueError(
                f"field_aliases references unknown columns: {sorted(unknown_alias_columns)}"
            )
        if unknown_component_columns:
            raise ValueError(
                f"component_columns references unknown columns: {sorted(unknown_component_columns)}"
            )
        if unknown_semantic_columns:
            raise ValueError(
                f"semantic_columns references unknown columns: {sorted(unknown_semantic_columns)}"
            )
        text_columns = {column.name for column in self.columns if column.type == "TEXT"}
        non_text_metadata = (
            set(self.component_columns) | set(self.semantic_columns)
        ) - text_columns
        if non_text_metadata:
            raise ValueError(
                "component_columns and semantic_columns must be TEXT columns: "
                f"{sorted(non_text_metadata)}"
            )
        unsafe_metadata = {
            column
            for column in set(self.component_columns) | set(self.semantic_columns)
            if _is_identity_column(column)
        }
        if unsafe_metadata:
            raise ValueError(
                "identity, title, ID, and code columns cannot be component or semantic columns: "
                f"{sorted(unsafe_metadata)}"
            )
        self.component_columns = _validated_column_list(
            self.component_columns, label="component_columns"
        )
        self.semantic_columns = _validated_column_list(
            self.semantic_columns, label="semantic_columns"
        )
        self.field_aliases = {
            column: _validated_terms(aliases, label=f"field alias for {column}")
            for column, aliases in self.field_aliases.items()
        }
        return self


def _validated_terms(values: list[str], *, label: str) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value != value.strip() or not value:
            raise ValueError(f"{label} values must be non-empty and trimmed")
        if any(ord(character) < 32 for character in value):
            raise ValueError(f"{label} values must not contain control characters")
        marker = value.casefold()
        if marker in seen:
            raise ValueError(f"duplicate {label}: {value}")
        seen.add(marker)
        normalized.append(value)
    return normalized


def _validated_column_list(values: list[str], *, label: str) -> list[str]:
    if len(values) != len(set(values)):
        raise ValueError(f"{label} must not contain duplicate columns")
    return values


def _is_identity_column(column: str) -> bool:
    normalized = column.casefold().replace("_", "")
    tokens = [token for token in re.split(r"[^a-z0-9]+", column.casefold()) if token]
    return (
        column in IDENTIFYING_COLUMNS
        or normalized.endswith("id")
        or column.endswith("编码")
        or "标题" in column
        or (tokens and tokens[-1] in {"code", "id", "sku", "title"})
        or normalized in {"model", "productmodel", "productname"}
    )


def load_catalog_update_config(path: Path) -> CatalogUpdateConfig:
    if not path.is_file():
        raise FileNotFoundError(f"catalog update config does not exist: {path}")
    return CatalogUpdateConfig.model_validate_json(path.read_text(encoding="utf-8"))


def _coerce_value(value: Any, declared_type: str, *, row: int, column: str) -> Any:
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, str) and value.startswith("="):
        raise ValueError(f"row {row}, column {column}: formulas are not allowed")
    if declared_type == "TEXT":
        if isinstance(value, (datetime, date)):
            return value.isoformat()
        return str(value).strip()
    if isinstance(value, bool):
        raise ValueError(f"row {row}, column {column}: boolean is not a valid {declared_type}")
    if declared_type == "INTEGER":
        if isinstance(value, int):
            return value
        if isinstance(value, float) and math.isfinite(value) and value.is_integer():
            return int(value)
        if isinstance(value, str) and INTEGER_TEXT.fullmatch(value.strip()):
            return int(value)
        raise ValueError(f"row {row}, column {column}: {value!r} is not an INTEGER")
    if declared_type == "REAL":
        try:
            converted = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"row {row}, column {column}: {value!r} is not a REAL") from exc
        if not math.isfinite(converted):
            raise ValueError(f"row {row}, column {column}: REAL values must be finite")
        return converted
    raise ValueError(f"unsupported SQLite type: {declared_type}")


def _validate_and_convert_rows(
    header: list[Any],
    raw_rows: Iterator[tuple[Any, ...] | list[Any]],
    config: CatalogUpdateConfig,
) -> list[tuple[Any, ...]]:
    expected = [column.name for column in config.columns]
    if header != expected:
        raise ValueError(f"input header mismatch: expected {expected}, found {header}")
    rows: list[tuple[Any, ...]] = []
    width = len(expected)
    for row_number, raw_row in enumerate(raw_rows, start=2):
        row = list(raw_row)
        if not row or all(
            value is None or (isinstance(value, str) and not value.strip()) for value in row
        ):
            continue
        if len(row) > width and any(
            value is not None and str(value).strip() for value in row[width:]
        ):
            raise ValueError(f"row {row_number}: expected {width} values, found {len(row)}")
        if len(row) < width:
            raise ValueError(f"row {row_number}: expected {width} values, found {len(row)}")
        row = (row + [None] * width)[:width]
        rows.append(
            tuple(
                _coerce_value(value, column.type, row=row_number, column=column.name)
                for value, column in zip(row, config.columns, strict=True)
            )
        )
    if not rows:
        raise ValueError("catalog input contains no data rows")
    return rows


def load_catalog_rows(path: Path, config: CatalogUpdateConfig) -> list[tuple[Any, ...]]:
    if not path.is_file():
        raise FileNotFoundError(f"catalog input does not exist: {path}")
    suffix = path.suffix.casefold()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            try:
                header = next(reader)
            except StopIteration as exc:
                raise ValueError("catalog input is empty") from exc
            return _validate_and_convert_rows(header, (tuple(row) for row in reader), config)
    if suffix == ".xlsx":
        workbook = load_workbook(path, read_only=True, data_only=False)
        try:
            if len(workbook.sheetnames) != 1:
                raise ValueError("XLSX input must contain exactly one worksheet")
            iterator = workbook[workbook.sheetnames[0]].iter_rows(values_only=True)
            try:
                header = list(next(iterator))
            except StopIteration as exc:
                raise ValueError("catalog input is empty") from exc
            while header and header[-1] is None:
                header.pop()
            return _validate_and_convert_rows(header, iterator, config)
        finally:
            workbook.close()
    raise ValueError("catalog input must be a .csv or .xlsx file")


def _table_names(connection: sqlite3.Connection) -> set[str]:
    return {
        str(row[0])
        for row in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
    }


def _sample_values(
    connection: sqlite3.Connection,
    table_name: str,
    column_name: str,
    *,
    limit: int = 3,
) -> list[Any]:
    query = (
        f"SELECT DISTINCT {quote_identifier(column_name)} "
        f"FROM {quote_identifier(table_name)} "
        f"WHERE {quote_identifier(column_name)} IS NOT NULL LIMIT {limit}"
    )
    return [row[0] for row in connection.execute(query)]


def _database_ddl(connection: sqlite3.Connection, tables: list[TableSchema]) -> str:
    statements: list[str] = []
    for table in tables:
        row = connection.execute(
            "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?",
            (table.name,),
        ).fetchone()
        if row is None or not isinstance(row[0], str) or not row[0].strip():
            raise ValueError(f"missing CREATE TABLE statement for {table.name}")
        statements.append(row[0].strip().rstrip(";") + ";")
    return "\n\n".join(statements)


def _filtered_metadata(
    source: dict[str, Any],
    table_names: set[str],
) -> dict[str, Any]:
    return {table: value for table, value in source.items() if table in table_names}


def build_catalog(
    connection: sqlite3.Connection,
    previous: SchemaCatalog,
    config: CatalogUpdateConfig,
) -> SchemaCatalog:
    table_schemas: list[TableSchema] = []
    for table_name in sorted(_table_names(connection)):
        pragma_rows = connection.execute(
            f"PRAGMA table_info({quote_identifier(table_name)})"
        ).fetchall()
        if not pragma_rows:
            raise ValueError(f"table has no columns: {table_name}")
        row_count = int(
            connection.execute(f"SELECT COUNT(*) FROM {quote_identifier(table_name)}").fetchone()[0]
        )
        columns = [
            ColumnSchema(
                name=str(row[1]),
                declared_type=str(row[2]).upper() or "TEXT",
                nullable=not bool(row[3]),
                sample_values=_sample_values(connection, table_name, str(row[1])),
            )
            for row in pragma_rows
        ]
        table_schemas.append(TableSchema(name=table_name, row_count=row_count, columns=columns))

    table_names = {table.name for table in table_schemas}
    table_aliases = _filtered_metadata(previous.table_aliases, table_names)
    field_aliases = _filtered_metadata(previous.field_aliases, table_names)
    component_columns = _filtered_metadata(previous.component_columns, table_names)
    semantic_columns = _filtered_metadata(previous.semantic_columns, table_names)
    for metadata in (table_aliases, field_aliases, component_columns, semantic_columns):
        metadata.pop(config.table_name, None)
    if config.aliases:
        table_aliases[config.table_name] = config.aliases
    if config.field_aliases:
        field_aliases[config.table_name] = config.field_aliases
    if config.component_columns:
        component_columns[config.table_name] = config.component_columns
    if config.semantic_columns:
        semantic_columns[config.table_name] = config.semantic_columns

    joins = {
        table: [neighbor for neighbor in neighbors if neighbor in table_names]
        for table, neighbors in previous.joins.items()
        if table in table_names
    }
    ddl = _database_ddl(connection, table_schemas)
    return SchemaCatalog(
        ddl=ddl,
        tables=table_schemas,
        joins=joins,
        table_aliases=table_aliases,
        field_aliases=field_aliases,
        component_columns=component_columns,
        semantic_columns=semantic_columns,
    )


def _validate_catalog_pair(
    connection: sqlite3.Connection,
    catalog: SchemaCatalog,
    *,
    expected_table: str,
    expected_rows: int,
) -> None:
    integrity = connection.execute("PRAGMA integrity_check").fetchone()
    if integrity != ("ok",):
        raise ValueError(f"candidate database failed integrity_check: {integrity}")
    database_tables = _table_names(connection)
    if database_tables != set(catalog.table_map):
        raise ValueError("candidate database and schema catalog list different tables")
    if catalog.table_map[expected_table].row_count != expected_rows:
        raise ValueError("candidate catalog row count does not match imported rows")
    for table in catalog.tables:
        actual_columns = [
            str(row[1])
            for row in connection.execute(
                f"PRAGMA table_info({quote_identifier(table.name)})"
            ).fetchall()
        ]
        if actual_columns != [column.name for column in table.columns]:
            raise ValueError(f"candidate catalog columns do not match table {table.name}")


def _sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


@contextmanager
def _exclusive_lock(path: Path) -> Iterator[None]:
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError(f"another catalog update is active: {path}") from exc
    try:
        payload = json.dumps(
            {"pid": os.getpid(), "created_at": datetime.now(UTC).isoformat()},
            ensure_ascii=True,
        )
        os.write(descriptor, payload.encode("utf-8"))
        os.close(descriptor)
        descriptor = -1
        yield
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        path.unlink(missing_ok=True)


def _copy_database(source_path: Path, destination_path: Path) -> None:
    source_uri = source_path.resolve().as_uri() + "?mode=ro"
    source = sqlite3.connect(source_uri, uri=True, timeout=10)
    destination = sqlite3.connect(destination_path)
    try:
        source.backup(destination)
    finally:
        destination.close()
        source.close()


def _apply_candidate_update(
    candidate_database: Path,
    previous: SchemaCatalog,
    config: CatalogUpdateConfig,
    rows: list[tuple[Any, ...]],
    *,
    replace: bool,
) -> tuple[SchemaCatalog, bool]:
    connection = sqlite3.connect(candidate_database)
    try:
        existing = config.table_name in _table_names(connection)
        if existing and not replace:
            raise ValueError(
                f"table {config.table_name!r} already exists; pass --replace to replace it"
            )
        connection.execute("BEGIN IMMEDIATE")
        if existing:
            connection.execute(f"DROP TABLE {quote_identifier(config.table_name)}")
        definitions = ", ".join(
            f"{quote_identifier(column.name)} {column.type}" for column in config.columns
        )
        connection.execute(f"CREATE TABLE {quote_identifier(config.table_name)} ({definitions})")
        placeholders = ", ".join("?" for _ in config.columns)
        connection.executemany(
            f"INSERT INTO {quote_identifier(config.table_name)} VALUES ({placeholders})",
            rows,
        )
        connection.commit()
        catalog = build_catalog(connection, previous, config)
        _validate_catalog_pair(
            connection,
            catalog,
            expected_table=config.table_name,
            expected_rows=len(rows),
        )
        return catalog, existing
    finally:
        connection.close()


def _restore_backup(backup_dir: Path, database_path: Path, catalog_path: Path) -> None:
    for suffix in ("-wal", "-shm"):
        Path(f"{database_path}{suffix}").unlink(missing_ok=True)
    for backup, destination in (
        (backup_dir / database_path.name, database_path),
        (backup_dir / catalog_path.name, catalog_path),
    ):
        restore_path = destination.with_name(destination.name + ".restore.tmp")
        shutil.copy2(backup, restore_path)
        os.replace(restore_path, destination)


def _database_sidecars(database_path: Path) -> tuple[Path, ...]:
    return tuple(
        path
        for path in (Path(f"{database_path}-wal"), Path(f"{database_path}-shm"))
        if path.exists()
    )


def _archive_database_sidecars(database_path: Path, backup_dir: Path) -> None:
    for sidecar in _database_sidecars(database_path):
        os.replace(sidecar, backup_dir / sidecar.name)


def recover_interrupted_catalog_update(data_dir: Path) -> str | None:
    transaction_path = data_dir / TRANSACTION_FILE
    if not transaction_path.is_file():
        return None
    try:
        transaction = json.loads(transaction_path.read_text(encoding="utf-8"))
        database_path = data_dir / "competition.sqlite3"
        catalog_path = data_dir / "schema_catalog.json"
        backup_dir = Path(transaction["backup_dir"])
        before = (
            transaction["database_before_sha256"],
            transaction["catalog_before_sha256"],
        )
        after = (
            transaction["database_after_sha256"],
            transaction["catalog_after_sha256"],
        )
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"invalid catalog update transaction marker: {transaction_path}"
        ) from exc
    if not database_path.is_file() or not catalog_path.is_file():
        raise RuntimeError("catalog update recovery cannot find the live database/catalog pair")
    current = (_sha256(database_path), _sha256(catalog_path))
    if current == after:
        outcome = "completed"
    elif current == before:
        outcome = "not-started"
    else:
        if not backup_dir.is_dir():
            raise RuntimeError(f"catalog update recovery backup is missing: {backup_dir}")
        _restore_backup(backup_dir, database_path, catalog_path)
        restored = (_sha256(database_path), _sha256(catalog_path))
        if restored != before:
            raise RuntimeError(
                "catalog update recovery did not restore the recorded artifact hashes"
            )
        outcome = "rolled-back"
    transaction_path.unlink()
    (data_dir / ".catalog-update.lock").unlink(missing_ok=True)
    return outcome


def update_catalog(
    *,
    input_path: Path,
    config_path: Path,
    artifacts_dir: Path,
    replace: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    config = load_catalog_update_config(config_path)
    rows = load_catalog_rows(input_path, config)
    data_dir = artifacts_dir / "data"
    database_path = data_dir / "competition.sqlite3"
    catalog_path = data_dir / "schema_catalog.json"
    if not database_path.is_file() or not catalog_path.is_file():
        raise FileNotFoundError("catalog-update requires an existing prepared database and catalog")
    recover_interrupted_catalog_update(data_dir)
    previous = SchemaCatalog.model_validate_json(catalog_path.read_text(encoding="utf-8"))
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
    lock_path = data_dir / ".catalog-update.lock"
    with (
        _exclusive_lock(lock_path),
        tempfile.TemporaryDirectory(prefix="catalog-update-", dir=data_dir) as temporary,
    ):
            temporary_dir = Path(temporary)
            candidate_database = temporary_dir / database_path.name
            candidate_catalog = temporary_dir / catalog_path.name
            _copy_database(database_path, candidate_database)
            catalog, existing = _apply_candidate_update(
                candidate_database,
                previous,
                config,
                rows,
                replace=replace,
            )
            candidate_catalog.write_text(
                catalog.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )
            SchemaCatalog.model_validate_json(candidate_catalog.read_text(encoding="utf-8"))

            database_before_sha256 = _sha256(database_path)
            database_after_sha256 = _sha256(candidate_database)
            catalog_before_sha256 = _sha256(catalog_path)
            catalog_after_sha256 = _sha256(candidate_catalog)

            report: dict[str, Any] = {
                "status": "validated" if dry_run else "completed",
                "mode": "replace" if existing else "add",
                "dry_run": dry_run,
                "table_name": config.table_name,
                "row_count": len(rows),
                "column_count": len(config.columns),
                "input_path": str(input_path),
                "input_sha256": _sha256(input_path),
                "config_path": str(config_path),
                "config_sha256": _sha256(config_path),
                "database_before_sha256": database_before_sha256,
                "database_candidate_sha256": database_after_sha256,
                "catalog_before_sha256": catalog_before_sha256,
                "catalog_candidate_sha256": catalog_after_sha256,
                "backup_dir": None,
                "restart_required": not dry_run,
                "semantic_catalog_stale": (data_dir / "semantic_catalog.json").is_file(),
            }
            if dry_run:
                return report

            backup_dir = (data_dir / "backups" / f"catalog-update-{timestamp}").resolve()
            backup_dir.mkdir(parents=True, exist_ok=False)
            _copy_database(database_path, backup_dir / database_path.name)
            shutil.copy2(catalog_path, backup_dir / catalog_path.name)
            database_backup_sha256 = _sha256(backup_dir / database_path.name)
            report["database_source_file_sha256"] = database_before_sha256
            report["database_before_sha256"] = database_backup_sha256
            canonical_report = backup_dir / "catalog-update-report.json"
            report.update(
                {
                    "database_after_sha256": database_after_sha256,
                    "catalog_after_sha256": catalog_after_sha256,
                    "backup_dir": str(backup_dir),
                    "canonical_report_path": str(canonical_report),
                }
            )
            _write_json_atomic(canonical_report, report)
            transaction_path = data_dir / TRANSACTION_FILE
            _write_json_atomic(
                transaction_path,
                {
                    "backup_dir": str(backup_dir),
                    "database_before_sha256": database_backup_sha256,
                    "catalog_before_sha256": catalog_before_sha256,
                    "database_after_sha256": database_after_sha256,
                    "catalog_after_sha256": catalog_after_sha256,
                },
            )
            live_mutated = bool(_database_sidecars(database_path))
            try:
                _archive_database_sidecars(database_path, backup_dir)
                os.replace(candidate_database, database_path)
                live_mutated = True
                os.replace(candidate_catalog, catalog_path)
            except Exception:
                if live_mutated:
                    _restore_backup(backup_dir, database_path, catalog_path)
                transaction_path.unlink(missing_ok=True)
                raise
            transaction_path.unlink()
            return report
