from __future__ import annotations

import sqlite3
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import Scope, traverse_scope

from nl2sql.models import SchemaCatalog, SqlValidation

FORBIDDEN_EXPRESSIONS = (
    exp.Alter,
    exp.Command,
    exp.Create,
    exp.Delete,
    exp.Drop,
    exp.Insert,
    exp.Update,
)


class SqlVerifier:
    def __init__(
        self,
        catalog: SchemaCatalog,
        *,
        database_path: Path | None = None,
        dialect: str = "sqlite",
    ) -> None:
        self._catalog = catalog
        self._database_path = database_path
        self._dialect = dialect
        self._columns = {
            table.name: {column.name for column in table.columns} for table in catalog.tables
        }
        self._all_columns = set().union(*self._columns.values())

    def validate(self, sql: str, *, execute: bool = True) -> SqlValidation:
        errors: list[str] = []
        warnings: list[str] = []
        try:
            expressions = [
                expression
                for expression in sqlglot.parse(sql, read=self._dialect)
                if expression is not None
            ]
        except sqlglot.errors.SqlglotError as exc:
            return SqlValidation(
                valid=False,
                parse_ok=False,
                readonly=False,
                identifiers_ok=False,
                errors=[f"SQL parse error: {exc}"],
            )

        if len(expressions) != 1:
            errors.append(f"Expected one SQL statement, found {len(expressions)}")
        if not expressions:
            return SqlValidation(
                valid=False,
                parse_ok=False,
                readonly=False,
                identifiers_ok=False,
                errors=errors,
            )
        expression = expressions[0]
        readonly = isinstance(expression, exp.Query) and not any(
            expression.find(node_type) is not None for node_type in FORBIDDEN_EXPRESSIONS
        )
        if not readonly:
            errors.append("Only read-only SELECT queries are allowed")

        self._validate_identifiers(expression, errors)

        for literal in expression.find_all(exp.Literal):
            if literal.is_string and literal.this in self._all_columns:
                warnings.append(
                    f"String literal {literal.this!r} matches a column name; use an identifier"
                )

        execution_ok: bool | None = None
        if execute and readonly and self._database_path is not None and not errors:
            execution_ok, execution_error = self._execute(sql)
            if execution_error:
                errors.append(execution_error)

        normalized = expression.sql(dialect=self._dialect, pretty=False)
        identifiers_ok = not any(message.startswith(("Unknown", "Ambiguous")) for message in errors)
        return SqlValidation(
            valid=not errors,
            parse_ok=True,
            readonly=readonly,
            identifiers_ok=identifiers_ok,
            execution_ok=execution_ok,
            normalized_sql=normalized,
            errors=errors,
            warnings=warnings,
        )

    def _validate_identifiers(self, expression: exp.Expression, errors: list[str]) -> None:
        for scope in traverse_scope(expression):
            source_columns: dict[str, set[str] | None] = {}
            for alias, source in scope.sources.items():
                if isinstance(source, exp.Table):
                    table_name = source.name
                    columns = self._columns.get(table_name)
                    if columns is None:
                        errors.append(f"Unknown table: {table_name}")
                    else:
                        source_columns[alias] = columns
                elif isinstance(source, Scope):
                    selected = set(source.expression.named_selects)
                    source_columns[alias] = None if "*" in selected else selected

            external_columns = set(scope.external_columns)
            for column in scope.columns:
                column_name = column.name
                if column_name == "*":
                    continue
                if column.table:
                    columns = source_columns.get(column.table)
                    if column.table not in source_columns:
                        if column in external_columns:
                            continue
                        errors.append(
                            f"Unknown table or alias {column.table} for column {column_name}"
                        )
                    elif columns is not None and column_name not in columns:
                        errors.append(f"Unknown column: {column.table}.{column_name}")
                    continue

                matching_sources = [
                    alias
                    for alias, columns in source_columns.items()
                    if columns is None or column_name in columns
                ]
                if not matching_sources:
                    if column in external_columns and not source_columns:
                        continue
                    errors.append(f"Unknown unqualified column: {column_name}")
                elif len(matching_sources) > 1:
                    errors.append(
                        f"Ambiguous unqualified column {column_name} appears in {matching_sources}"
                    )

    def execute_rows(self, sql: str) -> list[tuple[object, ...]]:
        _columns, rows = self.execute_result(sql)
        return rows

    def execute_result(self, sql: str) -> tuple[list[str], list[tuple[object, ...]]]:
        if self._database_path is None:
            raise ValueError("No database path configured")
        connection = self._connect_readonly()
        try:
            self._set_progress_limit(connection)
            cursor = connection.execute(sql)
            columns = [str(item[0]) for item in cursor.description or ()]
            return columns, cursor.fetchall()
        finally:
            connection.close()

    def _execute(self, sql: str) -> tuple[bool, str | None]:
        try:
            self.execute_rows(sql)
        except sqlite3.Error as exc:
            return False, f"SQLite execution error: {exc}"
        return True, None

    def _connect_readonly(self) -> sqlite3.Connection:
        assert self._database_path is not None
        uri = self._database_path.resolve().as_uri() + "?mode=ro"
        connection = sqlite3.connect(uri, uri=True, timeout=5)
        connection.execute("PRAGMA query_only = ON")
        return connection

    @staticmethod
    def _set_progress_limit(connection: sqlite3.Connection) -> None:
        callbacks = 0

        def stop_expensive_query() -> int:
            nonlocal callbacks
            callbacks += 1
            return int(callbacks > 500)

        connection.set_progress_handler(stop_expensive_query, 1000)
