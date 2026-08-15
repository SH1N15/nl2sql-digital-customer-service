from __future__ import annotations

import re

import sqlglot
from sqlglot import exp

from nl2sql.models import SchemaCatalog, SqlValidation

_UNKNOWN_UNQUALIFIED = re.compile(r"^Unknown unqualified column: (.+)$")
_UNKNOWN_QUALIFIED = re.compile(r"^Unknown column: ([^.]+)\.(.+)$")


class UniqueColumnRepairer:
    """Repair a missing column only when the schema offers one safe candidate."""

    version = "unique-column-repair-v1"

    def __init__(self, catalog: SchemaCatalog) -> None:
        self._columns = {
            table.name: {column.name for column in table.columns} for table in catalog.tables
        }

    def repair(
        self,
        sql: str,
        validation: SqlValidation,
        allowed_tables: set[str],
    ) -> str | None:
        if validation.valid or not validation.parse_ok or not validation.errors:
            return None
        unknowns: list[tuple[str, str]] = []
        for error in validation.errors:
            unqualified = _UNKNOWN_UNQUALIFIED.fullmatch(error)
            if unqualified is not None:
                unknowns.append(("", unqualified.group(1)))
                continue
            qualified = _UNKNOWN_QUALIFIED.fullmatch(error)
            if qualified is not None:
                unknowns.append((qualified.group(1), qualified.group(2)))
                continue
            return None

        try:
            expression = sqlglot.parse_one(sql, read="sqlite")
        except sqlglot.errors.SqlglotError:
            return None
        tables = list(expression.find_all(exp.Table))
        if not tables:
            return None
        alias_to_table = {table.alias_or_name: table.name for table in tables}
        referenced_tables = set(alias_to_table.values())
        if allowed_tables and not referenced_tables <= allowed_tables:
            return None

        replacements: dict[tuple[str, str], str] = {}
        for qualifier, unknown in set(unknowns):
            if qualifier:
                table_name = alias_to_table.get(qualifier)
                if table_name is None:
                    return None
                candidates = self._candidates(unknown, {table_name})
            else:
                candidates = self._candidates(unknown, referenced_tables)
            if len(candidates) != 1:
                return None
            _table_name, replacement = candidates[0]
            replacements[(qualifier, unknown)] = replacement

        changed = False
        for column in expression.find_all(exp.Column):
            replacement = replacements.get((column.table, column.name))
            if replacement is None:
                continue
            column.set("this", exp.to_identifier(replacement))
            changed = True
        if not changed:
            return None
        return expression.sql(dialect="sqlite", pretty=False)

    def _candidates(
        self,
        unknown: str,
        table_names: set[str],
    ) -> list[tuple[str, str]]:
        return [
            (table_name, column)
            for table_name in sorted(table_names)
            for column in sorted(self._columns.get(table_name, set()))
            if _is_unique_column_candidate(unknown, column)
        ]


def _is_unique_column_candidate(unknown: str, candidate: str) -> bool:
    unknown_stem, unknown_unit = _split_unit(unknown)
    candidate_stem, candidate_unit = _split_unit(candidate)
    if unknown_unit != candidate_unit:
        return False
    shorter, longer = sorted((unknown_stem.casefold(), candidate_stem.casefold()), key=len)
    return len(shorter) >= 2 and shorter in longer and shorter != longer


def _split_unit(column: str) -> tuple[str, str | None]:
    if "_" not in column:
        return column.strip(), None
    stem, unit = column.rsplit("_", 1)
    return stem.strip(), unit.strip().casefold()
