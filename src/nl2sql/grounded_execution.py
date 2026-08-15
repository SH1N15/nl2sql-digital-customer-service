from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal

import sqlglot
from pydantic import Field
from sqlglot import exp

from nl2sql.grounding_guard import brand_alias_lookup
from nl2sql.models import SchemaCatalog, SqlValidation, StrictModel
from nl2sql.retrieval import BRAND_COLUMNS, MODEL_COLUMN_PRIORITY
from nl2sql.verification.sql import SqlVerifier

GroundedExecutionStatus = Literal[
    "answer",
    "no_match",
    "partial_comparison",
    "constraint_mismatch",
    "invalid_sql",
]

_COMPARISON_MARKERS = ("对比", "比较", "区别", "差别", "哪个", "哪台", "哪款")
_ENTITY_SEGMENTS = re.compile(r"[、,，;；。!?！？]|和|与")
_SERIES_IDENTITY_COLUMNS = ("系列", "系列名称")


@dataclass(frozen=True)
class CatalogIdentity:
    table: str
    brand: str
    column: str
    model: str

    @property
    def label(self) -> str:
        return f"{self.brand} {self.model}".strip()


class GroundedExecution(StrictModel):
    status: GroundedExecutionStatus
    sql: str
    validation: SqlValidation
    columns: list[str] = Field(default_factory=list)
    rows: list[list[str | int | float | None]] = Field(default_factory=list)
    expected_models: list[str] = Field(default_factory=list)
    returned_models: list[str] = Field(default_factory=list)
    missing_models: list[str] = Field(default_factory=list)
    reason_codes: list[str] = Field(default_factory=list)


class GroundedSqlExecutor:
    """Execute verified SQL and refuse unsupported customer-facing conclusions."""

    version = "grounded-execution-v2"

    def __init__(self, catalog: SchemaCatalog, database_path) -> None:
        self._verifier = SqlVerifier(catalog, database_path=database_path)
        self._columns = {
            table.name: {column.name for column in table.columns} for table in catalog.tables
        }
        self._identities = self._load_identities(catalog)
        brands_by_table: dict[str, set[str]] = {}
        for identity in self._identities:
            brands_by_table.setdefault(identity.table, set()).add(identity.brand)
        self._brand_aliases = {
            table: brand_alias_lookup(tuple(sorted(brands)))
            for table, brands in brands_by_table.items()
        }

    def execute(self, question: str, sql: str) -> GroundedExecution:
        validation = self._verifier.validate(sql)
        if not validation.valid:
            return GroundedExecution(
                status="invalid_sql",
                sql=sql,
                validation=validation,
                reason_codes=["sql-validation-failed"],
            )

        question_identities = self._question_identities(question)
        question_identity_models = {
            _normalize_identity(identity.model) for identity in question_identities
        }
        sql_models = _model_literals(sql, self._columns)
        if any(
            not _identity_mentioned(model, question)
            and _normalize_identity(model) not in question_identity_models
            for model in sql_models
        ):
            return GroundedExecution(
                status="constraint_mismatch",
                sql=sql,
                validation=validation,
                expected_models=sql_models,
                reason_codes=["sql-model-not-grounded-in-question"],
            )
        constraint_reasons = _constraint_mismatch_reasons(question, sql)
        if constraint_reasons:
            return GroundedExecution(
                status="constraint_mismatch",
                sql=sql,
                validation=validation,
                reason_codes=constraint_reasons,
            )

        columns, raw_rows = self._verifier.execute_result(sql)
        rows = [[_json_scalar(value) for value in row] for row in raw_rows]
        expected_models = (
            [identity.label for identity in question_identities]
            if len(question_identities) >= 2
            else (sql_models or [identity.label for identity in question_identities])
        )
        if not rows:
            return GroundedExecution(
                status="no_match",
                sql=sql,
                validation=validation,
                columns=columns,
                rows=rows,
                expected_models=expected_models,
                missing_models=expected_models,
                reason_codes=["verified-empty-result"],
            )

        comparison = any(marker in question for marker in _COMPARISON_MARKERS)
        returned_models = _returned_models(columns, rows)
        if comparison and len(question_identities) >= 2:
            identities_projected, returned_identities = _matched_catalog_identities(
                columns, rows, question_identities
            )
            if not identities_projected:
                return GroundedExecution(
                    status="partial_comparison",
                    sql=sql,
                    validation=validation,
                    columns=columns,
                    rows=rows,
                    expected_models=expected_models,
                    missing_models=expected_models,
                    reason_codes=["comparison-identity-not-projected"],
                )
            missing_identities = [
                identity for identity in question_identities if identity not in returned_identities
            ]
            if missing_identities:
                return GroundedExecution(
                    status="partial_comparison",
                    sql=sql,
                    validation=validation,
                    columns=columns,
                    rows=rows,
                    expected_models=expected_models,
                    returned_models=[identity.label for identity in returned_identities],
                    missing_models=[identity.label for identity in missing_identities],
                    reason_codes=["comparison-products-missing"],
                )
        if comparison and len(sql_models) >= 2:
            if not returned_models:
                return GroundedExecution(
                    status="partial_comparison",
                    sql=sql,
                    validation=validation,
                    columns=columns,
                    rows=rows,
                    expected_models=expected_models,
                    missing_models=expected_models,
                    reason_codes=["comparison-identity-not-projected"],
                )
            returned = {_normalize_identity(value) for value in returned_models}
            missing = [model for model in sql_models if _normalize_identity(model) not in returned]
            if missing:
                return GroundedExecution(
                    status="partial_comparison",
                    sql=sql,
                    validation=validation,
                    columns=columns,
                    rows=rows,
                    expected_models=expected_models,
                    returned_models=returned_models,
                    missing_models=missing,
                    reason_codes=["comparison-products-missing"],
                )

        return GroundedExecution(
            status="answer",
            sql=sql,
            validation=validation,
            columns=columns,
            rows=rows,
            expected_models=expected_models,
            returned_models=returned_models,
        )

    def _load_identities(self, catalog: SchemaCatalog) -> list[CatalogIdentity]:
        identities: list[CatalogIdentity] = []
        for table in catalog.tables:
            columns = self._columns[table.name]
            brand_column = next((name for name in BRAND_COLUMNS if name in columns), None)
            identity_columns = [
                name
                for name in (*MODEL_COLUMN_PRIORITY, *_SERIES_IDENTITY_COLUMNS)
                if name in columns
            ]
            if brand_column is None or not identity_columns:
                continue
            for identity_column in identity_columns:
                rows = self._verifier.execute_rows(
                    f"SELECT DISTINCT {_quote_identifier(brand_column)}, "
                    f"{_quote_identifier(identity_column)} "
                    f"FROM {_quote_identifier(table.name)} "
                    f"WHERE {_quote_identifier(brand_column)} IS NOT NULL "
                    f"AND {_quote_identifier(identity_column)} IS NOT NULL"
                )
                for brand, model in rows:
                    if str(brand).strip() and str(model).strip():
                        identities.append(
                            CatalogIdentity(
                                table.name,
                                str(brand).strip(),
                                identity_column,
                                str(model).strip(),
                            )
                        )
        return identities

    def _question_identities(self, question: str) -> list[CatalogIdentity]:
        lowered = question.lower()
        segments = _ENTITY_SEGMENTS.split(lowered)
        matched: list[CatalogIdentity] = []
        for identity in self._identities:
            model = identity.model.lower()
            aliases = self._brand_aliases.get(identity.table, {})
            brand_tokens = [alias for alias, actual in aliases.items() if actual == identity.brand]
            if any(
                model in segment and any(token in segment for token in brand_tokens)
                for segment in segments
            ):
                matched.append(identity)

        matched_keys = {
            (identity.column, _normalize_identity(identity.model)) for identity in matched
        }
        by_value: dict[tuple[str, str], list[CatalogIdentity]] = {}
        for identity in self._identities:
            key = (identity.column, _normalize_identity(identity.model))
            by_value.setdefault(key, []).append(identity)
        normalized_question = _normalize_identity(lowered)
        for key, identities in by_value.items():
            if key in matched_keys or len(key[1]) < 3 or key[1] not in normalized_question:
                continue
            if len(identities) == 1:
                matched.append(identities[0])
        return list(dict.fromkeys(matched))


def _model_literals(sql: str, columns: dict[str, set[str]]) -> list[str]:
    try:
        expression = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return []
    aliases = {table.alias_or_name: table.name for table in expression.find_all(exp.Table)}
    values: list[str] = []
    for predicate in expression.find_all((exp.In, exp.EQ)):
        column: exp.Column | None = None
        literals: list[exp.Literal] = []
        if isinstance(predicate, exp.In) and isinstance(predicate.this, exp.Column):
            column = predicate.this
            literals = [item for item in predicate.expressions if isinstance(item, exp.Literal)]
            if len(literals) != len(predicate.expressions):
                continue
        elif (
            isinstance(predicate, exp.EQ)
            and isinstance(predicate.left, exp.Column)
            and isinstance(predicate.right, exp.Literal)
        ):
            column = predicate.left
            literals = [predicate.right]
        if column is None or column.name not in MODEL_COLUMN_PRIORITY:
            continue
        if column.table:
            table = aliases.get(column.table)
            if table is None or column.name not in columns.get(table, set()):
                continue
        elif sum(column.name in columns.get(table, set()) for table in aliases.values()) != 1:
            continue
        values.extend(literal.this for literal in literals if literal.is_string)
    return list(dict.fromkeys(values))


def _returned_models(columns: list[str], rows: list[list[str | int | float | None]]) -> list[str]:
    positions = [
        index
        for index, column in enumerate(columns)
        if _unqualified(column).lower() in {name.lower() for name in MODEL_COLUMN_PRIORITY}
    ]
    values: list[str] = []
    for row in rows:
        for position in positions:
            if position >= len(row) or row[position] is None:
                continue
            values.append(str(row[position]))
    return list(dict.fromkeys(values))


def _matched_catalog_identities(
    columns: list[str],
    rows: list[list[str | int | float | None]],
    expected: list[CatalogIdentity],
) -> tuple[bool, list[CatalogIdentity]]:
    brand_positions = [
        index
        for index, column in enumerate(columns)
        if _unqualified(column).lower() in {name.lower() for name in BRAND_COLUMNS}
    ]
    positions_by_column = {
        identity.column: [
            index
            for index, column in enumerate(columns)
            if _unqualified(column).lower() == identity.column.lower()
        ]
        for identity in expected
    }
    projected = bool(brand_positions) and all(
        positions_by_column[identity.column] for identity in expected
    )
    if not projected:
        return False, []

    matched: list[CatalogIdentity] = []
    for identity in expected:
        value_positions = positions_by_column[identity.column]
        position_pairs = (
            list(zip(brand_positions, value_positions, strict=True))
            if len(brand_positions) == len(value_positions)
            else [
                (brand_position, value_position)
                for brand_position in brand_positions
                for value_position in value_positions
            ]
        )
        if any(
            _row_matches_identity(row, brand_position, value_position, identity)
            for row in rows
            for brand_position, value_position in position_pairs
        ):
            matched.append(identity)
    return True, matched


def _row_matches_identity(
    row: list[str | int | float | None],
    brand_position: int,
    value_position: int,
    identity: CatalogIdentity,
) -> bool:
    if (
        brand_position >= len(row)
        or value_position >= len(row)
        or row[brand_position] is None
        or row[value_position] is None
    ):
        return False
    return _normalize_identity(str(row[brand_position])) == _normalize_identity(
        identity.brand
    ) and _normalize_identity(str(row[value_position])) == _normalize_identity(identity.model)


def _unqualified(column: str) -> str:
    return column.rsplit(".", maxsplit=1)[-1].strip('"`[]')


def _normalize_identity(value: str) -> str:
    return "".join(value.lower().split())


def _identity_mentioned(value: str, question: str) -> bool:
    needle = value.strip().lower()
    if not needle:
        return False
    if any(character.isascii() and character.isalnum() for character in needle):
        flexible = r"\s+".join(re.escape(part) for part in needle.split())
        return re.search(rf"(?<![a-z0-9]){flexible}(?![a-z0-9])", question.lower()) is not None
    return _normalize_identity(needle) in _normalize_identity(question)


def _json_scalar(value: object) -> str | int | float | None:
    if value is None or isinstance(value, (str, int, float)):
        return value
    return str(value)


def _constraint_mismatch_reasons(question: str, sql: str) -> list[str]:
    try:
        expression = sqlglot.parse_one(sql, read="sqlite")
    except sqlglot.errors.SqlglotError:
        return []
    reasons: list[str] = []
    for predicate in expression.find_all((exp.GT, exp.GTE, exp.LT, exp.LTE, exp.EQ)):
        column, literal = _numeric_column_literal(predicate)
        if column is None or literal is None or not column.name.endswith("_GB"):
            continue
        field = column.name.removesuffix("_GB")
        match = re.search(
            rf"{re.escape(field)}\s*(?P<value>\d+(?:\.\d+)?)\s*TB",
            question,
            re.IGNORECASE,
        )
        if match is None:
            continue
        question_gb = _decimal(match.group("value"))
        sql_gb = _decimal(literal.this)
        if question_gb is not None and sql_gb is not None and question_gb * 1000 != sql_gb:
            reasons.append("numeric-constraint-unit-mismatch")

    bluetooth_inclusive = re.search(
        r"蓝牙(?:版本)?\s*\d+(?:\.\d+)?\s*(?:及)?以上",
        question,
        re.IGNORECASE,
    )
    if bluetooth_inclusive is not None:
        for predicate in expression.find_all(exp.Like):
            if isinstance(predicate.this, exp.Column) and "蓝牙版本" in predicate.this.name:
                reasons.append("inclusive-comparison-encoded-as-pattern")
                break
    return list(dict.fromkeys(reasons))


def _numeric_column_literal(
    predicate: exp.Expression,
) -> tuple[exp.Column | None, exp.Literal | None]:
    left = predicate.left
    right = predicate.right
    if isinstance(left, exp.Column) and isinstance(right, exp.Literal) and not right.is_string:
        return left, right
    if isinstance(right, exp.Column) and isinstance(left, exp.Literal) and not left.is_string:
        return right, left
    return None, None


def _decimal(value: str) -> Decimal | None:
    try:
        return Decimal(value)
    except InvalidOperation:
        return None


def _quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'
