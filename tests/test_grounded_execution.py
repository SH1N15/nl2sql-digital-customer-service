import sqlite3
from pathlib import Path

from nl2sql.grounded_execution import GroundedSqlExecutor
from nl2sql.models import SchemaCatalog


def _executor(tmp_path: Path) -> GroundedSqlExecutor:
    catalog = SchemaCatalog.model_validate(
        {
            "ddl": (
                'CREATE TABLE "products" ("品牌" TEXT, "型号" TEXT, "系列" TEXT, '
                '"价格_元" INTEGER, "固态硬盘容量_GB" INTEGER, "蓝牙版本" TEXT);'
            ),
            "tables": [
                {
                    "name": "products",
                    "row_count": 6,
                    "columns": [
                        {"name": "品牌", "declared_type": "TEXT", "nullable": True},
                        {"name": "型号", "declared_type": "TEXT", "nullable": True},
                        {"name": "系列", "declared_type": "TEXT", "nullable": True},
                        {"name": "价格_元", "declared_type": "INTEGER", "nullable": True},
                        {
                            "name": "固态硬盘容量_GB",
                            "declared_type": "INTEGER",
                            "nullable": True,
                        },
                        {"name": "蓝牙版本", "declared_type": "TEXT", "nullable": True},
                    ],
                }
            ],
        }
    )
    database = tmp_path / "products.sqlite3"
    connection = sqlite3.connect(database)
    connection.execute(
        'CREATE TABLE "products" ("品牌" TEXT, "型号" TEXT, "系列" TEXT, '
        '"价格_元" INTEGER, "固态硬盘容量_GB" INTEGER, "蓝牙版本" TEXT)'
    )
    connection.executemany(
        'INSERT INTO "products" VALUES (?, ?, ?, ?, ?, ?)',
        [
            ("测试", "A", "基础", 100, 1000, "5.0"),
            ("测试", "B", "基础", 200, 2000, "5.3"),
            ("索尼", "A1", "Alpha", 300, 1000, "5.0"),
            ("佳能", "A1", "EOS", 400, 1000, "5.0"),
            ("甲牌", "Model-A", "旗舰", 500, 1000, "5.0"),
            ("乙牌", "Model-B", "轻薄", 600, 1000, "5.0"),
        ],
    )
    connection.commit()
    connection.close()
    return GroundedSqlExecutor(catalog, database)


def test_reports_verified_empty_result(tmp_path: Path) -> None:
    outcome = _executor(tmp_path).execute(
        "查询不存在的X型号",
        'SELECT "型号", "价格_元" FROM "products" WHERE "型号" = \'X\'',
    )

    assert outcome.status == "no_match"
    assert outcome.missing_models == ["X"]
    assert outcome.reason_codes == ["verified-empty-result"]


def test_reports_incomplete_comparison(tmp_path: Path) -> None:
    outcome = _executor(tmp_path).execute(
        "比较A和X",
        'SELECT "型号", "价格_元" FROM "products" WHERE "型号" IN (\'A\', \'X\')',
    )

    assert outcome.status == "partial_comparison"
    assert outcome.returned_models == ["A"]
    assert outcome.missing_models == ["X"]


def test_allows_complete_comparison(tmp_path: Path) -> None:
    outcome = _executor(tmp_path).execute(
        "比较A和B",
        'SELECT "型号", "价格_元" FROM "products" WHERE "型号" IN (\'A\', \'B\')',
    )

    assert outcome.status == "answer"
    assert outcome.missing_models == []


def test_rejects_invalid_sql(tmp_path: Path) -> None:
    outcome = _executor(tmp_path).execute("查询A", "SELECT missing FROM products")

    assert outcome.status == "invalid_sql"
    assert outcome.reason_codes == ["sql-validation-failed"]


def test_requires_comparison_identity_projection(tmp_path: Path) -> None:
    outcome = _executor(tmp_path).execute(
        "A 和 B 哪个更便宜？",
        'SELECT "价格_元" FROM "products" WHERE "型号" IN (\'A\', \'B\')',
    )

    assert outcome.status == "partial_comparison"
    assert outcome.reason_codes == ["comparison-identity-not-projected"]
    assert outcome.missing_models == ["A", "B"]


def test_rejects_cross_unit_numeric_constraint_mismatch(tmp_path: Path) -> None:
    outcome = _executor(tmp_path).execute(
        "固态硬盘容量1TB及以上的商品",
        'SELECT "型号" FROM "products" WHERE "固态硬盘容量_GB" >= 1024',
    )

    assert outcome.status == "constraint_mismatch"
    assert outcome.reason_codes == ["numeric-constraint-unit-mismatch"]


def test_allows_decimal_tb_to_gb_constraint(tmp_path: Path) -> None:
    outcome = _executor(tmp_path).execute(
        "固态硬盘容量1TB及以上的商品",
        'SELECT "型号" FROM "products" WHERE "固态硬盘容量_GB" >= 1000',
    )

    assert outcome.status == "answer"


def test_rejects_inclusive_version_encoded_as_like(tmp_path: Path) -> None:
    outcome = _executor(tmp_path).execute(
        "蓝牙5.0及以上的商品",
        'SELECT "型号" FROM "products" WHERE "蓝牙版本" LIKE \'%5.0%\'',
    )

    assert outcome.status == "constraint_mismatch"
    assert outcome.reason_codes == ["inclusive-comparison-encoded-as-pattern"]


def test_comparison_coverage_comes_from_question_catalog_identities(tmp_path: Path) -> None:
    outcome = _executor(tmp_path).execute(
        "索尼A1和佳能A1有什么区别？",
        (
            'SELECT "品牌", "型号", "价格_元" FROM "products" '
            "WHERE \"品牌\" = '索尼' AND \"型号\" = 'A1'"
        ),
    )

    assert outcome.status == "partial_comparison"
    assert outcome.missing_models == ["佳能 A1"]
    assert outcome.returned_models == ["索尼 A1"]


def test_rejects_sql_model_not_named_by_customer(tmp_path: Path) -> None:
    outcome = _executor(tmp_path).execute(
        "不存在型号有货吗？",
        'SELECT "品牌", "型号" FROM "products" WHERE "型号" = \'A\'',
    )

    assert outcome.status == "constraint_mismatch"
    assert outcome.reason_codes == ["sql-model-not-grounded-in-question"]


def test_rejects_sql_model_that_is_only_a_prefix_of_named_model(tmp_path: Path) -> None:
    outcome = _executor(tmp_path).execute(
        "索尼A1多少钱？",
        'SELECT "品牌", "型号" FROM "products" WHERE "型号" = \'A\'',
    )

    assert outcome.status == "constraint_mismatch"
    assert outcome.reason_codes == ["sql-model-not-grounded-in-question"]


def test_comparison_coverage_supports_brand_series_identities(tmp_path: Path) -> None:
    outcome = _executor(tmp_path).execute(
        "索尼Alpha和佳能EOS系列有什么区别？",
        (
            'SELECT "品牌", "系列", "价格_元" FROM "products" '
            "WHERE \"品牌\" = '索尼' AND \"系列\" = 'Alpha'"
        ),
    )

    assert outcome.status == "partial_comparison"
    assert outcome.missing_models == ["佳能 EOS"]


def test_comparison_coverage_supports_unique_unbranded_models(tmp_path: Path) -> None:
    outcome = _executor(tmp_path).execute(
        "比较Model-A和Model-B",
        ('SELECT "品牌", "型号", "价格_元" FROM "products" WHERE "型号" = \'Model-A\''),
    )

    assert outcome.status == "partial_comparison"
    assert outcome.missing_models == ["乙牌 Model-B"]
