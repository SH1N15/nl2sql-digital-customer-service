import sqlite3
from pathlib import Path

from nl2sql.grounding_guard import GroundedSqlPostprocessor
from nl2sql.models import SchemaCatalog
from nl2sql.verification.sql import SqlVerifier


def _guard(tmp_path: Path) -> GroundedSqlPostprocessor:
    catalog = SchemaCatalog.model_validate(
        {
            "ddl": 'CREATE TABLE "camera" ("品牌" TEXT, "型号" TEXT, "电池容量_mAh" INTEGER);',
            "tables": [
                {
                    "name": "camera",
                    "row_count": 2,
                    "columns": [
                        {"name": "品牌", "declared_type": "TEXT", "nullable": True},
                        {"name": "型号", "declared_type": "TEXT", "nullable": True},
                        {
                            "name": "电池容量_mAh",
                            "declared_type": "INTEGER",
                            "nullable": True,
                        },
                    ],
                }
            ],
        }
    )
    database = tmp_path / "products.sqlite3"
    connection = sqlite3.connect(database)
    connection.execute('CREATE TABLE "camera" ("品牌" TEXT, "型号" TEXT, "电池容量_mAh" INTEGER)')
    connection.executemany(
        'INSERT INTO "camera" VALUES (?, ?, ?)',
        [("Sony", "A1", 1800), ("佳能", "A1", 2000)],
    )
    connection.commit()
    connection.close()
    return GroundedSqlPostprocessor(catalog, database)


def test_adds_explicit_brand_to_ambiguous_model(tmp_path: Path) -> None:
    repair = _guard(tmp_path).repair(
        "索尼A1这款相机怎么样？",
        'SELECT "品牌", "型号" FROM "camera" WHERE "型号" = \'A1\'',
    )

    assert repair.reasons == ("explicit-brand-identity",)
    assert "Sony" in repair.sql
    assert "品牌" in repair.sql


def test_rewrites_each_model_in_comparison_with_its_brand(tmp_path: Path) -> None:
    repair = _guard(tmp_path).repair(
        "索尼A1和佳能A1有什么区别？",
        'SELECT "品牌", "型号" FROM "camera" WHERE "型号" IN (\'A1\')',
    )

    assert repair.reasons == ("explicit-brand-identity",)
    assert "Sony" in repair.sql


def test_repairs_unambiguous_inclusive_boundaries(tmp_path: Path) -> None:
    repair = _guard(tmp_path).repair(
        "电池容量1800mAh以上的相机",
        'SELECT "型号" FROM "camera" WHERE "电池容量_mAh" > 1800',
    )

    assert repair.reasons == ("inclusive-boundary",)
    assert ">= 1800" in repair.sql


def test_does_not_repair_strict_after_wording(tmp_path: Path) -> None:
    sql = 'SELECT "型号" FROM "camera" WHERE "电池容量_mAh" > 1800'
    repair = _guard(tmp_path).repair("电池容量1800mAh之后的相机", sql)

    assert repair.sql == sql
    assert repair.reasons == ()


def _commerce_guard(tmp_path: Path) -> GroundedSqlPostprocessor:
    catalog = SchemaCatalog.model_validate(
        {
            "ddl": (
                'CREATE TABLE "headphones" ('
                '"品牌" TEXT, "型号" TEXT, "头梁材质" TEXT, "蓝牙版本" TEXT);'
            ),
            "tables": [
                {
                    "name": "headphones",
                    "row_count": 4,
                    "columns": [
                        {"name": "品牌", "declared_type": "TEXT", "nullable": True},
                        {"name": "型号", "declared_type": "TEXT", "nullable": True},
                        {"name": "头梁材质", "declared_type": "TEXT", "nullable": True},
                        {"name": "蓝牙版本", "declared_type": "TEXT", "nullable": True},
                    ],
                }
            ],
        }
    )
    database = tmp_path / "commerce.sqlite3"
    connection = sqlite3.connect(database)
    connection.execute(
        'CREATE TABLE "headphones" ("品牌" TEXT, "型号" TEXT, "头梁材质" TEXT, "蓝牙版本" TEXT)'
    )
    connection.executemany(
        'INSERT INTO "headphones" VALUES (?, ?, ?, ?)',
        [
            ("A", "H1", "铝合金+树脂", "5.0"),
            ("B", "H2", "铝合金+皮革", "5.1"),
            ("C", "H3", "不锈钢", "5.3"),
            ("D", "H4", "塑料", "无"),
        ],
    )
    connection.commit()
    connection.close()
    return GroundedSqlPostprocessor(catalog, database)


def test_repairs_compound_material_component_equality(tmp_path: Path) -> None:
    repair = _commerce_guard(tmp_path).repair(
        "头梁材质是铝合金的耳机有哪些？",
        'SELECT "品牌", "型号" FROM "headphones" WHERE "头梁材质" = \'铝合金\'',
    )

    assert repair.reasons == ("compound-material-membership",)
    assert "\"头梁材质\" LIKE '%铝合金%'" in repair.sql


def test_keeps_exact_material_value_as_equality(tmp_path: Path) -> None:
    sql = 'SELECT "型号" FROM "headphones" WHERE "头梁材质" = \'不锈钢\''
    repair = _commerce_guard(tmp_path).repair("头梁材质是不锈钢的耳机", sql)

    assert repair.sql == sql
    assert repair.reasons == ()


def test_repairs_inclusive_numeric_version_encoded_as_like(tmp_path: Path) -> None:
    repair = _commerce_guard(tmp_path).repair(
        "蓝牙5.0及以上的耳机",
        'SELECT "品牌", "型号" FROM "headphones" WHERE "蓝牙版本" LIKE \'%5.0%\'',
    )

    assert repair.reasons == ("inclusive-version-comparison",)
    assert 'CAST("蓝牙版本" AS REAL) >= 5.0' in repair.sql


def test_does_not_repair_version_like_without_inclusive_wording(tmp_path: Path) -> None:
    sql = 'SELECT "型号" FROM "headphones" WHERE "蓝牙版本" LIKE \'%5.0%\''
    repair = _commerce_guard(tmp_path).repair("蓝牙5.0的耳机", sql)

    assert repair.sql == sql
    assert repair.reasons == ()


def _real_catalog() -> SchemaCatalog:
    return SchemaCatalog.model_validate_json(
        Path("artifacts/data/schema_catalog.json").read_text(encoding="utf-8")
    )


def _real_guard() -> GroundedSqlPostprocessor:
    catalog = _real_catalog()
    return GroundedSqlPostprocessor(
        catalog,
        Path("artifacts/data/competition.sqlite3"),
    )


def test_repairs_generic_computer_table_and_semantic_columns() -> None:
    repair = _real_guard().repair(
        "推荐几台5000块以下的电脑",
        "SELECT 品牌, 型号, 价格_元 FROM computer WHERE 价格_元 <= 5000",
    )

    assert repair.reasons == ("generic-computer-table-family",)
    assert "FROM computer_join_main" in repair.sql
    assert '"品牌名称"' in repair.sql
    assert '"型号名称"' in repair.sql
    assert '"官方指导价" <= 5000' in repair.sql


def test_repairs_generic_computer_4050_to_canonical_catalog_value() -> None:
    repair = _real_guard().repair(
        "推荐几个显卡为4050的电脑",
        "SELECT 品牌, 型号, 显卡型号, 价格_元 FROM desktop_computer WHERE 显卡型号 = '4050'",
    )

    assert repair.reasons == (
        "generic-computer-table-family",
        "catalog-component-canonicalization",
    )
    assert "GeForce RTX 4050" in repair.sql
    assert "FROM computer_join_main" in repair.sql


def test_repairs_non_computer_component_to_canonical_catalog_value() -> None:
    repair = _real_guard().repair(
        "控制器是FOC的电动车有哪些？",
        'SELECT "型号", "控制器类型" FROM "electric_vehicle" WHERE "控制器类型" = \'FOC\'',
    )

    assert repair.reasons == ("catalog-component-canonicalization",)
    assert "FOC控制器" in repair.sql


def test_does_not_component_repair_unlisted_business_text_column() -> None:
    sql = 'SELECT "笔记本ID", "库存状态" FROM "computer_join_price" WHERE "库存状态" = \'健康\''
    repair = _real_guard().repair("库存状态是健康的电脑", sql)

    assert repair.sql == sql
    assert repair.reasons == ()


def test_does_not_reroute_explicit_laptop_or_desktop_questions() -> None:
    laptop_sql = 'SELECT "型号", "价格_元" FROM "laptop"'
    desktop_sql = 'SELECT "型号", "显卡型号" FROM "desktop_computer"'
    guard = _real_guard()

    assert guard.repair("笔记本电脑有哪些？", laptop_sql).sql == laptop_sql
    assert guard.repair("台式电脑有哪些？", desktop_sql).sql == desktop_sql


def test_does_not_reroute_unsupported_computer_filter_literal() -> None:
    sql = 'SELECT "型号" FROM "laptop" WHERE "型号" = \'A1\''
    repair = _real_guard().repair("有哪些电脑？", sql)

    assert repair.sql == sql
    assert repair.reasons == ()


def test_drops_unrequested_config_columns_misplaced_on_computer_main() -> None:
    repair = _real_guard().repair(
        "推荐几台CPU为i5-13420H的电脑",
        'SELECT "笔记本ID", "产品标题", "官方指导价", "处理器型号", '
        '"显卡型号", "内存总容量GB", "硬盘位1容量GB" '
        'FROM "computer_join_main" WHERE "处理器型号" = \'i5-13420H\'',
    )

    assert repair.reasons == ("unrequested-invalid-projection",)
    assert "内存总容量GB" not in repair.sql
    assert "硬盘位1容量GB" not in repair.sql
    assert "处理器型号" in repair.sql


def test_maps_generic_memory_capacity_to_computer_main() -> None:
    sql = (
        'SELECT "型号名称", "处理器型号", "内存总容量GB" '
        'FROM "computer_join_main" WHERE "内存总容量GB" >= 1024'
    )
    repair = _real_guard().repair(
        "给我推荐几台内存1TB以上的电脑",
        sql,
    )

    assert repair.reasons == ("generic-computer-capacity-column",)
    assert "标配内存GB" in repair.sql
    assert "内存总容量GB" not in repair.sql


def test_maps_generic_disk_space_to_computer_main() -> None:
    repair = _real_guard().repair(
        "给我推荐几台硬盘空间1TB以上的电脑",
        'SELECT "笔记本ID", "型号名称", "硬盘位1容量GB", '
        '"硬盘位2容量GB", "硬盘类型", "官方指导价" '
        'FROM "computer_join_main" WHERE "硬盘位1容量GB" >= 1024 '
        'OR "硬盘位2容量GB" >= 1024',
    )

    assert repair.reasons == ("generic-computer-capacity-column",)
    assert "标配硬盘容量GB" in repair.sql
    assert "硬盘位1容量GB" not in repair.sql
    assert "硬盘位2容量GB" not in repair.sql


def test_adds_declared_join_for_requested_config_field() -> None:
    repair = _real_guard().repair(
        "硬盘位1容量至少512GB的电脑",
        'SELECT "型号名称", "硬盘位1容量GB" FROM "computer_join_main" WHERE "硬盘位1容量GB" >= 512',
    )

    assert repair.reasons == ("requested-computer-family-join",)
    assert "JOIN computer_join_config" in repair.sql
    assert "computer_join_main.SKU_ID = computer_join_config.SKU_ID" in repair.sql
    assert 'computer_join_config."硬盘位1容量GB" >= 512' in repair.sql


def test_rebuilds_truncated_fromless_domain_query_from_grounded_values() -> None:
    repair = _real_guard().repair(
        "给我推荐几台国产单反相机",
        "SELECT 品牌, 系列, 型号, 产品类型, 保修期_年, 产品净重_kg, 机身尺寸_mm",
    )

    assert repair.reasons == ("fromless-explicit-domain-rebuild",)
    assert "FROM digital_camera" in repair.sql
    assert "digital_camera.\"原产地\" = '中国'" in repair.sql
    assert "digital_camera.\"产品类型\" = '单反相机'" in repair.sql


def test_repairs_child_bedroom_to_existing_scene_component() -> None:
    repair = _real_guard().repair(
        "小孩卧室用的空调",
        'SELECT "品牌", "型号", "适用场景" FROM "air_conditioner" '
        "WHERE \"适用场景\" LIKE '%小孩卧室%'",
    )

    assert repair.reasons == ("semantic-component-grounding",)
    assert "LIKE '%卧室%'" in repair.sql


def test_prunes_unsupported_same_field_semantic_conjunct() -> None:
    repair = _real_guard().repair(
        "小孩卧室用的空调",
        'SELECT "品牌", "型号", "适用场景" FROM "air_conditioner" '
        "WHERE \"适用场景\" LIKE '%卧室%' "
        "AND \"适用场景\" LIKE '%儿童%'",
    )

    assert repair.reasons == ("semantic-component-grounding",)
    assert "LIKE '%卧室%'" in repair.sql
    assert "儿童" not in repair.sql
    rows = SqlVerifier(
        _real_catalog(), database_path=Path("artifacts/data/competition.sqlite3")
    ).execute_rows(repair.sql)
    assert len(rows) == 14


def test_prunes_model_invented_supported_semantic_conjunct() -> None:
    repair = _real_guard().repair(
        "卧室用的空调",
        'SELECT "品牌", "型号" FROM "air_conditioner" '
        "WHERE \"适用场景\" LIKE '%卧室%' "
        "AND \"适用场景\" LIKE '%办公室%'",
    )

    assert "办公室" not in repair.sql


def test_keeps_unsupported_semantic_predicate_without_grounded_sibling() -> None:
    sql = 'SELECT "品牌", "型号" FROM "air_conditioner" WHERE "适用场景" LIKE \'%儿童%\''

    assert _real_guard().repair("儿童空调", sql).sql == sql


def test_does_not_prune_unsupported_semantic_disjunction() -> None:
    sql = (
        'SELECT "品牌", "型号" FROM "air_conditioner" '
        "WHERE \"适用场景\" LIKE '%卧室%' "
        "OR \"适用场景\" LIKE '%儿童%'"
    )

    assert _real_guard().repair("卧室或儿童场景的空调", sql).sql == sql


def test_regrounds_misplaced_wireless_headphone_predicates() -> None:
    sql = (
        'SELECT "品牌", "型号", "无线协议", "无线充电支持", "佩戴方式" '
        'FROM "headphones" '
        'WHERE NOT "无线协议" IS NULL '
        "AND \"无线充电支持\" = '是' "
        "AND \"佩戴方式\" = '无线'"
    )

    repair = _real_guard().repair("无线耳机推荐", sql)

    assert repair.reasons == (
        "categorical-literal-column-grounding",
        "unrequested-not-null-pruning",
    )
    assert "\"佩戴方式\" = '无线'" not in repair.sql
    assert "\"无线充电支持\" = '是'" not in repair.sql
    assert 'NOT "无线协议" IS NULL' not in repair.sql
    assert '"连接方式" IN' in repair.sql
    assert "蓝牙" in repair.sql
    rows = SqlVerifier(
        _real_catalog(), database_path=Path("artifacts/data/competition.sqlite3")
    ).execute_rows(repair.sql)
    assert len(rows) == 11


def test_keeps_explicit_wireless_charging_predicate() -> None:
    repair = _real_guard().repair(
        "支持无线充电的无线耳机推荐",
        'SELECT "品牌", "型号" FROM "headphones" '
        "WHERE \"无线充电支持\" = '是' "
        "AND \"佩戴方式\" = '无线'",
    )

    assert "\"无线充电支持\" = '是'" in repair.sql
    assert '"连接方式" IN' in repair.sql
    rows = SqlVerifier(
        _real_catalog(), database_path=Path("artifacts/data/competition.sqlite3")
    ).execute_rows(repair.sql)
    assert len(rows) == 1


def test_repairs_unrequested_filters_in_wireless_headphone_recommendation() -> None:
    sql = (
        'SELECT "品牌", "型号", "价格_元", "适用人群", "适用场景", '
        '"无线传输距离_m", "电池容量_mAh", "耳机续航时长_h", '
        '"无线充电支持", "降噪深度_dB", "信噪比_dB", "防水防尘等级" '
        'FROM "headphones" WHERE "无线充电支持" = \'是\' '
        'AND "无线传输距离_m" > 0 '
        'AND "适用人群" LIKE \'%用户%\' '
        'AND "适用场景" LIKE \'%场景%\' '
        'AND "降噪深度_dB" > 0 '
        'AND "信噪比_dB" > 0 '
        'AND "防水防尘等级" LIKE \'%等级%\''
    )

    repair = _real_guard().repair("无线耳机推荐", sql)

    assert "question-grounded-category-intent" in repair.reasons
    assert "unrequested-inferred-filter-pruning" in repair.reasons
    where = repair.sql.split(" WHERE ", 1)[1]
    assert '"连接方式" IN' in where
    for column in (
        "无线充电支持",
        "无线传输距离_m",
        "适用人群",
        "适用场景",
        "降噪深度_dB",
        "信噪比_dB",
        "防水防尘等级",
    ):
        assert column not in where
    rows = SqlVerifier(
        _real_catalog(), database_path=Path("artifacts/data/competition.sqlite3")
    ).execute_rows(repair.sql)
    assert len(rows) == 11


def test_keeps_explicit_capability_filters_while_pruning_unrequested_ones() -> None:
    noise = _real_guard().repair(
        "无线耳机带降噪",
        'SELECT "品牌", "型号" FROM "headphones" '
        'WHERE "降噪深度_dB" > 0 AND "无线传输距离_m" > 0',
    )
    waterproof = _real_guard().repair(
        "无线耳机防水",
        'SELECT "品牌", "型号" FROM "headphones" '
        "WHERE \"防水防尘等级\" LIKE '%IPX%' AND \"无线传输距离_m\" > 0",
    )

    assert '"降噪深度_dB" > 0' in noise.sql
    assert "无线传输距离_m" not in noise.sql
    assert "连接方式" in noise.sql
    assert '"防水防尘等级" LIKE \'%IPX%\'' in waterproof.sql
    assert "无线传输距离_m" not in waterproof.sql
    assert "连接方式" in waterproof.sql


def test_categorical_relocation_uses_unique_catalog_column_generically(
    tmp_path: Path,
) -> None:
    catalog = SchemaCatalog.model_validate(
        {
            "ddl": ('CREATE TABLE "products" ("型号" TEXT, "使用方式" TEXT, "安装方式" TEXT);'),
            "tables": [
                {
                    "name": "products",
                    "row_count": 2,
                    "columns": [
                        {"name": "型号", "declared_type": "TEXT", "nullable": True},
                        {
                            "name": "使用方式",
                            "declared_type": "TEXT",
                            "nullable": True,
                        },
                        {
                            "name": "安装方式",
                            "declared_type": "TEXT",
                            "nullable": True,
                        },
                    ],
                }
            ],
        }
    )
    database = tmp_path / "generic-categories.sqlite3"
    connection = sqlite3.connect(database)
    connection.execute('CREATE TABLE "products" ("型号" TEXT, "使用方式" TEXT, "安装方式" TEXT)')
    connection.executemany(
        'INSERT INTO "products" VALUES (?, ?, ?)',
        [("P1", "室内", "户外壁挂"), ("P2", "室内", "室内落地")],
    )
    connection.commit()
    connection.close()
    guard = GroundedSqlPostprocessor(catalog, database)

    repair = guard.repair(
        "推荐户外产品",
        'SELECT "型号" FROM "products" WHERE "使用方式" = \'户外\'',
    )

    assert repair.reasons == ("categorical-literal-column-grounding",)
    assert "\"安装方式\" IN ('户外壁挂')" in repair.sql
    assert SqlVerifier(catalog, database_path=database).execute_rows(repair.sql) == [("P1",)]


def test_repairs_exact_semantic_audience_to_component_membership() -> None:
    repair = _real_guard().repair(
        "适合学生的笔记本",
        'SELECT "品牌", "型号", "适用人群" FROM "laptop" WHERE "适用人群" = \'学生\'',
    )

    assert repair.reasons == ("semantic-component-grounding",)
    assert "\"适用人群\" LIKE '%学生%'" in repair.sql


def test_repairs_game_laptop_audience_to_catalog_backed_stem() -> None:
    repair = _real_guard().repair(
        "推荐3台游戏本",
        'SELECT "品牌", "型号", "价格_元", "适用人群" FROM "laptop" '
        "WHERE \"适用人群\" = '游戏玩家' ORDER BY \"价格_元\" ASC LIMIT 3",
    )

    assert "semantic-component-grounding" in repair.reasons
    assert "\"适用人群\" LIKE '%游戏%'" in repair.sql
    rows = SqlVerifier(
        _real_catalog(), database_path=Path("artifacts/data/competition.sqlite3")
    ).execute_rows(repair.sql)
    assert len(rows) == 2


def test_keeps_unsupported_semantic_partial_literal() -> None:
    sql = (
        'SELECT "品牌", "型号", "适用场景" FROM "air_conditioner" '
        "WHERE \"适用场景\" LIKE '%儿童房%'"
    )

    repair = _real_guard().repair("儿童房用的空调", sql)

    assert repair.sql == sql
    assert repair.reasons == ()
