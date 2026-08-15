# 从用户问题到客服回答：完整运行链路

本文解释一次请求在系统中经过的全部环节。阅读顺序与真实调用顺序一致，重点列出每一步
涉及的文件、代码入口、输入输出和技术选择。

## 1. 总体流程

```text
浏览器输入中文问题
  -> POST /api/chat
  -> 客服路由与会话 trace
  -> Schema / few-shot / 目录值检索
  -> 构造 retrieved-compact-linked prompt
  -> Qwen2.5-7B v5 生成 SQL
  -> SQL 提取、解析、表列校验、只读试执行
  -> Schema repair / grounding guard / projection repair
  -> 问题约束核验并执行 SQLite
  -> rows 转 Evidence
  -> 确定性客服回答
  -> 可选：Qwen3.5-0.8B 选择开场和收尾风格
  -> 返回 answer、evidence、result_count、trace_id
  -> 页面拉取 trace 并展示生成 SQL 与 guard 信息
```

运行时有三个进程：

| 进程 | 端口 | 作用 | 启动文件 |
|---|---:|---|---|
| Web Agent | 8000 | 网页、API、检索、SQL 处理、执行与回答 | `python -m nl2sql.cli serve` |
| SQL vLLM | 8001 | Qwen2.5-7B + v5 LoRA，生成 SQL | `scripts/serve_qwen25_vllm.sh` |
| Answer vLLM | 8002 | Qwen3.5-0.8B，可选回答风格 | `scripts/serve_qwen35_answer_vllm.sh` |

SQLite 和 SchemaCatalog 由 Web Agent 直接加载，不经过模型服务。

## 2. 浏览器提交问题

前端位于 [`src/nl2sql/web/index.html`](../src/nl2sql/web/index.html)。用户点击发送后，页面
向 `/api/chat` 提交：

```json
{
  "session_id": "tablet-cold-start",
  "message": "推荐几款3000元以内且有库存的平板电脑",
  "answer_style": "natural"
}
```

`answer_style` 有两个值：

- `fast`：只使用确定性回答器，不调用 0.8B 模型。
- `natural`：事实生成完成后，再请求 0.8B 模型选择表达风格。

页面收到响应后，会使用 `trace_id` 请求 `/api/traces/{trace_id}`，展开显示生成 SQL、
校验错误、grounding 原因和回答回退信息。

## 3. FastAPI 接口与服务构造

HTTP 服务定义在 [`src/nl2sql/service.py`](../src/nl2sql/service.py)：

- `GET /`：返回网页。
- `GET /healthz`：健康检查，正常时返回 `{"status":"ok"}`。
- `POST /api/chat`：调用 `Nl2SqlCustomerServiceAgent.respond()`。
- `GET /api/traces/{trace_id}`：读取本次请求的执行摘要。

请求和响应模型位于
[`src/nl2sql/customer_service.py`](../src/nl2sql/customer_service.py)：

- `ChatRequest` 约束会话 ID、问题长度和回答模式。
- `ChatResponse` 返回 `answer`、`route`、`evidence`、`clarification`、
  `result_count` 和 `trace_id`。
- `TraceResponse` 记录 SQL、guard、校验和回答模型信息。

CLI 入口在 [`src/nl2sql/cli.py`](../src/nl2sql/cli.py) 的 `serve_command()`。当
`--agent-mode nl2sql` 启用时，它会：

1. 读取 `Settings` 和 `AnswerSettings`。
2. 调用 `_pipeline()` 构造 NL2SQL 生成管线。
3. 在自然回答开启时构造 `EvidenceAnswerRewriter`。
4. 调用 `create_app()`，最后由 Uvicorn 监听 8000。

Web Agent 启动时加载：

```text
artifacts/data/schema_catalog.json
artifacts/data/competition.sqlite3
```

如果目录更新曾在两个文件替换之间中断，服务启动前会调用
`recover_interrupted_catalog_update()` 恢复一致的数据库和 SchemaCatalog。

## 4. 客服路由不是 SQL 路由

`Nl2SqlCustomerServiceAgent.respond()` 首先建立 `trace_id`，然后判断问题属于哪种客服
表达：

- `product_fact`：单个商品事实。
- `recommendation`：筛选或推荐。
- `comparison`：两个或多个商品比较。
- `unsupported`：订单、物流、退款等当前目录不处理的业务。

这个 route 主要决定回答措辞和比较校验，不直接决定 SQL 表。真正的表选择由下一阶段的
Schema linking、表别名和 prompt DDL 完成。

`unsupported` 请求不会调用模型，也不会执行 SQL。其余请求转换为 `CustomerQuestion`，
依次调用：

```python
pipeline.generate_one(question)
executor.execute(message, predicted_sql)
```

## 5. Schema、样例和值检索

生成管线由 [`src/nl2sql/cli.py`](../src/nl2sql/cli.py) 的 `_pipeline()` 组装。当前 Web
部署使用 `retrieved-compact-linked` 策略和 `FEW_SHOT_K=2`。

### 5.1 SchemaCatalog

数据结构定义在 [`src/nl2sql/models.py`](../src/nl2sql/models.py)。除了表名、列名、DDL
和 Join，当前目录还保存：

- `table_aliases`：例如“手机”“智能手机”映射到 `smartphone`。
- `field_aliases`：例如“芯片”“SoC”映射到 `处理器型号`。
- `component_columns`：允许对 CPU、GPU、接口、控制器等部件值做唯一目录匹配。
- `semantic_columns`：允许“摄影/游戏”“卧室/客厅”等复合值做成员匹配。

### 5.2 Few-shot retrieval

`FewShotRetriever` 从 development examples 中按 BM25 取相似问题。这样做不需要额外
embedding 服务，运行简单，也能把相似 SQL 结构带入 prompt。

### 5.3 Value grounding

`ValueGrounder.from_sqlite()` 从 SQLite 建立目录值索引。问题中的品牌、型号、类别和值
可以与真实数据库枚举对齐，减少模型凭语言常识猜测存储格式的情况。

### 5.4 Schema linking

[`src/nl2sql/generation/prompts.py`](../src/nl2sql/generation/prompts.py) 中的
`CompactLinkedRetrievedPromptBuilder` 会组合：

1. BM25 few-shot 样例。
2. 表别名和业务域提示。
3. SchemaLinker 选中的表列。
4. SQLite value hints。
5. 允许的 DDL 和已声明 Join。
6. 只输出 SQLite `SELECT` 的约束。

prompt 中被选中的 DDL 表会形成 allowed-table guard。模型后续即使生成了语法正确的
SQL，只要引用未暴露的表，也会被拒绝。

## 6. Qwen2.5-7B v5 生成 SQL

模型调用实现位于
[`src/nl2sql/generation/backend.py`](../src/nl2sql/generation/backend.py)。Web Agent 通过
OpenAI-compatible Chat Completions 请求本机 vLLM：

```text
LLM_BASE_URL=http://127.0.0.1:8001/v1
LLM_MODEL=Qwen2.5-7B-CustomerService-v5
LLM_WIRE_API=chat_completions
LLM_REQUIRE_LOCAL=true
LLM_TEMPERATURE=0
LLM_MAX_OUTPUT_TOKENS=192
LLM_CHAT_TEMPLATE_ENABLE_THINKING=false
```

`LLM_REQUIRE_LOCAL=true` 会拒绝非 loopback endpoint，防止本应本地运行的目录问题被意外
发送到远端服务。

SQL 模型服务由 [`scripts/serve_qwen25_vllm.sh`](../scripts/serve_qwen25_vllm.sh) 启动。
关键技术参数是：

- Qwen2.5-7B-Instruct 基础权重。
- v5 rank-32 LoRA adapter。
- BF16 推理。
- 4096 token 上下文。
- prefix caching。
- vLLM continuous batching，最多 8 sequences、8192 batched tokens。
- temperature 0，保证演示查询尽量稳定。

backend 对临时网络错误和限流做有限重试，但不会无限重发。

## 7. 从模型文本中提取 SQL

模型返回的原始文本不直接进入 SQLite。
[`src/nl2sql/pipeline.py`](../src/nl2sql/pipeline.py) 的 `extract_sql()` 会：

1. 移除或拆分 `<think>` 内容。
2. 优先提取 fenced SQL。
3. 从普通文本中寻找 `SELECT` 或 `WITH` 查询。
4. 使用 SQLGlot 尝试解析多个候选。
5. 选取最长的可解析 SQLite Query。
6. 只保留第一个非字符串内部的分号之前的语句。

这一步解决模型偶尔附带解释、Markdown 或多余尾注的问题，但不会修复语义错误。

## 8. SQL 校验与 Schema 修复

[`src/nl2sql/verification/sql.py`](../src/nl2sql/verification/sql.py) 中的 `SqlVerifier` 依次
检查：

- 是否恰好一条语句。
- 是否为只读 `SELECT`/Query。
- SQLGlot 是否能按 SQLite 方言解析。
- 表名、列名和作用域是否合法。
- 是否引用 prompt 未授权的表。
- SQLite 是否能在只读连接中执行。

数据库连接使用 `mode=ro` 和 `PRAGMA query_only=ON`。progress handler 会限制虚拟机
执行步数，避免错误查询长期占用服务。

如果错误是未知列，
[`src/nl2sql/schema_repair.py`](../src/nl2sql/schema_repair.py) 的
`UniqueColumnRepairer` 只在存在唯一、同单位、包含式候选时替换列名。无法唯一确定时不猜。

通用修复仍失败时，管线最多进行一次模型 correction retry，提示模型只返回修正后的
SQLite `SELECT`。第二次结果仍需经过完整校验。

## 9. Grounding guard 与投影补全

语法有效不等于能正确回答问题。系统在执行前还有两层后处理。

### 9.1 GroundedSqlPostprocessor

[`src/nl2sql/grounding_guard.py`](../src/nl2sql/grounding_guard.py) 使用 SQLGlot AST 和真实
目录值处理这些问题：

- “电脑”路由到电脑主表、配置表和价格表的业务 family，避免只看单表。
- “4050”在允许的 GPU 字段中唯一匹配完整目录值，如 `RTX 4050`。
- `i5-13420H`、`Wi-Fi 6`、`USB-C`、`FOC` 等部件值按目录规范化。
- “小孩卧室”可以与复合场景中的“卧室”成员对齐。
- 错放到其他列的类别谓词，只有在目录值能唯一支持时才迁移。
- 模型凭空增加的场景、能力或占位谓词，在安全的正向 `AND` 分支中可以移除。
- 明确数值、身份、否定和 `OR` 约束不会被宽泛改写。

型号、ID、价格、容量、库存和状态等身份或数值字段不允许模糊 component 匹配。

### 9.2 ProjectionSupersetPostprocessor

[`src/nl2sql/postprocessing.py`](../src/nl2sql/postprocessing.py) 对简单查询补充客服回答所需
字段，例如型号、价格、库存和问题明确提到的属性。它会避开聚合、`DISTINCT`、
`GROUP BY` 和复杂星号投影，最多保留 12 个字段，防止“SQL 查对了商品但没带回答字段”。

任何修复后的 SQL 都要重新通过 `SqlVerifier`。修复让 SQL 失效时，系统保留原 SQL 或
进入安全失败路径。

## 10. 问题约束核验与只读执行

[`src/nl2sql/grounded_execution.py`](../src/nl2sql/grounded_execution.py) 的
`GroundedSqlExecutor` 在真正取数前，再比较问题和 SQL：

- SQL 中的型号是否确实出现在问题中。
- 数值、单位和比较方向是否一致。
- 用户要求的上下界是否被模型改掉。
- comparison 请求是否返回了所有被比较型号。

通过后才执行 SQLite。输出 `GroundedExecution`：

```text
status
sql
validation
columns
rows
expected_models
returned_models
missing_models
reason_codes
```

常见状态包括正常回答、verified no-match、invalid SQL、constraint mismatch 和
partial comparison。空结果不是系统异常；只要 SQL 和约束有效，它会进入正常的空结果回复。

## 11. Rows 转为 Evidence

客服层把查询结果转换为最多 20 条 `Evidence`：

```json
{
  "title": "星舟 X1 Pro",
  "fields": {
    "价格_元": 5299,
    "内存容量_GB": 16,
    "存储容量_GB": 512
  }
}
```

标题通常由品牌、型号或商品标识字段组成；其余列进入 `fields`。页面和回答器只消费
Evidence，不再直接拼接未经验证的模型文本。

## 12. 确定性回答与可选自然表达

默认回答由 [`src/nl2sql/customer_service.py`](../src/nl2sql/customer_service.py) 的确定性
composer 生成。价格、型号、库存、数量和结果总数均来自 Evidence。

自然模式使用 `EvidenceAnswerRewriter` 调用 8002 的 Qwen3.5-0.8B，但发给模型的内容只有：

```text
route
result_count
evidence_item_count
```

模型必须返回严格 JSON：

```json
{"opening_style":"warm","closing_style":"continue"}
```

它不接收商品标题、价格或规格，也不生成事实句子。最终回答仍由确定性 composer 按选中的
风格模板渲染。模型超时、不可用或 JSON 无效时，自动回退到 `fast` 回答。

这种设计保留了更自然的语气，又避免小模型给已验证数据添加不存在的描述。

## 13. 响应与 trace

API 最终返回：

```json
{
  "answer": "...",
  "route": "recommendation",
  "evidence": [],
  "clarification": [],
  "result_count": 3,
  "trace_id": "..."
}
```

trace 额外保存：

- `generated_sql`
- `validation_errors`
- `guard_status` 与 `guard_reasons`
- `matched_models` 与 `missing_models`
- `sql_executed`
- `answer_style`
- `answer_model`、延迟和 fallback reason

服务最多保留 512 条内存 trace，适合演示和排障，不是长期审计数据库。

## 14. 手机和平板如何进入同一链路

新增目录走离线 CLI，不修改前端，也不重新训练模型：

```bash
python -m nl2sql.cli catalog-update \
  --input-path datasets/catalog_demo/tablet-demo.xlsx \
  --config-path configs/catalog-tablet.example.json \
  --artifacts-dir artifacts
```

实现位于 [`src/nl2sql/catalog_update.py`](../src/nl2sql/catalog_update.py)。流程是：

1. 校验 CSV/XLSX 表头与 manifest 的列顺序完全一致。
2. 校验 `TEXT`、`INTEGER`、`REAL` 类型和空值。
3. 复制当前 SQLite 与 SchemaCatalog 到临时目录。
4. 在 candidate 中创建或替换表，并写入 alias、field alias、component 和 semantic 元数据。
5. 验证 candidate 数据库与 catalog。
6. 创建旧版本备份。
7. 原子替换正式 `competition.sqlite3` 和 `schema_catalog.json`。

Web Agent 重启后重新加载 Schema、值索引和 aliases。下一次手机或平板问题会自然进入第 5
步的 Schema linking 和 value grounding。Qwen2.5 与 Qwen3.5 服务不需要重启。

## 15. 安全失败路径

系统没有把“必须回答”作为最高优先级。以下情况会明确拒绝或澄清：

- 订单、物流、退款等不在目录查询范围内。
- SQL 语法错误或引用不存在的表列。
- SQL 引用了 prompt 未授权的表。
- 数值、单位、型号或比较约束与问题冲突。
- 比较题缺少某个指定商品。
- 查询正确执行但没有匹配记录。
- 自然回答模型不可用。

最后一种只影响语气，会回退到确定性回答；前几种不会拿未经验证的数据组织客服答案。

## 16. 技术清单

| 层 | 技术 |
|---|---|
| 模型 | Qwen2.5-7B-Instruct、QLoRA/PEFT、Qwen3.5-0.8B |
| 推理 | vLLM、BF16、LoRA serving、prefix caching、continuous batching |
| API | FastAPI、Uvicorn、OpenAI-compatible Chat Completions |
| SQL | SQLite、SQLGlot、只读连接、AST 后处理 |
| 检索 | BM25 few-shot、SchemaLinker、ValueGrounder |
| 配置 | Pydantic Settings、环境变量、JSON manifest |
| 数据导入 | openpyxl、CSV/XLSX、SQLite backup、原子文件替换 |
| 可靠性 | response cache、有限重试、trace、校验与安全回退 |
| 前端 | 原生 HTML/CSS/JavaScript |

完整启动命令和故障处理见
[项目运行与维护手册](project-operations-runbook.md)。
