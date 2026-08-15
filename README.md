# NL2SQL Digital Customer Service

这个个人项目用于查询数码商品目录：用户用中文提问，系统检索相关表结构和目录值，
由本地 Qwen2.5-7B 生成 SQLite 查询，经只读校验、grounding guard 和结果证据约束后，
返回可追溯的客服回答。可选的 Qwen3.5-0.8B 进行拟人化回答。

## 功能

- 中文商品查询、筛选、推荐和多商品比较
- 多表电脑目录与手机、平板等独立商品表
- Schema linking、BM25 few-shot 和目录值匹配
- SQLGlot 解析、只读 SQLite 执行和问题约束核验
- 基于查询结果 Evidence 的确定性回答
- 可选自然表达层，失败时自动回退
- CSV/XLSX 离线目录更新，无需重新训练模型
- 网页、API、执行 trace 和目录维护 CLI

## 运行拓扑

| 服务 | 端口 | 作用 |
|---|---:|---|
| Web Agent | 8000 | 网页、API、检索、SQL 校验、执行与回答 |
| Qwen2.5 vLLM | 8001 | NL2SQL 主模型与 LoRA adapter |
| Qwen3.5 vLLM | 8002 | 可选回答风格选择器 |

已验证的单卡环境为 NVIDIA A10 24GB、Python 3.12、CUDA 12.8、vLLM 0.19.1。
GPU 软件栈与云镜像强相关，请先阅读
[模型与运行时说明](MODEL_NOTICE.md)，不要在可用环境中盲目重装 Torch 或 vLLM。

## 依赖清单

依赖按用途拆分，避免把训练工具误装到只提供推理的环境：

| 清单 | 用途 |
|---|---|
| `requirements.txt` | 目录 CLI、FastAPI Web Agent、SQLite 校验和回答层；不启动模型服务 |
| `requirements-serving-a10.txt` | A10 上启动 Qwen2.5/Qwen3.5 vLLM，包含 `torch`、`transformers`、`vllm` 和 ModelScope 下载依赖 |
| `requirements-training-a10.txt` | QLoRA 训练及本地适配器检查，额外包含 `peft`、`bitsandbytes`、`accelerate` |
| `requirements-dev.txt` | 测试和静态检查 |
| `requirements-cloud-a10.freeze.txt` | 已验证云镜像的项目关键版本记录，不是现有云环境的盲装命令 |

全新 A10 推理环境可执行：

```bash
python -m pip install -r requirements-serving-a10.txt
```

已经能运行 vLLM 的云镜像只需确认版本，不要重复安装 Torch、CUDA wheel 或 vLLM；它们必须
来自同一套兼容组合。训练环境与推理环境建议分开。

这些清单列出项目直接依赖；`vllm` 和 `torch` 会继续解析匹配的 CUDA/NVIDIA、Triton 等传递
依赖，不需要手工把整套底层 wheel 复制到清单中。也可以使用等价的 Python 包安装方式：

```bash
python -m pip install ".[serving-a10]"
```

## 快速启动

```bash
git clone https://github.com/SH1N15/nl2sql-digital-customer-service.git
cd nl2sql-digital-customer-service
python -m pip install -r requirements-serving-a10.txt
bash scripts/start_demo.sh
```

脚本按 `8001 -> 8002 -> 8000` 的顺序启动服务。缺少基础模型或 v5 adapter 时，脚本会先
显示来源、目标位置和体积风险，再询问是否下载；未经确认不会下载。自然回答模型可以跳过，
此时系统继续使用确定性回答。

启动成功后访问 `http://127.0.0.1:8000/`。停止本项目记录的进程：

```bash
bash scripts/stop_demo.sh
```

## 更新商品表

```bash
bash scripts/update_catalog.sh \
  datasets/catalog_demo/tablet-demo.xlsx \
  configs/catalog-tablet.example.json \
  --replace
```

脚本先 dry-run 并展示报告，确认后原子更新 SQLite 与 SchemaCatalog，只重启 Web Agent，
不会重新训练或重启两个模型服务。加入新表时复制现有 manifest，明确列类型、表别名、字段
别名和允许的目录匹配字段。

## 文档

- [完整运行链路](docs/project-runtime-chain.md)
- [运行与维护手册](docs/project-operations-runbook.md)
- [目录更新手册](docs/catalog-update-runbook.md)
- [数据说明](DATA_NOTICE.md)
- [安全说明](SECURITY.md)

## 资产边界

仓库不包含 Qwen 基础模型。v5 adapter 权重作为 GitHub Release 资产单独提供，Git 历史中只
保留 adapter 配置。示例手机和平板数据为合成数据，不含个人客户数据。模型、数据与代码
分别适用各自的许可和使用条款，详见 `MODEL_NOTICE.md`、`DATA_NOTICE.md` 和 `LICENSE`。

## 限制

- 当前聚焦数码商品目录，不处理订单、物流、退款等交易系统能力。
- Web Agent 本身不带身份认证，公网部署必须置于认证网关之后。
- 目录 Join 只允许代码和 SchemaCatalog 中已声明的关系，不能由模型临时猜测。
- 空结果会作为已验证的无匹配结果回答，不会生成不存在的商品信息。
