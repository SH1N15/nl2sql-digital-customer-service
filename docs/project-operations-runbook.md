# 项目运行与维护手册

本文是当前发布版本的操作入口。其他实验记录不应替代这里的端口、启动顺序和目录维护约定。

常规使用优先执行 `bash scripts/start_demo.sh`。该脚本会检查运行资产、询问缺失模型是否
下载，并按 8001、8002、8000 的顺序启动服务。以下分步命令用于排障和人工控制。

## 1. 发布组成

运行所需资产：

```text
artifacts/data/competition.sqlite3
artifacts/data/schema_catalog.json
artifacts/checkpoints/qwen25-7b-customer-service-v5/
/mnt/workspace/modelscope/models/Qwen--Qwen2.5-7B-Instruct/snapshots/master
/mnt/workspace/modelscope/models/Qwen--Qwen3.5-0.8B/snapshots/master
```

代码与配置：

```text
src/nl2sql/
scripts/serve_qwen25_vllm.sh
scripts/serve_qwen35_answer_vllm.sh
configs/catalog-smartphone.example.json
configs/catalog-tablet.example.json
requirements.txt
requirements-serving-a10.txt
requirements-training-a10.txt
requirements-cloud-a10.freeze.txt
```

## 2. 已验证环境

```text
GPU: NVIDIA A10 24GB
Python: 3.12.13
CUDA: 12.8
PyTorch: 2.10.0+cu128
Transformers: 5.8.1
vLLM: 0.19.1
PEFT: 0.19.1
bitsandbytes: 0.50.0
```

应用依赖安装：

```bash
cd /mnt/workspace/NL2SQL
python -m pip install -r requirements-serving-a10.txt
```

`requirements.txt` 只覆盖 Web Agent 和目录 CLI；`requirements-serving-a10.txt` 才是从零
启动本项目两个 vLLM 服务的清单，包含 Torch、Transformers、vLLM 和 ModelScope。训练或
适配器检查使用 `requirements-training-a10.txt`，其中增加 PEFT、bitsandbytes 和 accelerate。

`requirements-cloud-a10.freeze.txt` 是成功环境的完整版本记录。当前云镜像已经能运行 vLLM
时，不要再次执行任何 GPU 清单的安装命令。Torch、CUDA wheel 和 vLLM 互相绑定，重装可能
直接破坏已经可用的环境；先运行：

```bash
python - <<'PY'
import importlib.metadata as m
for name in ("torch", "transformers", "vllm", "modelscope"):
    try:
        print(f"{name}=={m.version(name)}")
    except m.PackageNotFoundError:
        print(f"{name}: MISSING")
PY
```

## 3. 端口与显存分配

```text
8000  Web Agent / FastAPI
8001  Qwen2.5-7B v5 SQL model
8002  Qwen3.5-0.8B answer renderer
```

同一张 A10 同时运行两个 vLLM 时：

```text
Qwen2.5 GPU_MEMORY_UTILIZATION=0.78
Qwen3.5 GPU_MEMORY_UTILIZATION=0.12
```

必须先启动 Qwen2.5，再启动 Qwen3.5。旧的 0.8B 服务如果先占用显存，7B 在初始化 KV
cache 时可能报 `No available memory for the cache blocks`。

## 4. 启动前检查

```bash
cd /mnt/workspace/NL2SQL
mkdir -p artifacts/metrics/catalog-cold-start

test -f artifacts/data/competition.sqlite3
test -f artifacts/data/schema_catalog.json
test -f artifacts/checkpoints/qwen25-7b-customer-service-v5/adapter_config.json
test -f artifacts/checkpoints/qwen25-7b-customer-service-v5/adapter_model.safetensors

test -d /mnt/workspace/modelscope/models/Qwen--Qwen2.5-7B-Instruct/snapshots/master
test -d /mnt/workspace/modelscope/models/Qwen--Qwen3.5-0.8B/snapshots/master

ss -ltnp | grep -E ':8000|:8001|:8002' || true
nvidia-smi
```

日志重定向发生在命令执行之前。当前目录不对或日志目录不存在时，shell 会直接退出，Python
甚至没有启动。因此下面所有命令都先 `cd /mnt/workspace/NL2SQL`，日志使用绝对路径。

## 5. 启动 Qwen2.5 v5

```bash
cd /mnt/workspace/NL2SQL
mkdir -p /mnt/workspace/NL2SQL/artifacts/metrics/catalog-cold-start

nohup env \
  MODELSCOPE_CACHE=/mnt/workspace/modelscope \
  MODEL_PATH=/mnt/workspace/modelscope/models/Qwen--Qwen2.5-7B-Instruct/snapshots/master \
  LORA_PATH=/mnt/workspace/NL2SQL/artifacts/checkpoints/qwen25-7b-customer-service-v5 \
  BASE_SERVED_MODEL_NAME=Qwen2.5-7B-Instruct-base \
  SERVED_MODEL_NAME=Qwen2.5-7B-CustomerService-v5 \
  MAX_LORA_RANK=32 \
  MAX_MODEL_LEN=4096 \
  MAX_NUM_SEQS=8 \
  MAX_NUM_BATCHED_TOKENS=8192 \
  GPU_MEMORY_UTILIZATION=0.78 \
  PORT=8001 \
  bash scripts/serve_qwen25_vllm.sh \
  > /mnt/workspace/NL2SQL/artifacts/metrics/catalog-cold-start/sql-vllm.log 2>&1 &

echo $! > /mnt/workspace/NL2SQL/artifacts/metrics/catalog-cold-start/sql-vllm.pid

for i in $(seq 1 120); do
  curl -sf http://127.0.0.1:8001/v1/models >/dev/null && break
  sleep 5
done

curl -sf http://127.0.0.1:8001/v1/models | python -m json.tool || {
  tail -n 100 artifacts/metrics/catalog-cold-start/sql-vllm.log
  exit 1
}
```

模型列表中应同时出现 base alias 和 `Qwen2.5-7B-CustomerService-v5`。

## 6. 启动 Qwen3.5-0.8B

Qwen2.5 成功后再执行：

```bash
cd /mnt/workspace/NL2SQL

nohup env \
  MODELSCOPE_CACHE=/mnt/workspace/modelscope \
  MODEL_PATH=/mnt/workspace/modelscope/models/Qwen--Qwen3.5-0.8B/snapshots/master \
  SERVED_MODEL_NAME=Qwen3.5-0.8B-Answer \
  PORT=8002 \
  MAX_MODEL_LEN=1024 \
  MAX_NUM_SEQS=16 \
  MAX_NUM_BATCHED_TOKENS=2048 \
  GPU_MEMORY_UTILIZATION=0.12 \
  bash scripts/serve_qwen35_answer_vllm.sh \
  > /mnt/workspace/NL2SQL/artifacts/metrics/catalog-cold-start/answer-vllm.log 2>&1 &

echo $! > /mnt/workspace/NL2SQL/artifacts/metrics/catalog-cold-start/answer-vllm.pid

for i in $(seq 1 120); do
  curl -sf http://127.0.0.1:8002/v1/models >/dev/null && break
  sleep 5
done

curl -sf http://127.0.0.1:8002/v1/models | python -m json.tool || {
  tail -n 100 artifacts/metrics/catalog-cold-start/answer-vllm.log
  exit 1
}
```

脚本会先检查当前 vLLM 是否支持 `--language-model-only`。当前验证版本 0.19.1 支持该参数。

## 7. 启动 Web Agent

```bash
cd /mnt/workspace/NL2SQL

nohup env \
  LLM_PROVIDER=vllm-local \
  LLM_BASE_URL=http://127.0.0.1:8001/v1 \
  LLM_WIRE_API=chat_completions \
  LLM_REQUIRE_LOCAL=true \
  LLM_MODEL=Qwen2.5-7B-CustomerService-v5 \
  LLM_TEMPERATURE=0 \
  LLM_MAX_OUTPUT_TOKENS=192 \
  LLM_CHAT_TEMPLATE_ENABLE_THINKING=false \
  LLM_MIN_REQUEST_INTERVAL_SECONDS=0 \
  FEW_SHOT_K=2 \
  ANSWER_ENABLED=true \
  ANSWER_BASE_URL=http://127.0.0.1:8002/v1 \
  ANSWER_MODEL=Qwen3.5-0.8B-Answer \
  ANSWER_REQUIRE_LOCAL=true \
  ANSWER_TIMEOUT_SECONDS=8 \
  ANSWER_TEMPERATURE=1.0 \
  ANSWER_TOP_P=1.0 \
  ANSWER_TOP_K=20 \
  ANSWER_MIN_P=0.0 \
  ANSWER_PRESENCE_PENALTY=2.0 \
  ANSWER_REPETITION_PENALTY=1.0 \
  ANSWER_MAX_OUTPUT_TOKENS=192 \
  ANSWER_CHAT_TEMPLATE_ENABLE_THINKING=false \
  ANSWER_THINKING_PARAMETER=enable_thinking \
  python -m nl2sql.cli serve \
    --agent-mode nl2sql \
    --prompt-strategy retrieved-compact-linked \
    --host 0.0.0.0 \
    --port 8000 \
  > /mnt/workspace/NL2SQL/artifacts/metrics/catalog-cold-start/web-agent.log 2>&1 &

echo $! > /mnt/workspace/NL2SQL/artifacts/metrics/catalog-cold-start/web-agent.pid

for i in $(seq 1 60); do
  curl -sf http://127.0.0.1:8000/healthz && break
  sleep 2
done

curl -sf http://127.0.0.1:8000/healthz || {
  tail -n 100 artifacts/metrics/catalog-cold-start/web-agent.log
  exit 1
}
```

DSW 中需要为 8000 配置端口映射，浏览器才能访问网页。

## 8. Smoke test

```bash
curl -sS -X POST http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"phone-smoke","message":"星舟 X1 Pro 的价格、内存和存储是多少？","answer_style":"natural"}' \
  | tee artifacts/metrics/catalog-cold-start/smartphone-response.json \
  | python -m json.tool

curl -sS -X POST http://127.0.0.1:8000/api/chat \
  -H 'Content-Type: application/json' \
  -d '{"session_id":"tablet-smoke","message":"推荐几款3000元以内且有库存的平板电脑","answer_style":"natural"}' \
  | tee artifacts/metrics/catalog-cold-start/tablet-response.json \
  | python -m json.tool
```

响应应包含 `answer`、`evidence`、`result_count` 和 `trace_id`。自然回答失败时，答案仍会
返回，但 trace 中会记录 `answer_fallback_reason`。

## 9. 导入手机和平板目录

目录更新必须在 Web Agent 停止或尚未启动时进行。先 dry-run：

```bash
cd /mnt/workspace/NL2SQL
mkdir -p artifacts/metrics/catalog-cold-start

python -m nl2sql.cli catalog-update \
  --input-path datasets/catalog_demo/smartphone-demo.xlsx \
  --config-path configs/catalog-smartphone.example.json \
  --artifacts-dir artifacts \
  --dry-run \
  --report-output artifacts/metrics/catalog-cold-start/smartphone-dry-run.json

python -m nl2sql.cli catalog-update \
  --input-path datasets/catalog_demo/tablet-demo.xlsx \
  --config-path configs/catalog-tablet.example.json \
  --artifacts-dir artifacts \
  --dry-run \
  --report-output artifacts/metrics/catalog-cold-start/tablet-dry-run.json
```

正式导入：

```bash
python -m nl2sql.cli catalog-update \
  --input-path datasets/catalog_demo/smartphone-demo.xlsx \
  --config-path configs/catalog-smartphone.example.json \
  --artifacts-dir artifacts \
  --replace \
  --report-output artifacts/metrics/catalog-cold-start/smartphone-import.json

python -m nl2sql.cli catalog-update \
  --input-path datasets/catalog_demo/tablet-demo.xlsx \
  --config-path configs/catalog-tablet.example.json \
  --artifacts-dir artifacts \
  --replace \
  --report-output artifacts/metrics/catalog-cold-start/tablet-import.json
```

`--replace` 使脚本可重复执行。第一次导入不存在的表时，它仍按 add 模式提交。

每次正式更新都会在 `artifacts/data/backups/catalog-update-<timestamp>/` 保存数据库、
SchemaCatalog 和报告。提交后只重启 Web Agent，两个 vLLM 服务不需要重启。

## 10. 增加另一张商品表

准备两个文件：

1. UTF-8 CSV 或单 worksheet XLSX。
2. JSON manifest，声明表名、表别名、列顺序、列类型和可选语义元数据。

manifest 示例：

```json
{
  "table_name": "tablet",
  "aliases": ["平板", "平板电脑"],
  "columns": [
    {"name": "品牌", "type": "TEXT"},
    {"name": "型号", "type": "TEXT"},
    {"name": "价格_元", "type": "REAL"}
  ],
  "field_aliases": {
    "价格_元": ["价格", "预算"]
  },
  "component_columns": [],
  "semantic_columns": []
}
```

独立商品表不需要声明 Join。只有代码已经实现、SchemaCatalog 已评审的业务关系才能加入
Join，不能依靠模型猜连接条件。

## 11. 停止服务

优先使用记录的 PID：

```bash
cd /mnt/workspace/NL2SQL

for file in \
  artifacts/metrics/catalog-cold-start/web-agent.pid \
  artifacts/metrics/catalog-cold-start/answer-vllm.pid \
  artifacts/metrics/catalog-cold-start/sql-vllm.pid; do
  if test -f "$file"; then
    kill -TERM "$(cat "$file")" 2>/dev/null || true
  fi
done

sleep 10
```

检查端口与显存：

```bash
ss -ltnp | grep -E ':8000|:8001|:8002' || true
nvidia-smi
```

## 12. 常见故障

### 日志或 PID 文件目录不存在

症状：

```text
bash: artifacts/metrics/...: 没有那个文件或目录
```

原因通常是当前目录仍在 `/mnt/workspace`，或者没有创建日志目录。执行：

```bash
cd /mnt/workspace/NL2SQL
mkdir -p artifacts/metrics/catalog-cold-start
```

### 主模型没有 KV cache

症状：

```text
ValueError: No available memory for the cache blocks
```

先检查 8002 是否残留旧模型，并清理本项目进程：

```bash
ss -ltnp | grep -E ':8000|:8001|:8002' || true
pgrep -af 'vllm|EngineCore|nl2sql.cli serve' || true

pkill -TERM -f '[v]llm' || true
pkill -TERM -f '[n]l2sql.cli serve' || true
sleep 10

pkill -KILL -f '[v]llm' || true
pkill -KILL -f '[n]l2sql.cli serve' || true
sleep 10

nvidia-smi
```

显存释放后按 8001、8002、8000 的顺序重启。

如果 `fuser` 看不到进程，但显存仍被占用，CUDA 上下文可能位于当前容器命名空间之外。
此时需要在 DSW 控制台停止并重新启动实例，重开终端没有作用。

### SHA256 文件把文件名读成 `tar.gz\r`

Windows 生成的校验文件可能使用 CRLF。云端执行：

```bash
sed -i 's/\r$//' package.sha256
sha256sum -c package.sha256
```

### 端口冲突

`scripts/serve_qwen25_vllm.sh` 的默认端口是 8000，而 Web Agent 也默认 8000。当前发布必须
显式设置 `PORT=8001`，不能依赖脚本默认值。

### 自然回答回退

先确认：

```bash
curl -sf http://127.0.0.1:8002/v1/models | python -m json.tool
```

回答模型故障不会影响 SQL 和 Evidence。`answer_style` 会回退到 `fast`，具体异常记录在 trace。

## 13. 最终归档

至少保存：

```text
artifacts/data/competition.sqlite3
artifacts/data/schema_catalog.json
artifacts/checkpoints/qwen25-7b-customer-service-v5/
artifacts/metrics/catalog-cold-start/
datasets/catalog_demo/
configs/catalog-smartphone.example.json
configs/catalog-tablet.example.json
requirements*.txt
docs/project-*.md
```

基础模型体积较大，可以保留 ModelScope 模型 ID、revision 和基础权重 manifest，不必随代码
仓库重复归档。
