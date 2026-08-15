#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_DIR="${RUNTIME_DIR:-$ROOT_DIR/artifacts/metrics/demo-runtime}"
MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-/mnt/workspace/modelscope}"
QWEN25_MODEL_PATH="${QWEN25_MODEL_PATH:-$MODELSCOPE_CACHE/models/Qwen--Qwen2.5-7B-Instruct/snapshots/master}"
QWEN35_MODEL_PATH="${QWEN35_MODEL_PATH:-$MODELSCOPE_CACHE/models/Qwen--Qwen3.5-0.8B/snapshots/master}"
ADAPTER_PATH="${ADAPTER_PATH:-$ROOT_DIR/artifacts/checkpoints/qwen25-7b-customer-service-v5}"
RELEASE_REPO="${RELEASE_REPO:-SH1N15/nl2sql-digital-customer-service}"
RELEASE_TAG="${RELEASE_TAG:-v1.0.0}"
ADAPTER_ASSET="${ADAPTER_ASSET:-qwen25-7b-customer-service-v5-adapter.tar.gz}"
ENABLE_ANSWER_MODEL="${ENABLE_ANSWER_MODEL:-auto}"
export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$RUNTIME_DIR" "$ADAPTER_PATH"

require_command() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Required command not found: $1" >&2
    exit 2
  fi
}

ask_yes_no() {
  local prompt="$1"
  local reply
  if [[ "${AUTO_DOWNLOAD:-false}" == "true" ]]; then
    return 0
  fi
  if [[ ! -t 0 ]]; then
    echo "$prompt" >&2
    echo "No interactive terminal is available. Set AUTO_DOWNLOAD=true to approve downloads." >&2
    return 1
  fi
  read -r -p "$prompt [y/N] " reply
  [[ "$reply" =~ ^[Yy]([Ee][Ss])?$ ]]
}

wait_http() {
  local url="$1"
  local attempts="$2"
  local delay="$3"
  local log_path="$4"
  local i
  for ((i = 1; i <= attempts; i++)); do
    if curl -sf "$url" >/dev/null; then
      return 0
    fi
    sleep "$delay"
  done
  echo "Service did not become ready: $url" >&2
  [[ -f "$log_path" ]] && tail -n 100 "$log_path" >&2
  return 1
}

model_is_served() {
  local url="$1"
  local model_name="$2"
  curl -sf "$url" | python -c \
    'import json,sys; name=sys.argv[1]; data=json.load(sys.stdin); raise SystemExit(0 if any(x.get("id")==name for x in data.get("data", [])) else 1)' \
    "$model_name" >/dev/null 2>&1
}

download_modelscope_model() {
  local model_id="$1"
  local destination="$2"
  require_command python
  mkdir -p "$(dirname "$destination")"
  python - "$model_id" "$MODELSCOPE_CACHE" "$destination" <<'PY'
import os
import pathlib
import sys
from modelscope import snapshot_download

model_id, cache_dir, destination = sys.argv[1:]
path = pathlib.Path(snapshot_download(model_id, revision="master", cache_dir=cache_dir))
target = pathlib.Path(destination)
if path.resolve() != target.resolve():
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        os.symlink(path, target, target_is_directory=True)
print(path)
PY
}

download_adapter() {
  local archive="$RUNTIME_DIR/$ADAPTER_ASSET"
  local checksum="$archive.sha256"
  local base_url="https://github.com/$RELEASE_REPO/releases/download/$RELEASE_TAG"
  curl -fL "$base_url/$ADAPTER_ASSET" -o "$archive"
  if curl -fL "$base_url/$ADAPTER_ASSET.sha256" -o "$checksum"; then
    (cd "$RUNTIME_DIR" && sed -i 's/\r$//' "$(basename "$checksum")" && sha256sum -c "$(basename "$checksum")")
  else
    echo "Checksum asset was unavailable; refusing to extract the adapter." >&2
    return 1
  fi
  tar -xzf "$archive" -C "$ADAPTER_PATH"
}

require_command curl
require_command python
require_command vllm

for required in \
  "$ROOT_DIR/artifacts/data/competition.sqlite3" \
  "$ROOT_DIR/artifacts/data/schema_catalog.json" \
  "$ADAPTER_PATH/adapter_config.json"; do
  if [[ ! -f "$required" ]]; then
    echo "Required runtime file is missing: $required" >&2
    exit 2
  fi
done

if [[ ! -f "$ADAPTER_PATH/adapter_model.safetensors" ]]; then
  echo "The v5 adapter weight is not present in Git: $ADAPTER_PATH/adapter_model.safetensors"
  if ask_yes_no "Download the adapter release asset from $RELEASE_REPO/$RELEASE_TAG?"; then
    download_adapter
  else
    echo "The SQL model cannot start without the adapter weight." >&2
    exit 2
  fi
fi

if [[ ! -d "$QWEN25_MODEL_PATH" ]]; then
  echo "Qwen2.5 base model is missing: $QWEN25_MODEL_PATH"
  if ask_yes_no "Download Qwen/Qwen2.5-7B-Instruct from ModelScope?"; then
    download_modelscope_model "Qwen/Qwen2.5-7B-Instruct" "$QWEN25_MODEL_PATH"
  else
    echo "The SQL model cannot start without its base model." >&2
    exit 2
  fi
fi

if curl -sf http://127.0.0.1:8001/v1/models >/dev/null; then
  if ! model_is_served http://127.0.0.1:8001/v1/models Qwen2.5-7B-CustomerService-v5; then
    echo "Port 8001 is active but does not serve Qwen2.5-7B-CustomerService-v5." >&2
    exit 2
  fi
  echo "Reusing Qwen2.5 SQL service on port 8001."
else
  nohup env \
    MODELSCOPE_CACHE="$MODELSCOPE_CACHE" \
    MODEL_PATH="$QWEN25_MODEL_PATH" \
    LORA_PATH="$ADAPTER_PATH" \
    BASE_SERVED_MODEL_NAME=Qwen2.5-7B-Instruct-base \
    SERVED_MODEL_NAME=Qwen2.5-7B-CustomerService-v5 \
    MAX_LORA_RANK=32 \
    MAX_MODEL_LEN=4096 \
    MAX_NUM_SEQS=8 \
    MAX_NUM_BATCHED_TOKENS=8192 \
    GPU_MEMORY_UTILIZATION="${QWEN25_GPU_MEMORY_UTILIZATION:-0.78}" \
    PORT=8001 \
    bash "$ROOT_DIR/scripts/serve_qwen25_vllm.sh" \
    > "$RUNTIME_DIR/sql-vllm.log" 2>&1 &
  echo $! > "$RUNTIME_DIR/sql-vllm.pid"
  wait_http http://127.0.0.1:8001/v1/models 120 5 "$RUNTIME_DIR/sql-vllm.log"
  model_is_served http://127.0.0.1:8001/v1/models Qwen2.5-7B-CustomerService-v5
fi

answer_enabled=false
if [[ "$ENABLE_ANSWER_MODEL" != "false" ]]; then
  if [[ ! -d "$QWEN35_MODEL_PATH" ]]; then
    echo "Optional Qwen3.5 answer model is missing: $QWEN35_MODEL_PATH"
    if ask_yes_no "Download Qwen/Qwen3.5-0.8B from ModelScope?"; then
      download_modelscope_model "Qwen/Qwen3.5-0.8B" "$QWEN35_MODEL_PATH"
    elif [[ "$ENABLE_ANSWER_MODEL" == "true" ]]; then
      echo "ENABLE_ANSWER_MODEL=true requires the answer model." >&2
      exit 2
    else
      echo "Continuing with deterministic answers."
    fi
  fi

  if [[ -d "$QWEN35_MODEL_PATH" ]]; then
    if curl -sf http://127.0.0.1:8002/v1/models >/dev/null; then
      if ! model_is_served http://127.0.0.1:8002/v1/models Qwen3.5-0.8B-Answer; then
        echo "Port 8002 is active but does not serve Qwen3.5-0.8B-Answer." >&2
        exit 2
      fi
      echo "Reusing Qwen3.5 answer service on port 8002."
    else
      nohup env \
        MODELSCOPE_CACHE="$MODELSCOPE_CACHE" \
        MODEL_PATH="$QWEN35_MODEL_PATH" \
        SERVED_MODEL_NAME=Qwen3.5-0.8B-Answer \
        MAX_MODEL_LEN=1024 \
        MAX_NUM_SEQS=16 \
        MAX_NUM_BATCHED_TOKENS=2048 \
        GPU_MEMORY_UTILIZATION="${QWEN35_GPU_MEMORY_UTILIZATION:-0.12}" \
        PORT=8002 \
        bash "$ROOT_DIR/scripts/serve_qwen35_answer_vllm.sh" \
        > "$RUNTIME_DIR/answer-vllm.log" 2>&1 &
      echo $! > "$RUNTIME_DIR/answer-vllm.pid"
      wait_http http://127.0.0.1:8002/v1/models 120 5 "$RUNTIME_DIR/answer-vllm.log"
      model_is_served http://127.0.0.1:8002/v1/models Qwen3.5-0.8B-Answer
    fi
    answer_enabled=true
  fi
fi

if curl -sf http://127.0.0.1:8000/healthz >/dev/null; then
  echo "Reusing Web Agent on port 8000."
else
  nohup env \
    PYTHONPATH="$PYTHONPATH" \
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
    DATA_DIR="$ROOT_DIR/datasets/development" \
    ARTIFACTS_DIR="$ROOT_DIR/artifacts" \
    ANSWER_ENABLED="$answer_enabled" \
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
    > "$RUNTIME_DIR/web-agent.log" 2>&1 &
  echo $! > "$RUNTIME_DIR/web-agent.pid"
  wait_http http://127.0.0.1:8000/healthz 60 2 "$RUNTIME_DIR/web-agent.log"
fi

echo
echo "NL2SQL digital customer service is ready: http://127.0.0.1:8000/"
echo "Runtime logs: $RUNTIME_DIR"
echo "Answer model enabled: $answer_enabled"
