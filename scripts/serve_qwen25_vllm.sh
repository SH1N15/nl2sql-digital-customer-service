#!/usr/bin/env bash
set -euo pipefail

# This service deliberately uses a bounded 4K context on one A10.  Qwen2.5
# supports much longer contexts, but reserving most VRAM for a rarely-needed
# context window would reduce KV-cache capacity and concurrent customer chats.
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
MODEL_PATH="${MODEL_PATH:-$MODEL_ID}"
MODEL_REVISION="${MODEL_REVISION:-master}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen2.5-7B-CustomerService}"
BASE_SERVED_MODEL_NAME="${BASE_SERVED_MODEL_NAME:-Qwen2.5-7B-Instruct-base}"
LORA_PATH="${LORA_PATH:-}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_LORA_RANK="${MAX_LORA_RANK:-16}"

if [[ -z "$LORA_PATH" ]]; then
  echo "LORA_PATH must point to the reviewed QLoRA adapter" >&2
  exit 2
fi
if [[ ! -d "$LORA_PATH" ]]; then
  echo "LORA_PATH does not exist: $LORA_PATH" >&2
  exit 2
fi

revision_args=()
if [[ "$MODEL_PATH" == "$MODEL_ID" ]]; then
  revision_args=(--revision "$MODEL_REVISION")
fi

exec vllm serve "$MODEL_PATH" \
  "${revision_args[@]}" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --tensor-parallel-size 1 \
  --dtype bfloat16 \
  --generation-config vllm \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --enable-prefix-caching \
  --enable-lora \
  --max-lora-rank "$MAX_LORA_RANK" \
  --served-model-name "$BASE_SERVED_MODEL_NAME" \
  --lora-modules "$SERVED_MODEL_NAME=$LORA_PATH"
