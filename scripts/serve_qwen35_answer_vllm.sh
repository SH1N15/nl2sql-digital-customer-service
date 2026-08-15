#!/usr/bin/env bash
set -euo pipefail

# Keep this engine deliberately small so it can coexist with the NL2SQL engine
# on one A10. The main Qwen2.5 engine must reduce its own utilization first.
MODEL_PATH="${MODEL_PATH:-/mnt/workspace/modelscope/models/Qwen--Qwen3.5-0.8B/snapshots/master}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen3.5-0.8B-Answer}"
PORT="${PORT:-8002}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1024}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-2048}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.12}"
ALLOW_MULTIMODAL_FALLBACK="${ALLOW_MULTIMODAL_FALLBACK:-false}"

if [[ ! -d "$MODEL_PATH" ]]; then
  echo "ModelScope snapshot does not exist: $MODEL_PATH" >&2
  echo "Download Qwen/Qwen3.5-0.8B with ModelScope before starting this service." >&2
  exit 2
fi

text_only_args=()
if vllm serve --help 2>&1 | grep -q -- "--language-model-only"; then
  text_only_args+=(--language-model-only)
elif [[ "$ALLOW_MULTIMODAL_FALLBACK" == "true" ]]; then
  echo "WARNING: vLLM lacks --language-model-only; starting Qwen3.5 with multimodal profiling." >&2
  echo "This fallback is for compatibility testing only; measure VRAM and latency before deployment." >&2
else
  echo "This vLLM build does not expose --language-model-only." >&2
  echo "Set ALLOW_MULTIMODAL_FALLBACK=true only for a compatibility test." >&2
  exit 2
fi

exec vllm serve "$MODEL_PATH" \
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
  "${text_only_args[@]}" \
  --served-model-name "$SERVED_MODEL_NAME"
