#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_DIR="${RUNTIME_DIR:-$ROOT_DIR/artifacts/metrics/demo-runtime}"

stop_recorded_pid() {
  local name="$1"
  local pid_file="$2"
  local pid
  if [[ ! -f "$pid_file" ]]; then
    echo "$name: no recorded PID"
    return
  fi
  pid="$(tr -d '[:space:]' < "$pid_file")"
  if [[ ! "$pid" =~ ^[0-9]+$ ]]; then
    echo "$name: invalid PID file $pid_file" >&2
    return
  fi
  if kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid"
    echo "$name: sent TERM to PID $pid"
  else
    echo "$name: PID $pid is not running"
  fi
  rm -f "$pid_file"
}

stop_recorded_pid "Web Agent" "$RUNTIME_DIR/web-agent.pid"
stop_recorded_pid "Qwen3.5 answer service" "$RUNTIME_DIR/answer-vllm.pid"
stop_recorded_pid "Qwen2.5 SQL service" "$RUNTIME_DIR/sql-vllm.pid"

sleep 5
echo
echo "Remaining listeners on project ports:"
if command -v ss >/dev/null 2>&1; then
  ss -ltnp 2>/dev/null | grep -E ':8000|:8001|:8002' || true
else
  echo "ss is unavailable"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  echo
  nvidia-smi
fi
