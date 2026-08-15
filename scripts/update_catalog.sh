#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_DIR="${RUNTIME_DIR:-$ROOT_DIR/artifacts/metrics/demo-runtime}"
export PYTHONPATH="$ROOT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

usage() {
  echo "Usage: bash scripts/update_catalog.sh <data.csv|data.xlsx> <manifest.json> [--replace] [--yes]" >&2
}

if [[ $# -lt 2 ]]; then
  usage
  exit 2
fi

input_path="$1"
manifest_path="$2"
shift 2
replace=false
assume_yes=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --replace) replace=true ;;
    --yes) assume_yes=true ;;
    *) usage; echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

if [[ ! -f "$input_path" ]]; then
  echo "Catalog input does not exist: $input_path" >&2
  exit 2
fi
if [[ ! -f "$manifest_path" ]]; then
  echo "Catalog manifest does not exist: $manifest_path" >&2
  exit 2
fi

mkdir -p "$RUNTIME_DIR"
timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
dry_report="$RUNTIME_DIR/catalog-update-$timestamp-dry-run.json"
commit_report="$RUNTIME_DIR/catalog-update-$timestamp-commit.json"
replace_args=()
[[ "$replace" == "true" ]] && replace_args+=(--replace)

cd "$ROOT_DIR"
python -m nl2sql.cli catalog-update \
  --input-path "$input_path" \
  --config-path "$manifest_path" \
  --artifacts-dir "$ROOT_DIR/artifacts" \
  --dry-run \
  --report-output "$dry_report" \
  "${replace_args[@]}"

echo
echo "Dry-run report: $dry_report"
python -m json.tool "$dry_report"

if [[ "$assume_yes" != "true" ]]; then
  if [[ ! -t 0 ]]; then
    echo "Confirmation is required. Re-run with --yes in a non-interactive shell." >&2
    exit 2
  fi
  read -r -p "Commit this catalog update? [y/N] " reply
  if [[ ! "$reply" =~ ^[Yy]([Ee][Ss])?$ ]]; then
    echo "Catalog update cancelled."
    exit 0
  fi
fi

web_was_running=false
web_pid_file="$RUNTIME_DIR/web-agent.pid"
web_is_responding=false
if curl -sf http://127.0.0.1:8000/healthz >/dev/null; then
  web_is_responding=true
fi
if [[ -f "$web_pid_file" ]]; then
  web_pid="$(tr -d '[:space:]' < "$web_pid_file")"
  if [[ "$web_pid" =~ ^[0-9]+$ ]] && kill -0 "$web_pid" 2>/dev/null; then
    web_was_running=true
    kill -TERM "$web_pid"
    rm -f "$web_pid_file"
    for _ in $(seq 1 30); do
      kill -0 "$web_pid" 2>/dev/null || break
      sleep 1
    done
  fi
fi

if [[ "$web_is_responding" == "true" && "$web_was_running" != "true" ]]; then
  echo "Web Agent is running but has no valid PID recorded by this project." >&2
  echo "Stop that process manually, then rerun the catalog update." >&2
  exit 2
fi

if ! python -m nl2sql.cli catalog-update \
  --input-path "$input_path" \
  --config-path "$manifest_path" \
  --artifacts-dir "$ROOT_DIR/artifacts" \
  --report-output "$commit_report" \
  "${replace_args[@]}"; then
  echo "Catalog commit failed. Existing catalog recovery remains available on the next startup." >&2
  if [[ "$web_was_running" == "true" ]]; then
    bash "$ROOT_DIR/scripts/start_demo.sh"
  fi
  exit 1
fi

echo
echo "Committed report: $commit_report"
python -m json.tool "$commit_report"
echo "Restarting the Web Agent; existing model services will be reused."
bash "$ROOT_DIR/scripts/start_demo.sh"
