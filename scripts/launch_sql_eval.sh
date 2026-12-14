#!/usr/bin/env bash
set -euo pipefail
variant="${1:?variant r0|r1|r2 required}"
turns="${2:?maximum turns 1|2|3|4 required}"
case "$variant" in r0|r1|r2) ;; *) exit 2;; esac
case "$turns" in 1|2|3|4) ;; *) exit 2;; esac
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
# Local training uses the in-process model proxy only.
unset OPENAI_API_KEY OPENAI_API_BASE LANGCHAIN_API_KEY LANGSMITH_API_KEY WANDB_API_KEY
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES="${SQL_GPU_IDS:-0,1,2}"
export MASTER_PORT="$((29510 + turns))"
export RAY_TMPDIR="$WORK_ROOT/shared/tmp/ray/sql_eval_$turns"
storage_tmp="$WORK_ROOT/shared/tmp/sql_eval_$turns"
mkdir -p "$RAY_TMPDIR" "$storage_tmp"
export TMPDIR="/tmp/alse$turns"
if [ -L "$TMPDIR" ]; then
  [ "$(readlink -f "$TMPDIR")" = "$storage_tmp" ] || exit 1
elif [ -e "$TMPDIR" ]; then
  exit 1
else
  ln -s "$storage_tmp" "$TMPDIR"
fi
export TMP="$TMPDIR" TEMP="$TMPDIR"
export RAY_SOCKET_TEMP_DIR="/tmp/arle$turns"
if [ -L "$RAY_SOCKET_TEMP_DIR" ]; then
  [ "$(readlink -f "$RAY_SOCKET_TEMP_DIR")" = "$RAY_TMPDIR" ] || exit 1
elif [ -e "$RAY_SOCKET_TEMP_DIR" ]; then
  exit 1
else
  ln -s "$RAY_TMPDIR" "$RAY_SOCKET_TEMP_DIR"
fi
name="sql_${variant}_max_turns_${turns}_eval"
log_dir="$SQL_ROOT/logs/$name"
if [ -e "$log_dir/eval.log" ]; then
  echo "Existing evaluation detected. Use a fresh workspace." >&2
  exit 1
fi
mkdir -p "$log_dir"
exec "$SQL_ROOT/.venv/bin/python" -u "$SQL_ROOT/scripts/run_sql_eval.py" "$variant" "$turns" > "$log_dir/eval.log" 2>&1
