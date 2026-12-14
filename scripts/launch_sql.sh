#!/usr/bin/env bash
set -euo pipefail
variant="${1:?usage: launch_sql.sh r0|r1|r2 [--smoke]}"
shift
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
# Local training uses the in-process model proxy only.
unset OPENAI_API_KEY OPENAI_API_BASE LANGCHAIN_API_KEY LANGSMITH_API_KEY WANDB_API_KEY
export LANGSMITH_TRACING=false LANGCHAIN_TRACING_V2=false
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
case "$variant" in
  r0) default_gpus=0,1,2; export MASTER_PORT=29500; run=sql_r0_official ;;
  r1) default_gpus=0,1,2; export MASTER_PORT=29501; run=sql_r1_executable ;;
  r2) default_gpus=0,1,2; export MASTER_PORT=29502; run=sql_r2_efficiency ;;
  *) echo "unknown variant: $variant" >&2; exit 2 ;;
esac
# Match the recorded R1 allocation unless explicitly overridden.
if [ "$variant" = "r1" ]; then
  export SQL_VLLM_KV_CACHE_BYTES="${SQL_VLLM_KV_CACHE_BYTES:-536870912}"
fi
export CUDA_VISIBLE_DEVICES="${SQL_GPU_IDS:-$default_gpus}"
export RAY_TMPDIR="$WORK_ROOT/shared/tmp/ray/sql_$variant"
storage_tmp="$WORK_ROOT/shared/tmp/sql_$variant"
mkdir -p "$RAY_TMPDIR" "$storage_tmp"
# vLLM creates IPC sockets through Python tempfile and needs the same short-path alias.
export TMPDIR="/tmp/als$variant"
if [ -L "$TMPDIR" ]; then
  [ "$(readlink -f "$TMPDIR")" = "$storage_tmp" ] || { echo "Temp alias points elsewhere" >&2; exit 1; }
elif [ -e "$TMPDIR" ]; then
  echo "Temp alias already exists and is not a symlink" >&2; exit 1
else
  ln -s "$storage_tmp" "$TMPDIR"
fi
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
# Linux Unix sockets have a 107-byte path limit. The link is only a path alias;
# all Ray files physically reside beneath WORK_ROOT/shared/tmp/ray.
export RAY_SOCKET_TEMP_DIR="/tmp/arl$variant"
if [ -L "$RAY_SOCKET_TEMP_DIR" ]; then
  [ "$(readlink -f "$RAY_SOCKET_TEMP_DIR")" = "$RAY_TMPDIR" ] || { echo "Ray socket alias points elsewhere" >&2; exit 1; }
elif [ -e "$RAY_SOCKET_TEMP_DIR" ]; then
  echo "Ray socket alias already exists and is not a symlink" >&2; exit 1
else
  ln -s "$RAY_TMPDIR" "$RAY_SOCKET_TEMP_DIR"
fi
if [ "${1:-}" = "--smoke" ]; then run="${run}_smoke"; fi
log_dir="$SQL_ROOT/logs/$run"
if [ -e "$log_dir/train.log" ] || [ -e "$log_dir/trajectories.jsonl" ] || [ -d "$SQL_ROOT/checkpoints/$run" ]; then
  echo "Existing run detected. Use a fresh workspace to avoid mixing results." >&2
  exit 1
fi
mkdir -p "$log_dir"
exec "$SQL_ROOT/.venv/bin/python" -u "$SQL_ROOT/scripts/run_sql.py" "$variant" "$@" > "$log_dir/train.log" 2>&1
