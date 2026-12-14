#!/usr/bin/env bash
set -euo pipefail
export WORK_ROOT="${WORK_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export SQL_ROOT="${SQL_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
export XDG_CACHE_HOME="$WORK_ROOT/shared/cache"
export HF_HOME="$WORK_ROOT/shared/cache/huggingface"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_CACHE="$HF_HOME/hub"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
export TORCH_HOME="$WORK_ROOT/shared/cache/torch"
export PIP_CACHE_DIR="$WORK_ROOT/shared/cache/pip"
export UV_CACHE_DIR="$WORK_ROOT/shared/cache/uv"
export TMPDIR="$WORK_ROOT/shared/tmp"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"
export RAY_TMPDIR="$WORK_ROOT/shared/tmp/ray"
export WANDB_DIR="$WORK_ROOT/shared/cache/wandb"
export WANDB_MODE=offline
export TRITON_CACHE_DIR="$WORK_ROOT/shared/cache/triton"
export VLLM_CACHE_ROOT="$WORK_ROOT/shared/cache/vllm"
export TORCHINDUCTOR_CACHE_DIR="$WORK_ROOT/shared/cache/torchinductor"
export MPLCONFIGDIR="$WORK_ROOT/shared/cache/matplotlib"
export PYTHONNOUSERSITE=1
export VERL_SPIDER_DATA_DIR="$WORK_ROOT/shared/datasets/spider"
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$HUGGINGFACE_HUB_CACHE" "$TRANSFORMERS_CACHE" "$TORCH_HOME" "$PIP_CACHE_DIR" "$UV_CACHE_DIR" "$TMPDIR" "$RAY_TMPDIR" "$WANDB_DIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" "$MPLCONFIGDIR" "$VERL_SPIDER_DATA_DIR"
export PYTHONPATH="$SQL_ROOT/src:$SQL_ROOT/vendor/agent-lightning/examples/spider:${PYTHONPATH:-}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_V1=1
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"

# Project-local GCC for Triton helper compilation.
if [ -x "$WORK_ROOT/shared/tools/bin/gcc" ]; then
  export CC="${CC:-$WORK_ROOT/shared/tools/bin/gcc}"
else
  export CC="${CC:-gcc}"
fi
