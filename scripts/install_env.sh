#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
SQL="$SQL_ROOT"
if [ ! -x "$SQL/.venv/bin/python" ]; then
  python -m venv "$SQL/.venv"
fi
if [ ! -x "$SQL/.venv/bin/uv" ]; then
  "$SQL/.venv/bin/python" -m pip install --upgrade pip uv
fi
export UV_HTTP_TIMEOUT=300
export UV_CONCURRENT_DOWNLOADS=4
"$SQL/.venv/bin/uv" pip install --python "$SQL/.venv/bin/python" \
  -r "$SQL/requirements-core.txt" \
  -e "$SQL/vendor/agent-lightning"

bash "$SQL/scripts/install_flash_attn.sh"
