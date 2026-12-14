#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
wheel_dir="$WORK_ROOT/shared/cache/wheels"
wheel="$wheel_dir/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"
mkdir -p "$wheel_dir"
"$SQL_ROOT/.venv/bin/python" - "$wheel" <<'PY'
import hashlib
import os
import pathlib
import requests
import sys
wheel=pathlib.Path(sys.argv[1])
want='3d41b2fc55753faa7f45d6568ea73a96b96afb48b82994ab9b49bcbcb6c87588'
url='https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl'
if wheel.exists():
    h=hashlib.sha256(wheel.read_bytes()).hexdigest()
    if h==want:
        print(f'Already verified: {wheel}',flush=True)
        sys.exit(0)
    raise SystemExit(f'Existing wheel hash mismatch: {h}')
partial=wheel.with_suffix('.partial')
h=hashlib.sha256()
with requests.get(url,stream=True,timeout=(30,60)) as r:
    r.raise_for_status()
    with partial.open('wb') as f:
        for chunk in r.iter_content(chunk_size=4*1024*1024):
            if chunk:
                f.write(chunk)
                h.update(chunk)
                print(f'Downloaded {f.tell()} bytes',flush=True)
if h.hexdigest()!=want:
    raise SystemExit(f'Wheel hash mismatch: {h.hexdigest()}')
os.replace(partial,wheel)
print(f'Verified SHA256 {want}',flush=True)
PY
"$SQL_ROOT/.venv/bin/uv" pip install --python "$SQL_ROOT/.venv/bin/python" --no-deps "$wheel"
"$SQL_ROOT/.venv/bin/python" -c 'import flash_attn; from flash_attn.bert_padding import unpad_input; print(flash_attn.__version__)'
