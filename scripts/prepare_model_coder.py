#!/usr/bin/env python3
"""Fetch checksum-pinned Qwen2.5-Coder-1.5B-Instruct into the shared model directory."""
from __future__ import annotations
import os

import hashlib
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("WORK_ROOT", str(Path(__file__).resolve().parents[2])))
MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
REVISION = "2e1fd397ee46e1388853d2af2c993145b0f1098a"
DEST = ROOT / "shared/models/Qwen2.5-Coder-1.5B-Instruct"
BASE = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/"
FILES = [
    "config.json", "generation_config.json", "merges.txt",
    "model.safetensors", "tokenizer.json", "tokenizer_config.json", "vocab.json",
]
WEIGHT_SHA256 = "c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8"
WEIGHT_XET_HASH = "b6cf5fd6630a3eb466d3643e8e224d9a73f739047eeb4c9960800e530dfcbb3e"


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def fetch(name: str) -> dict:
    final = DEST / name
    if final.exists() and (name != "model.safetensors" or digest(final) == WEIGHT_SHA256):
        return {"sha256": digest(final), "bytes": final.stat().st_size}
    partial = DEST / (name + ".part")
    if partial.exists() and (name != "model.safetensors" or digest(partial) == WEIGHT_SHA256):
        partial.replace(final)
        return {"sha256": digest(final), "bytes": final.stat().st_size}
    for attempt in range(4):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"User-Agent": "Mozilla/5.0"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            request = urllib.request.Request(BASE + name + "?download=true", headers=headers)
            with urllib.request.urlopen(request, timeout=180) as response:
                append = offset > 0 and response.status == 206
                with partial.open("ab" if append else "wb") as out:
                    shutil.copyfileobj(response, out, length=4 * 1024 * 1024)
            actual = digest(partial)
            if name == "model.safetensors" and actual != WEIGHT_SHA256:
                raise ValueError(f"model checksum mismatch: {actual}")
            partial.replace(final)
            print(f"downloaded {name}: {final.stat().st_size} bytes, sha256 {actual}", flush=True)
            return {"sha256": actual, "bytes": final.stat().st_size}
        except Exception as exc:
            print(f"retry {name} attempt {attempt+1}: {exc}", flush=True)
            if attempt == 3:
                raise
            time.sleep(min(30, 2 ** attempt))
    raise AssertionError("unreachable")


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    files = {name: fetch(name) for name in FILES}
    (DEST / "download_manifest.json").write_text(
        json.dumps({"model": MODEL, "revision": REVISION, "weight_sha256": WEIGHT_SHA256, "weight_xet_hash": WEIGHT_XET_HASH,
                    "source": "huggingface.co", "files": files}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
