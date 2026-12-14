#!/usr/bin/env python3
"""Fetch a checksum-pinned Spider 1.0 rehost and create Agent Lightning splits."""
from __future__ import annotations
import os

import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("WORK_ROOT", str(Path(__file__).resolve().parents[2])))
DATA = ROOT / "shared/datasets/spider"
ARCHIVE = ROOT / "shared/datasets/spider_data.zip"
URL = "https://huggingface.co/datasets/HAL-9001/spider-databases/resolve/main/spider_data.zip"
SHA256 = "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"


def download() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    if ARCHIVE.exists() and hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == SHA256:
        return
    partial = ARCHIVE.with_suffix(".zip.part")
    offset = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(URL, headers={"Range": f"bytes={offset}-"} if offset else {})
    with urllib.request.urlopen(request, timeout=120) as response:
        if offset and response.status != 206:
            offset = 0
        with partial.open("ab" if offset else "wb") as out:
            shutil.copyfileobj(response, out, length=1024 * 1024)
    digest = hashlib.sha256(partial.read_bytes()).hexdigest()
    if digest != SHA256:
        raise ValueError(f"Spider archive checksum mismatch: {digest}")
    partial.replace(ARCHIVE)


def extract() -> None:
    with zipfile.ZipFile(ARCHIVE) as zf:
        for member in zf.infolist():
            source = Path(member.filename)
            parts = source.parts
            if not parts or parts[0] not in {"spider_data", "spider"}:
                continue
            relative = Path(*parts[1:])
            if not relative.parts or ".." in relative.parts:
                continue
            target = DATA / relative
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with zf.open(member) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
    if not (DATA / "database").is_dir():
        raise FileNotFoundError("Spider database directory missing")
    if not (DATA / "train_spider.json").is_file():
        raise FileNotFoundError("Spider train_spider.json missing")
    if not (DATA / "dev.json").is_file():
        raise FileNotFoundError("Spider dev.json missing")
    # Upstream selects test_database for validation. Spider's dev DBs are held out.
    test_database = DATA / "test_database"
    if not test_database.exists():
        test_database.symlink_to(DATA / "database", target_is_directory=True)


def convert() -> None:
    columns = ["db_id", "question", "query"]
    train = pd.read_json(DATA / "train_spider.json")[columns]
    dev = pd.read_json(DATA / "dev.json")[columns]
    train.to_parquet(DATA / "train_spider.parquet", index=False)
    dev.sample(n=100, random_state=42).to_parquet(DATA / "test_dev.parquet", index=False)
    dev.sample(n=500, random_state=0).to_parquet(DATA / "test_dev_500.parquet", index=False)
    print(f"Spider train={len(train)}, dev={len(dev)}, held_out=500")


if __name__ == "__main__":
    download()
    extract()
    convert()
