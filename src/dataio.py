"""Боловсруулсан өгөгдлийг унших туслах функцууд."""
from __future__ import annotations

import json

from src import config as C


def load_chains() -> list[dict]:
    """data/processed/chains.jsonl-ийг уншина."""
    path = C.PROCESSED / "chains.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} алга. Эхлээд src.labels-г ажиллуул.")
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_split() -> dict:
    """data/processed/split.json-ийг уншина."""
    path = C.PROCESSED / "split.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} алга. Эхлээд src.split-г ажиллуул.")
    return json.loads(path.read_text())


def split_chains() -> dict[str, list[dict]]:
    """{'train': [...], 'val': [...], 'test': [...]} гинжний бүртгэлүүд."""
    chains = {ch["id"]: ch for ch in load_chains()}
    split = load_split()["split"]
    return {name: [chains[i] for i in ids if i in chains] for name, ids in split.items()}
