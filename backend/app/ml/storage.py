from __future__ import annotations
from pathlib import Path
import json
import uuid

def new_pair_id() -> str:
    return uuid.uuid4().hex

def pair_dir(train_pairs_dir: str | Path, pair_id: str) -> Path:
    return Path(train_pairs_dir) / pair_id

def write_json(path: str | Path, obj: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))

def list_pairs(train_pairs_dir: str | Path) -> list[str]:
    root = Path(train_pairs_dir)
    if not root.exists():
        return []
    return sorted([p.name for p in root.iterdir() if p.is_dir()])