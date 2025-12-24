from __future__ import annotations

from pathlib import Path
from .config import settings, BACKEND_DIR


def _resolve_path(p: str) -> Path:
    pp = Path(p)
    if not pp.is_absolute():
        pp = (BACKEND_DIR / pp).resolve()
    return pp


DATA_DIR = _resolve_path(settings.FONKIZ_DATA_DIR)
CACHE_DIR = _resolve_path(settings.FONKIZ_CACHE_DIR)
IN_DIR = DATA_DIR / "in"
OUT_DIR = DATA_DIR / "out"

TRAIN_DIR = _resolve_path(settings.FONKIZ_TRAIN_DIR)
TRAIN_PAIRS_DIR = TRAIN_DIR / "pairs"
TRAIN_CKPT_DIR = TRAIN_DIR / "checkpoints"


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    IN_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    TRAIN_PAIRS_DIR.mkdir(parents=True, exist_ok=True)
    TRAIN_CKPT_DIR.mkdir(parents=True, exist_ok=True)