from __future__ import annotations
from pathlib import Path
from typing import Any

import numpy as np

from app.audio.io import load_audio

def load_stem(path: str | Path, sr: int) -> np.ndarray:
    y, _ = load_audio(path, sr=sr)
    if y.ndim == 1:
        y = np.stack([y, y], axis=0)
    if y.shape[0] != 2:
        raise ValueError(f"Expected stereo stem, got shape {y.shape}")
    return y.astype(np.float32)

def align_stems(stems: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    max_len = 0
    for y in stems.values():
        max_len = max(max_len, int(y.shape[1]))
    out: dict[str, np.ndarray] = {}
    for k, y in stems.items():
        n = int(y.shape[1])
        if n == max_len:
            out[k] = y
        elif n < max_len:
            pad = np.zeros((2, max_len - n), dtype=np.float32)
            out[k] = np.concatenate([y, pad], axis=1)
        else:
            out[k] = y[:, :max_len]
    return out

def apply_gain_db(y: np.ndarray, gain_db: float) -> np.ndarray:
    g = float(10.0 ** (gain_db / 20.0))
    return (y * g).astype(np.float32)

def mix(stems: dict[str, np.ndarray], gains_db: dict[str, float]) -> np.ndarray:
    keys = list(stems.keys())
    if not keys:
        raise ValueError("No stems to mix")
    y_sum = np.zeros_like(stems[keys[0]], dtype=np.float32)
    for k, y in stems.items():
        gdb = float(gains_db.get(k, 0.0))
        y_sum = y_sum + apply_gain_db(y, gdb)
    return y_sum.astype(np.float32)