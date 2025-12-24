from __future__ import annotations
import numpy as np

def slice_samples(y: np.ndarray, start_s: float, end_s: float, sr: int) -> np.ndarray:
    a = int(max(0.0, start_s) * sr)
    b = int(max(0.0, end_s) * sr)
    a = min(a, y.shape[1])
    b = min(max(b, a), y.shape[1])
    return y[:, a:b].copy()

def apply_fade(y: np.ndarray, sr: int, fade_ms: float = 15.0) -> np.ndarray:
    n = y.shape[1]
    f = int((fade_ms / 1000.0) * sr)
    if f <= 1 or n <= 2:
        return y
    f = min(f, n // 2)
    w_in = np.linspace(0.0, 1.0, f, dtype=np.float32)
    w_out = np.linspace(1.0, 0.0, f, dtype=np.float32)
    y[:, :f] *= w_in[None, :]
    y[:, -f:] *= w_out[None, :]
    return y

def crossfade_concat(chunks: list[np.ndarray], sr: int, xfade_ms: float = 20.0) -> np.ndarray:
    if not chunks:
        return np.zeros((2, 0), dtype=np.float32)
    xfade = int((xfade_ms / 1000.0) * sr)
    out = chunks[0].astype(np.float32)
    for nxt in chunks[1:]:
        nxt = nxt.astype(np.float32)
        if out.shape[1] == 0:
            out = nxt
            continue
        if nxt.shape[1] == 0:
            continue
        f = min(xfade, out.shape[1], nxt.shape[1])
        if f <= 1:
            out = np.concatenate([out, nxt], axis=1)
            continue
        a = out[:, :-f]
        b1 = out[:, -f:]
        b2 = nxt[:, :f]
        w = np.linspace(0.0, 1.0, f, dtype=np.float32)[None, :]
        mid = b1 * (1.0 - w) + b2 * w
        out = np.concatenate([a, mid, nxt[:, f:]], axis=1)
    return out