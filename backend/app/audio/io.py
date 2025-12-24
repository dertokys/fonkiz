from __future__ import annotations
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa

def load_audio(path: str | Path, sr: int) -> tuple[np.ndarray, int]:
    y, _sr = librosa.load(str(path), sr=sr, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y], axis=0)
    return y.astype(np.float32), sr

def save_audio(path: str | Path, y: np.ndarray, sr: int) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if y.ndim == 2 and y.shape[0] == 2:
        data = y.T
    else:
        data = y
    sf.write(str(p), data, sr, subtype="PCM_16")

def to_mono(y: np.ndarray) -> np.ndarray:
    if y.ndim == 1:
        return y
    if y.shape[0] == 1:
        return y[0]
    return 0.5 * (y[0] + y[1])

def to_stereo(y: np.ndarray) -> np.ndarray:
    if y.ndim == 2 and y.shape[0] == 2:
        return y
    if y.ndim == 1:
        return np.stack([y, y], axis=0)
    if y.shape[0] == 1:
        return np.vstack([y, y])
    return y[:2]