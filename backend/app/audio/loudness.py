from __future__ import annotations
import numpy as np
import pyloudnorm as pyln

def normalize_to_lufs(y_stereo: np.ndarray, sr: int, target_lufs: float) -> np.ndarray:
    if y_stereo.ndim != 2 or y_stereo.shape[0] != 2:
        raise ValueError(f"Expected stereo (2, n), got {y_stereo.shape}")

    x = y_stereo.T.astype(np.float32)
    meter = pyln.Meter(sr)
    lufs = float(meter.integrated_loudness(x))
    gain_db = float(target_lufs - lufs)
    gain = float(10.0 ** (gain_db / 20.0))
    y = (y_stereo * gain).astype(np.float32)

    peak = float(np.max(np.abs(y)))
    if peak > 0.999:
        y = (y * (0.999 / peak)).astype(np.float32)

    return y