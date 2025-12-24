from __future__ import annotations
import numpy as np

PARAM_KEYS = [
    "stretch_rate",
    "pitch_steps",
    "drive",
    "duck_amount",
    "sub_level",
    "lowpass_hz",
    "highpass_hz",
    "wow_depth_ms",
    "wow_rate_hz",
]

RANGES = {
    "stretch_rate": (0.85, 1.02),
    "pitch_steps": (-6.0, 1.0),
    "drive": (1.0, 1.8),
    "duck_amount": (0.0, 0.8),
    "sub_level": (0.0, 0.4),
    "lowpass_hz": (7000.0, 16000.0),
    "highpass_hz": (18.0, 80.0),
    "wow_depth_ms": (0.0, 14.0),
    "wow_rate_hz": (0.1, 0.8),
}

def clip_params(p: dict) -> dict:
    out = dict(p)
    for k in PARAM_KEYS:
        lo, hi = RANGES[k]
        if k in out:
            out[k] = float(np.clip(float(out[k]), lo, hi))
    return out