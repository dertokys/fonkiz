from __future__ import annotations
import math
from typing import Any

import numpy as np


def _rms(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float32)
    return float(math.sqrt(float(np.mean(x * x)) + 1e-12))


def rms_dbfs_stereo(y_stereo: np.ndarray) -> float:
    y = np.asarray(y_stereo, dtype=np.float32)
    if y.ndim != 2 or y.shape[0] != 2:
        raise ValueError(f"Expected stereo (2,n), got {y.shape}")
    mono = 0.5 * (y[0] + y[1])
    r = _rms(mono)
    return float(20.0 * math.log10(max(1e-12, r)))


def _get_style_offset_db(style_params: dict, stem: str) -> float:
    s = (stem or "").strip().lower()
    key_map = {
        "vocals": "gain_vocals_db",
        "drums": "gain_drums_db",
        "bass": "gain_bass_db",
        "other": "gain_other_db",
    }
    k = key_map.get(s, "")
    if k and k in style_params:
        try:
            return float(style_params[k])
        except Exception:
            return 0.0
    return 0.0


def compute_mix_gains_db(
    stems_in: dict[str, np.ndarray],
    stems_out: dict[str, np.ndarray],
    style_params: dict,
) -> tuple[dict[str, float], dict[str, Any]]:
    gains: dict[str, float] = {}
    info: dict[str, Any] = {}

    keys = sorted(set(stems_in.keys()) & set(stems_out.keys()))
    if not keys:
        return {}, {}

    for k in keys:
        rin = rms_dbfs_stereo(stems_in[k])
        rout = rms_dbfs_stereo(stems_out[k])
        corr = float(rin - rout)
        off = float(_get_style_offset_db(style_params, k))
        g = float(corr + off)

        if g < -18.0:
            g = -18.0
        if g > 18.0:
            g = 18.0

        gains[k] = g
        info[k] = {
            "rms_in_dbfs": float(rin),
            "rms_out_dbfs": float(rout),
            "corr_db": float(corr),
            "style_offset_db": float(off),
            "gain_db_used": float(g),
        }

    return gains, info