from __future__ import annotations


def _clamp(x: float, lo: float, hi: float) -> float:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


def stem_params_and_gain(style_params: dict, stem: str) -> tuple[dict, float]:
    p = dict(style_params)
    s = (stem or "").strip().lower()

    sr = float(p.get("stretch_rate", 1.0))
    p["stretch_rate"] = _clamp(sr, 0.97, 1.0)

    drive = float(p.get("drive", 1.0))
    wow_depth = float(p.get("wow_depth_ms", 0.0))
    wow_rate = float(p.get("wow_rate_hz", 0.0))
    lowpass = float(p.get("lowpass_hz", 16000.0))
    highpass = float(p.get("highpass_hz", 25.0))
    duck = float(p.get("duck_amount", 0.0))
    sub = float(p.get("sub_level", 0.0))

    gain_db = 0.0

    if s == "vocals":
        p["drive"] = _clamp(drive * 1.02, 1.0, 1.25)
        p["wow_depth_ms"] = _clamp(wow_depth * 0.35, 0.0, 4.0)
        p["wow_rate_hz"] = _clamp(wow_rate, 0.1, 0.6) if wow_rate > 0 else 0.0
        p["duck_amount"] = 0.0
        p["sub_level"] = 0.0
        p["lowpass_hz"] = max(lowpass, 16000.0)
        p["highpass_hz"] = max(highpass, 70.0)
        gain_db = 0.5

    elif s == "drums":
        p["drive"] = _clamp(drive * 1.30, 1.0, 1.60)
        p["wow_depth_ms"] = _clamp(wow_depth * 0.20, 0.0, 3.0)
        p["duck_amount"] = 0.0
        p["sub_level"] = 0.0
        p["lowpass_hz"] = max(lowpass, 14000.0)
        p["highpass_hz"] = max(highpass, 25.0)
        gain_db = 1.5

    elif s == "bass":
        p["drive"] = _clamp(drive * 1.12, 1.0, 1.45)
        p["wow_depth_ms"] = _clamp(wow_depth * 0.15, 0.0, 2.5)
        p["duck_amount"] = _clamp(duck * 0.70, 0.0, 0.60)
        p["sub_level"] = _clamp(max(sub, 0.22), 0.0, 0.40)
        p["lowpass_hz"] = min(lowpass, 12000.0)
        p["highpass_hz"] = max(highpass, 20.0)
        gain_db = 2.0

    elif s == "other":
        p["drive"] = _clamp(drive * 1.10, 1.0, 1.45)
        p["wow_depth_ms"] = _clamp(wow_depth * 0.40, 0.0, 6.0)
        p["duck_amount"] = _clamp(duck * 0.90, 0.0, 0.70)
        p["sub_level"] = _clamp(sub * 0.50, 0.0, 0.25)
        p["lowpass_hz"] = max(lowpass, 13000.0)
        p["highpass_hz"] = max(highpass, 30.0)
        gain_db = 0.0

    return p, float(gain_db)