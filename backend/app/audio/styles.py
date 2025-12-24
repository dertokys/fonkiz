from __future__ import annotations

def get_style_dict(name: str | None) -> dict:
    n = (name or "classic").strip().lower()

    if n == "classic":
        return {
            "stretch_rate": 0.985,
            "pitch_steps": -2.0,
            "wow_depth_ms": 4.0,
            "wow_rate_hz": 0.30,
            "duck_amount": 0.45,
            "sub_level": 0.18,
            "sub_freq_hz": 55.0,
            "drive": 1.12,
            "lowpass_hz": 14000.0,
            "highpass_hz": 28.0,
            "target_lufs": -9.5,

            "gain_vocals_db": 0.0,
            "gain_drums_db": 1.5,
            "gain_bass_db": 2.0,
            "gain_other_db": -0.5,
        }

    if n == "aggressive":
        return {
            "stretch_rate": 0.98,
            "pitch_steps": -3.0,
            "wow_depth_ms": 5.0,
            "wow_rate_hz": 0.38,
            "duck_amount": 0.55,
            "sub_level": 0.24,
            "sub_freq_hz": 50.0,
            "drive": 1.30,
            "lowpass_hz": 13500.0,
            "highpass_hz": 30.0,
            "target_lufs": -8.7,

            "gain_vocals_db": -0.3,
            "gain_drums_db": 2.0,
            "gain_bass_db": 2.5,
            "gain_other_db": -1.0,
        }

    if n == "lofi":
        return {
            "stretch_rate": 0.99,
            "pitch_steps": -1.0,
            "wow_depth_ms": 8.0,
            "wow_rate_hz": 0.25,
            "duck_amount": 0.35,
            "sub_level": 0.14,
            "sub_freq_hz": 55.0,
            "drive": 1.06,
            "lowpass_hz": 10000.0,
            "highpass_hz": 35.0,
            "target_lufs": -10.5,

            "gain_vocals_db": 0.4,
            "gain_drums_db": 1.0,
            "gain_bass_db": 1.5,
            "gain_other_db": -0.7,
        }

    return get_style_dict("classic")