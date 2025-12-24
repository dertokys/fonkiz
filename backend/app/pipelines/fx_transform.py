from __future__ import annotations

from pathlib import Path
import time
import uuid
import subprocess
from typing import Any

import numpy as np
import librosa

from app.core.config import settings
from app.core.paths import OUT_DIR, CACHE_DIR
from app.audio.io import load_audio, save_audio
from app.audio.loudness import normalize_to_lufs


def _ffmpeg_decode_to_wav(src: str | Path, dst_wav: str | Path, sr: int) -> None:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-nostdin",
        "-i",
        str(src),
        "-ac",
        "2",
        "-ar",
        str(sr),
        "-c:a",
        "pcm_s16le",
        str(dst_wav),
    ]
    subprocess.run(cmd, check=True)


def _ensure_stereo(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    if y.ndim == 1:
        y = np.stack([y, y], axis=0)
    if y.ndim == 2 and y.shape[0] != 2 and y.shape[1] == 2:
        y = y.T
    if y.ndim != 2 or y.shape[0] != 2:
        raise ValueError(f"Expected stereo (2,n), got {y.shape}")
    return y.astype(np.float32)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _soft_clip(y: np.ndarray, drive: float = 1.0) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    g = float(max(0.05, drive))
    return np.tanh(y * g).astype(np.float32)


def _peak_normalize(y: np.ndarray, peak: float = 0.98) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    m = float(np.max(np.abs(y)) + 1e-9)
    return (y * (float(peak) / m)).astype(np.float32)


def fx_speed(y: np.ndarray, *, rate: float) -> np.ndarray:
    y = _ensure_stereo(y)
    r = float(rate)
    if not (r > 0.0) or abs(r - 1.0) < 1e-6:
        return y
    out_l = librosa.effects.time_stretch(y[0], rate=r).astype(np.float32)
    out_r = librosa.effects.time_stretch(y[1], rate=r).astype(np.float32)
    m = min(out_l.shape[0], out_r.shape[0])
    return np.stack([out_l[:m], out_r[:m]], axis=0).astype(np.float32)


def fx_pitch(y: np.ndarray, *, sr: int, steps: float) -> np.ndarray:
    y = _ensure_stereo(y)
    s = float(steps)
    if abs(s) < 1e-6:
        return y
    out_l = librosa.effects.pitch_shift(y[0], sr=sr, n_steps=s).astype(np.float32)
    out_r = librosa.effects.pitch_shift(y[1], sr=sr, n_steps=s).astype(np.float32)
    m = min(out_l.shape[0], out_r.shape[0])
    return np.stack([out_l[:m], out_r[:m]], axis=0).astype(np.float32)


def fx_eq_fft(y: np.ndarray, *, sr: int, lowpass_hz: float | None, highpass_hz: float | None) -> np.ndarray:
    y = _ensure_stereo(y)
    n = int(y.shape[1])

    Y = np.fft.rfft(y, axis=1)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr)).astype(np.float32)

    mask = np.ones_like(freqs, dtype=np.float32)
    if highpass_hz is not None and float(highpass_hz) > 0:
        mask *= (freqs >= float(highpass_hz)).astype(np.float32)
    if lowpass_hz is not None and float(lowpass_hz) > 0:
        mask *= (freqs <= float(lowpass_hz)).astype(np.float32)

    Y = Y * mask[None, :].astype(Y.dtype)
    out = np.fft.irfft(Y, n=n, axis=1).astype(np.float32)
    return out


def fx_widen(y: np.ndarray, *, amount: float) -> np.ndarray:
    y = _ensure_stereo(y)
    a = float(np.clip(amount, 0.0, 1.0))
    if a <= 1e-6:
        return y
    L, R = y[0], y[1]
    mid = 0.5 * (L + R)
    side = 0.5 * (L - R)
    side = side * (1.0 + 1.6 * a)
    outL = mid + side
    outR = mid - side
    return np.stack([outL, outR], axis=0).astype(np.float32)


def fx_wow(y: np.ndarray, *, sr: int, depth_ms: float, rate_hz: float) -> np.ndarray:
    y = _ensure_stereo(y)
    depth_ms = float(depth_ms)
    rate_hz = float(rate_hz)
    if depth_ms <= 0.0 or rate_hz <= 0.0:
        return y

    n = int(y.shape[1])
    t = np.arange(n, dtype=np.float32) / float(sr)
    depth = (depth_ms / 1000.0) * float(sr)

    delay = (np.sin(2.0 * np.pi * rate_hz * t) * depth).astype(np.float32)
    idx = np.arange(n, dtype=np.float32) + delay
    idx = np.clip(idx, 0, n - 1)

    i0 = np.floor(idx).astype(np.int64)
    i1 = np.clip(i0 + 1, 0, n - 1)
    frac = (idx - i0).astype(np.float32)

    out = np.zeros_like(y, dtype=np.float32)
    for ch in range(2):
        out[ch] = (1.0 - frac) * y[ch, i0] + frac * y[ch, i1]
    return out.astype(np.float32)


def _smooth_noise(noise: np.ndarray, win: int) -> np.ndarray:
    win = int(max(1, win))
    if win == 1:
        return noise
    k = np.ones((win,), dtype=np.float32) / float(win)
    return np.convolve(noise, k, mode="same").astype(np.float32)


def _make_stereo_ir(sr: int, *, decay_s: float, predelay_ms: float, tone: float, seed: int) -> np.ndarray:
    rng = np.random.RandomState(int(seed))

    decay_s = float(np.clip(decay_s, 0.25, 6.0))
    predelay_ms = float(np.clip(predelay_ms, 0.0, 120.0))
    tone = float(np.clip(tone, 0.0, 1.0))

    pre = int(round((predelay_ms / 1000.0) * sr))
    ir_len = max(256, int(round(decay_s * sr)))

    t = (np.arange(ir_len, dtype=np.float32) / float(sr)).astype(np.float32)
    env = np.exp(-t / max(1e-6, decay_s)).astype(np.float32)

    smooth_win = int(round(np.interp(tone, [0.0, 1.0], [220, 40])))
    base = rng.randn(ir_len).astype(np.float32)
    base = _smooth_noise(base, smooth_win)
    tail = (base * env).astype(np.float32)

    early = np.zeros((ir_len,), dtype=np.float32)
    taps = [(9, 0.45), (17, 0.32), (27, 0.22), (43, 0.16), (66, 0.10)]
    for ms, a in taps:
        idx = int(round((ms / 1000.0) * sr))
        if 0 <= idx < ir_len:
            early[idx] += float(a)

    ir = (early + 0.55 * tail).astype(np.float32)
    ir = ir / (np.max(np.abs(ir)) + 1e-9)

    if pre > 0:
        ir = np.concatenate([np.zeros((pre,), dtype=np.float32), ir], axis=0)

    return ir.astype(np.float32)


def _convolve_fft_stereo(y: np.ndarray, irL: np.ndarray, irR: np.ndarray) -> np.ndarray:
    y = _ensure_stereo(y)
    irL = np.asarray(irL, dtype=np.float32)
    irR = np.asarray(irR, dtype=np.float32)

    n = int(y.shape[1])
    m = int(max(irL.shape[0], irR.shape[0]))
    out_len = n + m - 1
    fft_n = _next_pow2(out_len)

    YL = np.fft.rfft(y[0], n=fft_n).astype(np.complex64)
    YR = np.fft.rfft(y[1], n=fft_n).astype(np.complex64)

    HL = np.fft.rfft(irL, n=fft_n).astype(np.complex64)
    HR = np.fft.rfft(irR, n=fft_n).astype(np.complex64)

    cross = 0.18
    WL = YL * HL + cross * YR * HL
    WR = YR * HR + cross * YL * HR

    outL = np.fft.irfft(WL, n=fft_n).astype(np.float32)[:out_len]
    outR = np.fft.irfft(WR, n=fft_n).astype(np.float32)[:out_len]
    return np.stack([outL, outR], axis=0).astype(np.float32)


def fx_reverb(y: np.ndarray, *, sr: int, wet: float, decay_s: float, predelay_ms: float, tone: float) -> np.ndarray:
    y = _ensure_stereo(y)
    wet = float(np.clip(wet, 0.0, 0.85))
    if wet <= 1e-6:
        return y

    irL = _make_stereo_ir(sr, decay_s=decay_s, predelay_ms=predelay_ms, tone=tone, seed=1234)
    irR = _make_stereo_ir(sr, decay_s=decay_s, predelay_ms=predelay_ms, tone=tone, seed=5678)

    wet_sig = _convolve_fft_stereo(y, irL, irR)

    if wet_sig.shape[1] > y.shape[1]:
        pad = wet_sig.shape[1] - y.shape[1]
        dry = np.concatenate([y, np.zeros((2, pad), dtype=np.float32)], axis=1)
    else:
        dry = y[:, :wet_sig.shape[1]]

    out = (dry * (1.0 - wet) + wet_sig * wet).astype(np.float32)
    out = fx_eq_fft(out, sr=sr, lowpass_hz=16000.0, highpass_hz=None)
    return out.astype(np.float32)


def _apply_chain(y: np.ndarray, *, sr: int, chain: list[dict[str, Any]]) -> tuple[np.ndarray, list[dict[str, Any]]]:
    used: list[dict[str, Any]] = []
    out = _ensure_stereo(y)

    for step in chain:
        name = str(step.get("name", "")).strip().lower()
        if not name:
            continue

        if name == "speed":
            rate = float(step.get("rate", 1.0))
            out = fx_speed(out, rate=rate)
            used.append({"name": "speed", "rate": rate})

        elif name == "pitch":
            st = float(step.get("steps", 0.0))
            out = fx_pitch(out, sr=sr, steps=st)
            used.append({"name": "pitch", "steps": st})

        elif name == "eq":
            lp = step.get("lowpass_hz", None)
            hp = step.get("highpass_hz", None)
            lpv = float(lp) if lp is not None and str(lp) != "None" else None
            hpv = float(hp) if hp is not None and str(hp) != "None" else None
            out = fx_eq_fft(out, sr=sr, lowpass_hz=lpv, highpass_hz=hpv)
            used.append({"name": "eq", "lowpass_hz": lpv, "highpass_hz": hpv})

        elif name == "wow":
            depth_ms = float(step.get("depth_ms", 0.0))
            rate_hz = float(step.get("rate_hz", 0.0))
            out = fx_wow(out, sr=sr, depth_ms=depth_ms, rate_hz=rate_hz)
            used.append({"name": "wow", "depth_ms": depth_ms, "rate_hz": rate_hz})

        elif name == "widen":
            amount = float(step.get("amount", 0.0))
            out = fx_widen(out, amount=amount)
            used.append({"name": "widen", "amount": amount})

        elif name == "saturation":
            drive = float(step.get("drive", 1.0))
            out = _soft_clip(out, drive=drive)
            used.append({"name": "saturation", "drive": drive})

        elif name == "reverb":
            wet = float(step.get("wet", 0.22))
            decay_s = float(step.get("decay_s", 1.8))
            predelay_ms = float(step.get("predelay_ms", 12.0))
            tone = float(step.get("tone", 0.5))
            out = fx_reverb(out, sr=sr, wet=wet, decay_s=decay_s, predelay_ms=predelay_ms, tone=tone)
            used.append({"name": "reverb", "wet": wet, "decay_s": decay_s, "predelay_ms": predelay_ms, "tone": tone})

        else:
            used.append({"name": name, "skipped": True, "reason": "unknown_effect"})

    return out.astype(np.float32), used


def transform_fx(
    input_path: str,
    *,
    preset: str | None = None,
    effects_chain: list[dict[str, Any]] | None = None,
    target_lufs: float = -9.5,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    job_id = uuid.uuid4().hex

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    sr = int(settings.FONKIZ_DEFAULT_SR)

    in_path = Path(input_path)
    decoded = CACHE_DIR / f"{in_path.stem}.{job_id}.fx.decoded.wav"
    _ffmpeg_decode_to_wav(in_path, decoded, sr)
    t_decode = time.perf_counter()

    y, _ = load_audio(decoded, sr=sr)
    y = _ensure_stereo(y)
    t_load = time.perf_counter()

    if effects_chain is not None:
        chain = effects_chain
        preset_used = "custom_chain"
    else:
        preset_used = (preset or "slowed_reverb").strip().lower()
        chain = [{"name": "reverb", "wet": 0.26, "decay_s": 2.0, "predelay_ms": 14.0, "tone": 0.55}] if preset_used == "reverb" else [{"name": "speed", "rate": 0.88}, {"name": "pitch", "steps": -1.0}, {"name": "reverb", "wet": 0.28, "decay_s": 2.2, "predelay_ms": 18.0, "tone": 0.35}]

    y2, used_steps = _apply_chain(y, sr=sr, chain=chain)
    t_fx = time.perf_counter()

    y2 = normalize_to_lufs(y2, sr, float(target_lufs))
    y2 = _peak_normalize(y2, peak=0.98)
    t_norm = time.perf_counter()

    out_audio = OUT_DIR / f"fx.{preset_used}.{job_id}.wav"
    save_audio(out_audio, y2, sr)
    t_save = time.perf_counter()

    return {
        "ok": True,
        "job_id": job_id,
        "preset_used": preset_used,
        "effects_used": used_steps,
        "output_audio": str(out_audio),
        "sr": sr,
        "timings_sec": {
            "decode": float(t_decode - t0),
            "load": float(t_load - t_decode),
            "fx": float(t_fx - t_load),
            "normalize": float(t_norm - t_fx),
            "save": float(t_save - t_norm),
            "total": float(t_save - t0),
        },
        "errors": [],
    }