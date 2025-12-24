from __future__ import annotations
from pathlib import Path
import math
import time
import uuid
import subprocess
from typing import Any

import numpy as np

from app.core.config import settings
from app.core.paths import OUT_DIR, CACHE_DIR
from app.audio.io import save_audio
from app.audio.analysis import estimate_bpm_and_beats
from app.audio.separate_demucs import separate as demucs_separate
from app.audio.stems_mix import load_stem, align_stems, apply_gain_db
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


def _mono(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    return (0.5 * (y[0] + y[1])).astype(np.float32)


def _rms_db(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float32)
    r = float(np.sqrt(float(np.mean(x * x)) + 1e-12))
    return float(20.0 * math.log10(max(1e-12, r)))


def _peak_limit(y: np.ndarray, peak: float = 0.999) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    p = float(np.max(np.abs(y))) if y.size else 0.0
    if p > float(peak) and p > 1e-9:
        y = (y * (float(peak) / p)).astype(np.float32)
    return y.astype(np.float32)


def _tanh_drive(y: np.ndarray, drive: float) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    d = float(max(0.05, drive))
    return np.tanh(y * d).astype(np.float32)


def _env_from_drums(drums: np.ndarray, sr: int, win_ms: float = 18.0) -> np.ndarray:
    x = np.abs(_mono(drums)).astype(np.float32)
    k = int(max(16, round(sr * float(win_ms) / 1000.0)))
    ker = (np.ones(k, dtype=np.float32) / float(k)).astype(np.float32)
    env = np.convolve(x, ker, mode="same").astype(np.float32)
    mx = float(np.max(env)) if env.size else 0.0
    if mx > 1e-9:
        env = (env / mx).astype(np.float32)
    return np.clip(env, 0.0, 1.0).astype(np.float32)


def _duck_stereo(y: np.ndarray, env: np.ndarray, amount: float) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    a = float(amount)
    if a <= 0.0:
        return y
    e = np.asarray(env, dtype=np.float32).reshape(-1)
    e = np.clip(e, 0.0, 1.0).astype(np.float32)
    g = (1.0 - a * e).astype(np.float32)
    g = np.clip(g, 0.0, 1.0).astype(np.float32)
    if g.size != y.shape[1]:
        g = np.interp(
            np.linspace(0.0, 1.0, num=y.shape[1], dtype=np.float32),
            np.linspace(0.0, 1.0, num=g.size, dtype=np.float32),
            g.astype(np.float32),
        ).astype(np.float32)
    return (y * g[None, :]).astype(np.float32)


def _hp_filter_simple(y: np.ndarray, sr: int, hz: float) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    hz = float(hz)
    if hz <= 0.0:
        return y
    rc = 1.0 / (2.0 * math.pi * hz)
    dt = 1.0 / float(sr)
    alpha = rc / (rc + dt)
    out = np.zeros_like(y, dtype=np.float32)
    for ch in range(2):
        x = y[ch]
        yy = out[ch]
        prev_y = 0.0
        prev_x = 0.0
        for i in range(x.shape[0]):
            v = alpha * (prev_y + x[i] - prev_x)
            yy[i] = v
            prev_y = v
            prev_x = x[i]
    return out.astype(np.float32)


def _lp_filter_simple(y: np.ndarray, sr: int, hz: float) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    hz = float(hz)
    if hz <= 0.0:
        return y
    rc = 1.0 / (2.0 * math.pi * hz)
    dt = 1.0 / float(sr)
    alpha = dt / (rc + dt)
    out = np.zeros_like(y, dtype=np.float32)
    for ch in range(2):
        x = y[ch]
        yy = out[ch]
        prev = 0.0
        for i in range(x.shape[0]):
            prev = prev + alpha * (x[i] - prev)
            yy[i] = prev
    return out.astype(np.float32)


def _kick(sr: int, length_s: float, vel: float) -> np.ndarray:
    n = int(max(1, round(sr * length_s)))
    t = (np.arange(n, dtype=np.float32) / float(sr)).astype(np.float32)
    f0 = 130.0
    f1 = 48.0
    k = 32.0
    f = f1 + (f0 - f1) * np.exp(-k * t)
    phase = 2.0 * math.pi * np.cumsum(f) / float(sr)
    env = np.exp(-t * 10.5).astype(np.float32)
    click = np.exp(-t * 80.0).astype(np.float32) * np.sin(2.0 * math.pi * 2400.0 * t).astype(np.float32)
    x = (np.sin(phase).astype(np.float32) * env + 0.12 * click).astype(np.float32)
    x *= float(vel)
    return x.astype(np.float32)


def _snare(sr: int, length_s: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    n = int(max(1, round(sr * length_s)))
    t = (np.arange(n, dtype=np.float32) / float(sr)).astype(np.float32)
    noise = rng.standard_normal(n).astype(np.float32)
    tone = np.sin(2.0 * math.pi * 190.0 * t).astype(np.float32)
    env_n = np.exp(-t * 18.0).astype(np.float32)
    env_t = np.exp(-t * 12.0).astype(np.float32)
    x = (0.9 * noise * env_n + 0.25 * tone * env_t).astype(np.float32)
    x = _hp_filter_simple(np.stack([x, x], axis=0), sr, 900.0)[0]
    x *= float(vel)
    return x.astype(np.float32)


def _hat(sr: int, length_s: float, vel: float, rng: np.random.Generator) -> np.ndarray:
    n = int(max(1, round(sr * length_s)))
    t = (np.arange(n, dtype=np.float32) / float(sr)).astype(np.float32)
    noise = rng.standard_normal(n).astype(np.float32)
    env = np.exp(-t * 60.0).astype(np.float32)
    x = (noise * env).astype(np.float32)
    x = _hp_filter_simple(np.stack([x, x], axis=0), sr, 6500.0)[0]
    x *= float(vel)
    return x.astype(np.float32)


def _cowbell(sr: int, length_s: float, vel: float) -> np.ndarray:
    n = int(max(1, round(sr * length_s)))
    t = (np.arange(n, dtype=np.float32) / float(sr)).astype(np.float32)
    a = np.sin(2.0 * math.pi * 540.0 * t).astype(np.float32)
    b = np.sin(2.0 * math.pi * 800.0 * t).astype(np.float32)
    env = np.exp(-t * 20.0).astype(np.float32)
    x = (0.55 * a + 0.45 * b).astype(np.float32) * env
    x *= float(vel)
    return x.astype(np.float32)


def _add_mono(buf: np.ndarray, s: np.ndarray, start: int, gain: float) -> None:
    n = int(buf.shape[0])
    m = int(s.shape[0])
    if start >= n or m <= 0:
        return
    end = min(n, start + m)
    buf[start:end] += (s[: end - start] * float(gain)).astype(np.float32)


def generate_drums(
    *,
    sr: int,
    bpm: float,
    length_samples: int,
    seed: int = -1,
    style: str = "phonk",
    swing: float = 0.12,
) -> np.ndarray:
    bpm = float(max(30.0, min(220.0, bpm)))
    n = int(max(1, length_samples))

    if seed is None or int(seed) < 0:
        rng = np.random.default_rng()
    else:
        rng = np.random.default_rng(int(seed))

    seconds_per_beat = 60.0 / bpm
    step_s = seconds_per_beat / 4.0
    step_n = int(max(1, round(step_s * sr)))

    steps_total = int(math.ceil(n / step_n))

    kick = np.zeros(n, dtype=np.float32)
    snr = np.zeros(n, dtype=np.float32)
    hat = np.zeros(n, dtype=np.float32)
    bell = np.zeros(n, dtype=np.float32)

    base_kick = [0, 6, 8, 12]
    base_snare = [4, 12]
    base_hat = [0, 2, 4, 6, 8, 10, 12, 14]
    base_bell = [2, 10, 14]

    st = (style or "phonk").strip().lower()
    if st == "classic":
        base_kick = [0, 8, 10]
        base_snare = [4, 12]
        base_hat = [0, 4, 8, 12]
        base_bell = []

    for s in range(steps_total):
        bar_step = s % 16
        t0 = s * step_n

        if bar_step % 2 == 1:
            t0 = int(round(t0 + swing * 0.5 * step_n))

        if bar_step in base_kick:
            v = 0.95 + 0.10 * rng.random()
            _add_mono(kick, _kick(sr, 0.23, v), t0, 1.0)

        if bar_step in base_snare:
            v = 0.85 + 0.20 * rng.random()
            _add_mono(snr, _snare(sr, 0.18, v, rng), t0, 1.0)

        if bar_step in base_hat:
            v = 0.35 + 0.25 * rng.random()
            _add_mono(hat, _hat(sr, 0.06, v, rng), t0, 1.0)

        if st == "phonk":
            if bar_step in base_bell:
                v = 0.28 + 0.20 * rng.random()
                _add_mono(bell, _cowbell(sr, 0.11, v), t0, 1.0)

        if st == "phonk":
            if bar_step in (7, 15) and rng.random() < 0.45:
                v = 0.25 + 0.15 * rng.random()
                _add_mono(hat, _hat(sr, 0.05, v, rng), t0, 1.0)

            if bar_step in (3, 11) and rng.random() < 0.22:
                v = 0.55 + 0.20 * rng.random()
                _add_mono(kick, _kick(sr, 0.18, v), t0, 1.0)

    x = (kick + snr + hat + bell).astype(np.float32)
    x = np.stack([x, x], axis=0).astype(np.float32)

    x = _hp_filter_simple(x, sr, 22.0)
    x = _lp_filter_simple(x, sr, 16000.0)
    x = _tanh_drive(x, 1.25)
    x = _peak_limit(x, 0.999)
    return x.astype(np.float32)


def generate_beat_only(
    *,
    bpm: float,
    seconds: float,
    style: str = "phonk",
    seed: int = -1,
    target_lufs: float = -12.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    job_id = uuid.uuid4().hex

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    sr = int(settings.FONKIZ_DEFAULT_SR)
    n = int(max(1, round(float(seconds) * sr)))

    drums = generate_drums(sr=sr, bpm=float(bpm), length_samples=n, seed=int(seed), style=str(style), swing=0.12)
    drums = normalize_to_lufs(drums, sr, float(target_lufs))

    out_audio = OUT_DIR / f"beat_generated.{job_id}.wav"
    save_audio(out_audio, drums, sr)

    t1 = time.perf_counter()
    return {
        "job_id": job_id,
        "output_audio": str(out_audio),
        "sr": sr,
        "bpm": float(bpm),
        "seconds": float(seconds),
        "style": str(style),
        "seed": int(seed),
        "timings_sec": {"total": float(t1 - t0)},
        "errors": [],
    }


def generate_and_apply_to_target(
    target_input_path: str,
    *,
    bpm: float | None = None,
    style: str = "phonk",
    seed: int = -1,
    demucs: str = "on",
    target_lufs: float = -9.5,
    keep_target_drums_db: float = -18.0,
    drums_boost_db: float = 4.0,
    other_duck: float = 0.70,
    bass_duck: float = 0.35,
    vocals_duck: float = 0.10,
    other_perc_reduce: float = 0.70,
    demucs_model: str | None = None,
    demucs_device: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    job_id = uuid.uuid4().hex

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    sr = int(settings.FONKIZ_DEFAULT_SR)

    targ_in = Path(target_input_path)
    targ_wav = CACHE_DIR / f"{targ_in.stem}.{job_id}.target.decoded.wav"
    _ffmpeg_decode_to_wav(targ_in, targ_wav, sr)

    use_demucs = (demucs or "on").strip().lower() == "on"
    if not use_demucs:
        raise ValueError("Нужно demucs=on (нужны стемы target).")

    model = demucs_model or str(getattr(settings, "FONKIZ_DEMUCS_MODEL", "htdemucs"))
    device = demucs_device or str(getattr(settings, "FONKIZ_DEMUCS_DEVICE", "auto"))

    t1 = time.perf_counter()
    targ_stems = demucs_separate(targ_wav, cache_root=CACHE_DIR, model=model, device=device)
    t2 = time.perf_counter()

    targ_np = {k: load_stem(v, sr=sr) for k, v in targ_stems.items()}
    targ_np = align_stems(targ_np)

    n_target = int(max(y.shape[1] for y in targ_np.values()))
    vocals = np.asarray(targ_np["vocals"][:, :n_target], dtype=np.float32)
    bass = np.asarray(targ_np["bass"][:, :n_target], dtype=np.float32)
    other = np.asarray(targ_np["other"][:, :n_target], dtype=np.float32)
    targ_drums = np.asarray(targ_np["drums"][:, :n_target], dtype=np.float32)

    used_bpm = float(bpm) if bpm is not None else None
    if used_bpm is None:
        used_bpm, _ = estimate_bpm_and_beats(targ_drums, sr)

    drums = generate_drums(
        sr=sr,
        bpm=float(used_bpm),
        length_samples=n_target,
        seed=int(seed),
        style=str(style),
        swing=0.12,
    )

    if float(other_perc_reduce) > 0.0:
        import librosa
        a = float(max(0.0, min(1.0, other_perc_reduce)))
        out_other = np.zeros_like(other, dtype=np.float32)
        for ch in range(2):
            y = other[ch].astype(np.float32)
            h, p = librosa.effects.hpss(y)
            out_other[ch] = (h + (1.0 - a) * p).astype(np.float32)
        other = out_other

    keep_db = float(keep_target_drums_db)
    targ_drums_kept = apply_gain_db(targ_drums, keep_db)

    env = _env_from_drums(drums, sr, win_ms=18.0)
    other = _duck_stereo(other, env, float(other_duck))
    bass = _duck_stereo(bass, env, float(bass_duck))
    vocals = _duck_stereo(vocals, env, float(vocals_duck))

    tgt_db = _rms_db(_mono(targ_drums))
    gen_db = _rms_db(_mono(drums))
    match_db = float(tgt_db - gen_db)
    match_db = float(max(-12.0, min(12.0, match_db)))
    drums_gain_db = float(match_db + float(drums_boost_db))
    drums = apply_gain_db(drums, drums_gain_db)
    drums = _tanh_drive(drums, 1.18)

    y_out = (vocals + bass + other + targ_drums_kept + drums).astype(np.float32)
    y_out = _peak_limit(y_out, 0.999)
    y_out = normalize_to_lufs(y_out, sr, float(target_lufs))

    out_audio = OUT_DIR / f"beat_generated_apply.{job_id}.wav"
    save_audio(out_audio, y_out, sr)

    t3 = time.perf_counter()
    return {
        "job_id": job_id,
        "output_audio": str(out_audio),
        "sr": sr,
        "target_bpm": float(used_bpm),
        "style": str(style),
        "seed": int(seed),
        "demucs": {"model": model, "device": device},
        "mix": {
            "keep_target_drums_db": float(keep_target_drums_db),
            "drums_boost_db": float(drums_boost_db),
            "drums_gain_db_used": float(drums_gain_db),
            "other_duck": float(other_duck),
            "bass_duck": float(bass_duck),
            "vocals_duck": float(vocals_duck),
            "other_perc_reduce": float(other_perc_reduce),
        },
        "timings_sec": {
            "demucs": float(t2 - t1),
            "total": float(t3 - t0),
        },
        "errors": [],
    }