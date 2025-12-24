from __future__ import annotations
from pathlib import Path
import math
import time
import uuid
import subprocess
from typing import Any, Callable

import numpy as np
import torch

from app.core.config import settings
from app.core.paths import OUT_DIR, CACHE_DIR
from app.audio.io import save_audio
from app.audio.analysis import estimate_bpm_and_beats
from app.audio.separate_demucs import separate as demucs_separate
from app.audio.stems_mix import load_stem, align_stems
from app.audio.loudness import normalize_to_lufs
from app.audio.torch_dsp import phase_vocoder_time_stretch

def _ffmpeg_decode_to_wav(src: str | Path, dst_wav: str | Path, sr: int) -> None:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-y", "-nostdin",
        "-i", str(src),
        "-ac", "2",
        "-ar", str(sr),
        "-c:a", "pcm_s16le",
        str(dst_wav),
    ]
    subprocess.run(cmd, check=True)


def _fit_length(y: np.ndarray, n_target: int, mode: str) -> np.ndarray:
    mode = (mode or "repeat").strip().lower()
    y = np.asarray(y, dtype=np.float32)
    if y.ndim != 2 or y.shape[0] != 2:
        raise ValueError(f"Expected stereo (2,n), got {y.shape}")

    if y.shape[1] == n_target:
        return y
    if y.shape[1] > n_target:
        return y[:, :n_target]

    n = int(y.shape[1])
    if n <= 0:
        return np.zeros((2, n_target), dtype=np.float32)

    if mode == "pad":
        pad = np.zeros((2, n_target - n), dtype=np.float32)
        return np.concatenate([y, pad], axis=1)

    reps = int(math.ceil(n_target / n))
    yy = np.tile(y, (1, reps))[:, :n_target]
    return yy.astype(np.float32)


def _time_stretch_stereo(
    y: np.ndarray,
    rate: float,
    sr: int,
    *,
    backend: str = "auto",
    n_fft: int = 2048,
    hop_length: int = 512,
) -> np.ndarray:
    rate = float(rate)
    if not (rate > 0.0) or abs(rate - 1.0) < 1e-6:
        return np.asarray(y, dtype=np.float32)

    b = (backend or "auto").strip().lower()

    if b in ("cpu", "librosa"):
        import librosa
        yy = np.asarray(y, dtype=np.float32)
        out_l = librosa.effects.time_stretch(yy[0], rate=rate).astype(np.float32)
        out_r = librosa.effects.time_stretch(yy[1], rate=rate).astype(np.float32)
        m = min(out_l.shape[0], out_r.shape[0])
        return np.stack([out_l[:m], out_r[:m]], axis=0).astype(np.float32)

    use_dev: str
    if b in ("gpu", "cuda"):
        use_dev = "cuda" if torch.cuda.is_available() else "cpu"
    elif b == "torch":
        use_dev = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        use_dev = "cuda" if torch.cuda.is_available() else "cpu"
        if use_dev == "cpu":
            import librosa
            yy = np.asarray(y, dtype=np.float32)
            out_l = librosa.effects.time_stretch(yy[0], rate=rate).astype(np.float32)
            out_r = librosa.effects.time_stretch(yy[1], rate=rate).astype(np.float32)
            m = min(out_l.shape[0], out_r.shape[0])
            return np.stack([out_l[:m], out_r[:m]], axis=0).astype(np.float32)

    yt = torch.from_numpy(np.asarray(y, dtype=np.float32)).to(use_dev)
    out = phase_vocoder_time_stretch(
        yt,
        rate=rate,
        sr=int(sr),
        n_fft=int(n_fft),
        hop_length=int(hop_length),
        device=use_dev,
        dtype=torch.float32,
    )
    out_np = out.detach().float().cpu().numpy()
    if out_np.ndim == 1:
        out_np = np.stack([out_np, out_np], axis=0)
    if out_np.shape[0] != 2 and out_np.shape[1] == 2:
        out_np = out_np.T
    return np.asarray(out_np, dtype=np.float32)

def _canonicalize_stems(stems: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    canon: dict[str, np.ndarray] = {}
    dbg: dict[str, list[str]] = {"other_added": [], "mapped": []}

    def add(dst_key: str, src_key: str, y: np.ndarray) -> None:
        if dst_key in canon:
            canon[dst_key] = (canon[dst_key] + y).astype(np.float32)
        else:
            canon[dst_key] = y.astype(np.float32)
        dbg["mapped"].append(f"{src_key}->{dst_key}")

    for k, y in stems.items():
        kk = str(k).strip().lower()
        if kk in ("vocals", "vocal", "voice"):
            add("vocals", kk, y)
        elif kk in ("drums", "drum", "perc", "percussion"):
            add("drums", kk, y)
        elif kk in ("bass",):
            add("bass", kk, y)
        elif kk in ("other", "instrumental"):
            add("other", kk, y)

    for k, y in stems.items():
        kk = str(k).strip().lower()
        if kk in ("mixture", "mix"):
            continue
        if kk in ("vocals", "vocal", "voice", "drums", "drum", "perc", "percussion", "bass", "other", "instrumental"):
            continue
        if "other" in canon:
            canon["other"] = (canon["other"] + y).astype(np.float32)
        else:
            canon["other"] = y.astype(np.float32)
        dbg["other_added"].append(kk)

    return canon, dbg

def _mono(y: np.ndarray) -> np.ndarray:
    return (0.5 * (y[0] + y[1])).astype(np.float32)


def _fft_bandpass(y: np.ndarray, sr: int, lo_hz: float | None, hi_hz: float | None) -> np.ndarray:
    yy = np.asarray(y, dtype=np.float32)
    n = int(yy.shape[1])
    Y = np.fft.rfft(yy, axis=1)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr)).astype(np.float32)

    mask = np.ones_like(freqs, dtype=np.float32)
    if lo_hz is not None and float(lo_hz) > 0:
        mask *= (freqs >= float(lo_hz)).astype(np.float32)
    if hi_hz is not None and float(hi_hz) > 0:
        mask *= (freqs < float(hi_hz)).astype(np.float32)

    Y = Y * mask[None, :].astype(Y.dtype)
    out = np.fft.irfft(Y, n=n, axis=1).astype(np.float32)
    return out


def _make_target_beats(n: int, beat_samples: np.ndarray | None, bpm: float, sr: int) -> np.ndarray:
    if beat_samples is None:
        beat_samples = np.array([], dtype=np.int64)
    beat_samples = np.asarray(beat_samples, dtype=np.int64)
    beat_samples = beat_samples[(beat_samples >= 0) & (beat_samples < n)]
    if beat_samples.size >= 2:
        return np.unique(beat_samples)

    beat_len = int(round(float(sr) * 60.0 / max(1e-6, float(bpm))))
    beat_len = max(1, beat_len)
    return np.arange(0, n, beat_len, dtype=np.int64)


def _ensure_end_bound(bounds: np.ndarray, n: int) -> np.ndarray:
    b = np.asarray(bounds, dtype=np.int64)
    b = b[(b >= 0) & (b <= n)]
    if b.size == 0:
        return np.array([0, n], dtype=np.int64)
    b = np.unique(b)
    if b[0] != 0:
        b = np.concatenate([np.array([0], dtype=np.int64), b])
    if b[-1] != n:
        b = np.concatenate([b, np.array([n], dtype=np.int64)])
    b = np.unique(b)
    b.sort()
    return b.astype(np.int64)


def _beats_cv(beats: np.ndarray) -> float:
    b = np.asarray(beats, dtype=np.int64)
    if b.size < 4:
        return 0.0
    d = np.diff(b).astype(np.float32)
    m = float(np.mean(d))
    if m <= 1e-6:
        return 0.0
    return float(np.std(d) / m)


def _apply_fold_to_beats(beats: np.ndarray, fold_k: int, n: int) -> np.ndarray:
    b = np.asarray(beats, dtype=np.int64)
    b = b[(b >= 0) & (b < n)]
    if b.size < 2:
        return b

    k = int(fold_k)
    if k == 0:
        return b

    if k < 0:
        step = 2 ** int(-k)
        return b[::step].astype(np.int64)

    mult = 2 ** int(k)
    out: list[int] = []
    for i in range(b.size - 1):
        s = int(b[i])
        e = int(b[i + 1])
        if e <= s + 1:
            continue
        for j in range(mult):
            x = int(round(s + (e - s) * (j / float(mult))))
            out.append(x)
    out.append(int(b[-1]))
    out = sorted(set([x for x in out if 0 <= x < n]))
    return np.asarray(out, dtype=np.int64)


def _make_grid_boundaries(n: int, beats: np.ndarray, sr: int, bpm: float, steps_per_beat: int) -> np.ndarray:
    steps_per_beat = int(max(1, steps_per_beat))
    beats = _make_target_beats(n, beats, bpm=float(bpm), sr=sr).astype(np.int64)

    if beats.size >= 2:
        diffs = np.diff(beats).astype(np.int64)
        step = int(np.median(diffs)) if diffs.size else int(round(sr * 60.0 / max(1e-6, bpm)))
    else:
        step = int(round(sr * 60.0 / max(1e-6, bpm)))
    step = max(1, step)

    last = int(beats[-1]) if beats.size else 0
    end_beat = min(n, last + step)
    beats_ext = (
        np.concatenate([beats, np.array([end_beat], dtype=np.int64)])
        if beats.size
        else np.array([0, end_beat], dtype=np.int64)
    )

    boundaries: list[int] = []
    for i in range(beats_ext.size - 1):
        b0 = int(beats_ext[i])
        b1 = int(beats_ext[i + 1])
        if b1 <= b0:
            continue
        sub = np.linspace(b0, b1, steps_per_beat + 1, endpoint=True)
        boundaries.extend([int(round(x)) for x in sub[:-1]])

    boundaries.append(n)
    boundaries = [max(0, min(n, x)) for x in boundaries]
    boundaries = sorted(set(boundaries))

    if len(boundaries) < 2:
        boundaries = [0, n]
    if boundaries[0] != 0:
        boundaries.insert(0, 0)
    if boundaries[-1] != n:
        boundaries[-1] = n

    clean = [boundaries[0]]
    for x in boundaries[1:]:
        if x > clean[-1]:
            clean.append(x)
    if clean[-1] != n:
        clean.append(n)

    return np.asarray(clean, dtype=np.int64)


def _smooth_envelope_steps(values: np.ndarray, *, step_sec: float, attack_ms: float, release_ms: float) -> np.ndarray:
    v = np.asarray(values, dtype=np.float32)
    if v.size <= 1:
        return v

    attack = max(1e-6, float(attack_ms) / 1000.0)
    release = max(1e-6, float(release_ms) / 1000.0)
    dt = max(1e-6, float(step_sec))

    a_att = float(math.exp(-dt / attack))
    a_rel = float(math.exp(-dt / release))

    out = np.zeros_like(v, dtype=np.float32)
    out[0] = v[0]
    for i in range(1, v.size):
        target = v[i]
        prev = out[i - 1]
        if target > prev:
            out[i] = a_att * prev + (1.0 - a_att) * target
        else:
            out[i] = a_rel * prev + (1.0 - a_rel) * target
    return out


def _steps_to_sample_env(n: int, boundaries: np.ndarray, step_values: np.ndarray) -> np.ndarray:
    b = np.asarray(boundaries, dtype=np.int64)
    if b.size < 2:
        return np.ones(n, dtype=np.float32)

    centers = ((b[:-1] + b[1:]) * 0.5).astype(np.float32)
    vals = np.asarray(step_values, dtype=np.float32)
    if vals.size != centers.size:
        vals = np.resize(vals, centers.shape).astype(np.float32)

    x = np.arange(n, dtype=np.float32)
    env = np.interp(x, centers, vals, left=float(vals[0]), right=float(vals[-1])).astype(np.float32)
    return env


def _compute_density_steps(
    guide_audio: np.ndarray,
    sr: int,
    boundaries: np.ndarray,
    *,
    analysis_hop_length: int = 512,
) -> tuple[np.ndarray, dict[str, Any]]:
    import librosa

    hop = int(max(64, analysis_hop_length))
    mono = _mono(guide_audio)

    onset = librosa.onset.onset_strength(y=mono, sr=int(sr), hop_length=hop)
    onset = np.asarray(onset, dtype=np.float32)
    if onset.size <= 1:
        dens = np.ones(max(1, boundaries.size - 1), dtype=np.float32) * 0.5
        return dens, {"analysis_hop_length": int(hop), "p10": 0.0, "p90": 1.0}

    centers = ((boundaries[:-1] + boundaries[1:]) * 0.5).astype(np.int64)
    frames = np.clip((centers // hop).astype(np.int64), 0, onset.size - 1)
    raw = onset[frames].astype(np.float32)

    p10 = float(np.percentile(onset, 10))
    p90 = float(np.percentile(onset, 90))
    denom = max(1e-6, p90 - p10)
    dens = np.clip((raw - p10) / denom, 0.0, 1.0).astype(np.float32)

    dbg = {
        "analysis_hop_length": int(hop),
        "p10": float(p10),
        "p90": float(p90),
        "dens_mean": float(dens.mean()),
    }
    return dens, dbg


def _band_rms_db_steps(y_band: np.ndarray, boundaries: np.ndarray) -> np.ndarray:
    b = np.asarray(boundaries, dtype=np.int64)
    out = np.zeros(max(1, b.size - 1), dtype=np.float32)
    mono = _mono(y_band)

    for i in range(out.size):
        s = int(b[i])
        e = int(b[i + 1])
        if e <= s + 8:
            out[i] = -120.0
            continue
        seg = mono[s:e]
        r = float(np.sqrt(float(np.mean(seg * seg)) + 1e-12))
        out[i] = float(20.0 * math.log10(max(1e-12, r)))
    return out.astype(np.float32)


def _apply_eq_mode(db: np.ndarray, eq_mode: str) -> np.ndarray:
    m = (eq_mode or "both").strip().lower()
    if m == "boost_only":
        return np.maximum(db, 0.0).astype(np.float32)
    if m == "cut_only":
        return np.minimum(db, 0.0).astype(np.float32)
    return db.astype(np.float32)


def _adapt_stem_grid16(
    stem_in: np.ndarray,
    guide: np.ndarray,
    sr: int,
    *,
    boundaries: np.ndarray,
    band_low_hz: float,
    band_high_hz: float,
    adapt_strength: float,
    max_eq_db: float,
    gate_strength: float,
    density_gamma: float,
    high_gate_min: float,
    env_attack_ms: float,
    env_release_ms: float,
    analysis_hop_length: int,
    eq_mode: str,
    label: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    n = int(stem_in.shape[1])
    if n <= 0:
        return stem_in, {"ok": False, "reason": "empty", "label": label}

    stem_low = _fft_bandpass(stem_in, sr, None, float(band_low_hz))
    stem_mid = _fft_bandpass(stem_in, sr, float(band_low_hz), float(band_high_hz))
    stem_high = _fft_bandpass(stem_in, sr, float(band_high_hz), None)

    guide_low = _fft_bandpass(guide, sr, None, float(band_low_hz))
    guide_mid = _fft_bandpass(guide, sr, float(band_low_hz), float(band_high_hz))
    guide_high = _fft_bandpass(guide, sr, float(band_high_hz), None)

    step_sec = float(n / sr) / max(1, int(boundaries.size - 1))

    dens_steps, dens_dbg = _compute_density_steps(
        guide_high, sr, boundaries, analysis_hop_length=int(analysis_hop_length)
    )
    dens_steps = np.clip(dens_steps, 0.0, 1.0)

    sL = _band_rms_db_steps(stem_low, boundaries)
    sM = _band_rms_db_steps(stem_mid, boundaries)
    sH = _band_rms_db_steps(stem_high, boundaries)

    gL = _band_rms_db_steps(guide_low, boundaries)
    gM = _band_rms_db_steps(guide_mid, boundaries)
    gH = _band_rms_db_steps(guide_high, boundaries)

    adapt = float(np.clip(adapt_strength, 0.0, 1.0))
    maxdb = float(max(0.0, max_eq_db))

    dL_db = np.clip((gL - sL) * adapt, -maxdb, maxdb).astype(np.float32)
    dM_db = np.clip((gM - sM) * adapt, -maxdb, maxdb).astype(np.float32)
    dH_db = np.clip((gH - sH) * adapt, -maxdb, maxdb).astype(np.float32)

    dL_db = _apply_eq_mode(dL_db, eq_mode)
    dM_db = _apply_eq_mode(dM_db, eq_mode)
    dH_db = _apply_eq_mode(dH_db, eq_mode)

    gamma = float(max(0.1, density_gamma))
    dens_shaped = np.power(dens_steps, gamma).astype(np.float32)

    hmin = float(np.clip(high_gate_min, 0.0, 1.0))
    gate_raw = (hmin + (1.0 - hmin) * dens_shaped).astype(np.float32)

    gs = float(np.clip(gate_strength, 0.0, 1.0))
    gate = ((1.0 - gs) * 1.0 + gs * gate_raw).astype(np.float32)

    kL = np.power(10.0, dL_db / 20.0).astype(np.float32)
    kM = np.power(10.0, dM_db / 20.0).astype(np.float32)
    kH = (np.power(10.0, dH_db / 20.0) * gate).astype(np.float32)

    kL = _smooth_envelope_steps(kL, step_sec=step_sec, attack_ms=env_attack_ms, release_ms=env_release_ms)
    kM = _smooth_envelope_steps(kM, step_sec=step_sec, attack_ms=env_attack_ms, release_ms=env_release_ms)
    kH = _smooth_envelope_steps(kH, step_sec=step_sec, attack_ms=env_attack_ms, release_ms=env_release_ms)

    envL = _steps_to_sample_env(n, boundaries, kL)
    envM = _steps_to_sample_env(n, boundaries, kM)
    envH = _steps_to_sample_env(n, boundaries, kH)

    out = (stem_low * envL[None, :] + stem_mid * envM[None, :] + stem_high * envH[None, :]).astype(np.float32)

    dbg = {
        "ok": True,
        "label": label,
        "eq_mode": str(eq_mode),
        "density_debug": dens_dbg,
        "step_stats": {
            "steps": int(boundaries.size - 1),
            "dL_db_mean": float(dL_db.mean()),
            "dM_db_mean": float(dM_db.mean()),
            "dH_db_mean": float(dH_db.mean()),
            "gate_mean": float(gate.mean()),
        },
    }
    return out, dbg

def _pick_folded_bpm(
    beat_bpm_raw: float,
    target_bpm: float,
    *,
    mode: str,
    min_k: int,
    max_k: int,
    ratio_weight: float,
    fold_penalty: float,
    stretch_min: float,
    stretch_max: float,
) -> tuple[float, int, dict[str, Any]]:
    m = (mode or "auto").strip().lower()
    if m in ("off", "none"):
        return float(beat_bpm_raw), 0, {"enabled": False, "mode": m}

    if m == "auto":
        m = "fold2"

    if m != "fold2":
        return float(beat_bpm_raw), 0, {"enabled": False, "mode": m, "reason": "unsupported_mode"}

    beat_bpm_raw = float(beat_bpm_raw)
    target_bpm = float(target_bpm)
    if beat_bpm_raw <= 0 or target_bpm <= 0:
        return float(beat_bpm_raw), 0, {"enabled": False, "mode": m, "reason": "non_positive_bpm"}

    min_k = int(min_k)
    max_k = int(max_k)
    if min_k > max_k:
        min_k, max_k = max_k, min_k

    ratio_weight = float(max(0.0, ratio_weight))
    fold_penalty = float(max(0.0, fold_penalty))
    stretch_min = float(max(1e-6, stretch_min))
    stretch_max = float(max(stretch_min, stretch_max))

    best_k = 0
    best_cost = 1e18
    scores: dict[int, float] = {}

    for k in range(min_k, max_k + 1):
        bpm_eff = beat_bpm_raw * (2.0 ** float(k))
        if bpm_eff <= 0:
            continue
        stretch = target_bpm / bpm_eff

        dist = abs(math.log(max(1e-9, stretch), 2.0))

        out_pen = 0.0
        if stretch < stretch_min:
            out_pen = abs(math.log(max(1e-9, stretch / stretch_min), 2.0))
        elif stretch > stretch_max:
            out_pen = abs(math.log(max(1e-9, stretch / stretch_max), 2.0))

        cost = ratio_weight * dist + fold_penalty * abs(k) + 2.0 * out_pen
        scores[int(k)] = float(cost)
        if cost < best_cost:
            best_cost = float(cost)
            best_k = int(k)

    beat_bpm_eff = beat_bpm_raw * (2.0 ** float(best_k))
    dbg = {
        "enabled": True,
        "mode": m,
        "beat_bpm_raw": float(beat_bpm_raw),
        "beat_bpm_eff": float(beat_bpm_eff),
        "fold_k": int(best_k),
        "target_bpm": float(target_bpm),
        "stretch_raw": float(target_bpm / beat_bpm_raw),
        "stretch_eff": float(target_bpm / beat_bpm_eff),
        "weights": {
            "ratio_weight": float(ratio_weight),
            "fold_penalty": float(fold_penalty),
            "stretch_min": float(stretch_min),
            "stretch_max": float(stretch_max),
        },
        "scores": scores,
    }
    return float(beat_bpm_eff), int(best_k), dbg

def _ema_smooth(x: np.ndarray, alpha: float) -> np.ndarray:
    a = float(np.clip(alpha, 0.0, 1.0))
    v = np.asarray(x, dtype=np.float32)
    if v.size <= 1 or a <= 1e-6:
        return v
    out = np.zeros_like(v, dtype=np.float32)
    out[0] = v[0]
    for i in range(1, v.size):
        out[i] = (1.0 - a) * out[i - 1] + a * v[i]
    return out


def _beatmap_warp_stereo(
    y: np.ndarray,
    src_beats: np.ndarray,
    tgt_beats: np.ndarray,
    sr: int,
    *,
    backend: str,
    n_fft: int,
    hop_length: int,
    xfade_ms: float,
    rate_smooth: float,
    rate_min: float,
    rate_max: float,
    map_mode: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    y = np.asarray(y, dtype=np.float32)
    n_src = int(y.shape[1])

    src_b = _ensure_end_bound(src_beats, n_src)
    tgt_b = _ensure_end_bound(tgt_beats, int(tgt_beats[-1]) if tgt_beats.size else n_src)

    src_segs = int(src_b.size - 1)
    tgt_segs = int(tgt_b.size - 1)
    if src_segs <= 0 or tgt_segs <= 0:
        return y, {"enabled": False, "reason": "no_segments"}

    map_mode_n = (map_mode or "scale").strip().lower()
    if map_mode_n not in ("scale", "wrap"):
        map_mode_n = "scale"

    xfade = int(round(float(sr) * float(xfade_ms) / 1000.0))
    xfade = max(0, min(xfade, 4096))

    rates = np.zeros((tgt_segs,), dtype=np.float32)
    src_idx = np.zeros((tgt_segs,), dtype=np.int32)

    for i in range(tgt_segs):
        if map_mode_n == "wrap":
            j = int(i % src_segs)
        else:
            j = int((i * src_segs) / max(1, tgt_segs))
            j = max(0, min(src_segs - 1, j))
        src_idx[i] = j

        s0, s1 = int(src_b[j]), int(src_b[j + 1])
        t0, t1 = int(tgt_b[i]), int(tgt_b[i + 1])
        src_len = max(1, s1 - s0)
        tgt_len = max(1, t1 - t0)

        r = float(src_len) / float(tgt_len)
        rates[i] = float(r)

    rates = np.clip(rates, float(rate_min), float(rate_max)).astype(np.float32)
    rates = _ema_smooth(rates, alpha=float(rate_smooth))

    out_chunks: list[np.ndarray] = []
    clipped = 0

    for i in range(tgt_segs):
        j = int(src_idx[i])
        s0, s1 = int(src_b[j]), int(src_b[j + 1])
        t0, t1 = int(tgt_b[i]), int(tgt_b[i + 1])
        tgt_len = max(1, t1 - t0)

        seg = y[:, s0:s1]
        if seg.shape[1] < 16:
            seg_out = np.zeros((2, tgt_len), dtype=np.float32)
        else:
            rate = float(rates[i])
            seg_ts = _time_stretch_stereo(
                seg,
                rate=rate,
                sr=sr,
                backend=str(backend),
                n_fft=int(n_fft),
                hop_length=int(hop_length),
            )
            if seg_ts.shape[1] != tgt_len:
                seg_out = _fit_length(seg_ts, tgt_len, mode="pad")
                clipped += 1
            else:
                seg_out = seg_ts

        if not out_chunks:
            out_chunks.append(seg_out)
        else:
            if xfade > 0:
                prev = out_chunks[-1]
                f = min(xfade, prev.shape[1], seg_out.shape[1])
                if f > 0:
                    w = np.linspace(0.0, 1.0, f, endpoint=True).astype(np.float32)[None, :]
                    prev_tail = prev[:, -f:]
                    seg_head = seg_out[:, :f]
                    blended = prev_tail * (1.0 - w) + seg_head * w
                    out_chunks[-1] = np.concatenate([prev[:, :-f], blended], axis=1)
                    out_chunks.append(seg_out[:, f:])
                else:
                    out_chunks.append(seg_out)
            else:
                out_chunks.append(seg_out)

    out = np.concatenate(out_chunks, axis=1).astype(np.float32)
    dbg = {
        "enabled": True,
        "map_mode": map_mode_n,
        "xfade_ms": float(xfade_ms),
        "rate_smooth": float(rate_smooth),
        "rate_min": float(rate_min),
        "rate_max": float(rate_max),
        "tgt_segments": int(tgt_segs),
        "src_segments": int(src_segs),
        "rate_mean": float(np.mean(rates)),
        "rate_min_used": float(np.min(rates)),
        "rate_max_used": float(np.max(rates)),
        "fit_adjustments": int(clipped),
    }
    return out, dbg

def _chroma_vec(y_stereo: np.ndarray, sr: int) -> np.ndarray:
    import librosa
    mono = _mono(y_stereo)
    chroma = librosa.feature.chroma_cqt(y=mono, sr=int(sr))
    if chroma.size == 0:
        return np.ones((12,), dtype=np.float32) / 12.0
    v = chroma.mean(axis=1).astype(np.float32)
    s = float(v.sum())
    if s <= 1e-6:
        return np.ones((12,), dtype=np.float32) / 12.0
    return (v / s).astype(np.float32)


def _wrap_steps(x: int) -> int:
    y = int(x) % 12
    if y > 6:
        y -= 12
    return int(y)


def _best_pitch_steps_by_chroma(beat_instr: np.ndarray, target_instr: np.ndarray, sr: int) -> tuple[int, dict[str, Any]]:
    vb = _chroma_vec(beat_instr, sr)
    vt = _chroma_vec(target_instr, sr)

    best_k = 0
    best_score = -1e18
    scores: dict[int, float] = {}
    for k in range(-6, 7):
        r = np.roll(vb, k)
        score = float(np.dot(r, vt))
        scores[int(k)] = score
        if score > best_score:
            best_score = score
            best_k = int(k)

    return int(best_k), {"scores": scores, "best_score": float(best_score)}


def _pitch_shift_stereo(y: np.ndarray, sr: int, steps: float) -> np.ndarray:
    import librosa
    yy = np.asarray(y, dtype=np.float32)
    if abs(float(steps)) < 1e-6:
        return yy
    out_l = librosa.effects.pitch_shift(yy[0], sr=int(sr), n_steps=float(steps)).astype(np.float32)
    out_r = librosa.effects.pitch_shift(yy[1], sr=int(sr), n_steps=float(steps)).astype(np.float32)
    m = min(out_l.shape[0], out_r.shape[0])
    return np.stack([out_l[:m], out_r[:m]], axis=0).astype(np.float32)

def _sidechain_envelope(drums: np.ndarray, sr: int, *, attack_ms: float, release_ms: float) -> np.ndarray:
    x = np.abs(_mono(drums)).astype(np.float32)

    p95 = float(np.percentile(x, 95))
    if p95 <= 1e-6:
        return np.zeros_like(x, dtype=np.float32)
    x = (x / p95).astype(np.float32)
    x = np.clip(x, 0.0, 2.0).astype(np.float32)

    attack = max(1e-6, float(attack_ms) / 1000.0)
    release = max(1e-6, float(release_ms) / 1000.0)
    a_att = float(math.exp(-1.0 / (float(sr) * attack)))
    a_rel = float(math.exp(-1.0 / (float(sr) * release)))

    env = np.zeros_like(x, dtype=np.float32)
    env[0] = x[0]
    for i in range(1, x.size):
        target = x[i]
        prev = env[i - 1]
        if target > prev:
            env[i] = a_att * prev + (1.0 - a_att) * target
        else:
            env[i] = a_rel * prev + (1.0 - a_rel) * target
    return np.clip(env, 0.0, 2.0).astype(np.float32)


def _apply_sidechain(y: np.ndarray, env: np.ndarray, amount: float) -> np.ndarray:
    a = float(np.clip(amount, 0.0, 1.0))
    if a <= 1e-6:
        return y.astype(np.float32)
    g = (1.0 - a * np.clip(env, 0.0, 1.0)).astype(np.float32)
    return (y * g[None, :]).astype(np.float32)

def _compute_onset_env(mix: np.ndarray, sr: int, hop: int = 256) -> np.ndarray:
    import librosa
    y = _mono(mix)
    env = librosa.onset.onset_strength(y=y, sr=int(sr), hop_length=int(hop))
    env = np.asarray(env, dtype=np.float32)
    if env.size <= 1:
        return np.zeros((1,), dtype=np.float32)
    env = (env - env.mean()) / (env.std() + 1e-6)
    return env.astype(np.float32)


def _per_beat_lags_frames(
    oa: np.ndarray,
    ob: np.ndarray,
    beat_samples: np.ndarray,
    sr: int,
    hop: int,
    max_shift_ms: float,
) -> np.ndarray:
    max_lag = int(round((float(max_shift_ms) / 1000.0) * float(sr) / float(hop)))
    max_lag = max(1, max_lag)

    beats = np.asarray(beat_samples, dtype=np.int64)
    beats = beats[(beats >= 0)]
    if beats.size < 2:
        return np.zeros((1,), dtype=np.int64)

    b_frames = np.clip((beats // hop).astype(np.int64), 0, min(oa.size, ob.size) - 1)

    lags = np.zeros((b_frames.size - 1,), dtype=np.int64)
    for i in range(lags.size):
        f0 = int(b_frames[i])
        f1 = int(b_frames[i + 1])
        if f1 <= f0 + 4:
            lags[i] = 0
            continue

        xa = oa[f0:f1]
        xb = ob[f0:f1]
        if xa.size < 8 or xb.size < 8:
            lags[i] = 0
            continue

        best_l = 0
        best_v = -1e18
        for lag in range(-max_lag, max_lag + 1):
            if lag >= 0:
                x = xa[lag:]
                y = xb[: xa.size - lag]
            else:
                x = xa[: xa.size + lag]
                y = xb[-lag:]
            if x.size < 8:
                continue
            v = float(np.dot(x, y))
            if v > best_v:
                best_v = v
                best_l = lag

        lags[i] = int(best_l)

    max_delta = int(round((0.020 * sr) / hop))
    for i in range(1, lags.size):
        prev = int(lags[i - 1])
        cur = int(lags[i])
        if cur > prev + max_delta:
            lags[i] = prev + max_delta
        elif cur < prev - max_delta:
            lags[i] = prev - max_delta

    return lags.astype(np.int64)


def _warp_by_segments(y: np.ndarray, seg_bounds: np.ndarray, seg_lag_samples: np.ndarray, *, fade: int = 256) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    n = int(y.shape[1])
    out = np.zeros_like(y, dtype=np.float32)

    b = np.asarray(seg_bounds, dtype=np.int64)
    lags = np.asarray(seg_lag_samples, dtype=np.int64)
    if b.size < 2 or lags.size != b.size - 1:
        return y

    fade = int(max(0, fade))
    fade = min(fade, 4096)

    for i in range(lags.size):
        s = int(b[i])
        e = int(b[i + 1])
        if e <= s:
            continue

        lag = int(lags[i])
        src_s = s + lag
        src_e = e + lag

        seg = np.zeros((2, e - s), dtype=np.float32)
        a0 = max(0, src_s)
        a1 = min(n, src_e)
        if a1 > a0:
            seg[:, (a0 - src_s):(a1 - src_s)] = y[:, a0:a1]

        if fade > 0 and i > 0:
            f = min(fade, e - s, s - int(b[i - 1]))
            if f > 0:
                w = np.linspace(0.0, 1.0, f, endpoint=True).astype(np.float32)[None, :]
                out[:, s:s + f] = out[:, s:s + f] * (1.0 - w) + seg[:, :f] * w
                out[:, s + f:e] = seg[:, f:]
                continue

        out[:, s:e] = seg

    return out.astype(np.float32)

def _apply_vocal_protect(beat_other: np.ndarray, target_vocals: np.ndarray, sr: int, amount: float) -> tuple[np.ndarray, dict[str, Any]]:
    a = float(np.clip(amount, 0.0, 1.0))
    if a <= 1e-6:
        return beat_other.astype(np.float32), {"enabled": False}

    vband = _fft_bandpass(target_vocals, sr, 1000.0, 4000.0)
    env = np.abs(_mono(vband)).astype(np.float32)
    p95 = float(np.percentile(env, 95))
    if p95 <= 1e-6:
        return beat_other.astype(np.float32), {"enabled": False, "reason": "low_env"}

    env = np.clip(env / p95, 0.0, 1.0).astype(np.float32)
    gain = (1.0 - a * env).astype(np.float32)
    out = (beat_other * gain[None, :]).astype(np.float32)

    return out, {"enabled": True, "amount": float(a)}

def transfer_beat(
    beat_input_path: str,
    target_input_path: str,
    *,
    demucs: str = "on",
    target_lufs: float = -9.5,
    demucs_model: str | None = None,
    demucs_device: str | None = None,

    stretch_backend: str = "auto",
    fit_mode: str = "repeat",
    n_fft: int = 2048,
    hop_length: int = 512,

    bpm_match_mode: str = "auto",
    bpm_fold_min_k: int = -3,
    bpm_fold_max_k: int = 3,
    bpm_ratio_weight: float = 1.0,
    bpm_fold_penalty: float = 0.15,
    stretch_min: float = 0.70,
    stretch_max: float = 1.45,

    tempo_warp_mode: str = "auto",
    beatmap_map_mode: str = "scale",
    beatmap_xfade_ms: float = 10.0,
    beatmap_rate_smooth: float = 0.35,
    beatmap_rate_min: float = 0.70,
    beatmap_rate_max: float = 1.45,

    scope: str = "drums",

    vocals_gain: float = 1.00,
    bass_gain: float = 1.00,
    other_gain: float = 0.95,
    target_drums_gain: float = 0.0,

    beat_vocals_gain: float = 0.0,
    beat_bass_gain: float = 1.00,
    beat_other_gain: float = 1.00,
    drums_gain: float = 1.15,

    mode: str = "grid16",
    steps_per_beat: int = 4,
    guide_source: str = "target_drums",

    adapt_strength: float = 0.75,
    max_eq_db: float = 9.0,
    eq_mode: str = "both",

    gate_strength: float = 0.85,
    density_gamma: float = 1.0,
    high_gate_min: float = 0.20,

    env_attack_ms: float = 35.0,
    env_release_ms: float = 120.0,

    band_low_hz: float = 140.0,
    band_high_hz: float = 2500.0,

    analysis_hop_length: int = 512,

    key_match: str = "on",
    key_match_mode: str = "chroma",
    micro_align: str = "on",
    micro_align_mode: str = "per_beat",
    micro_align_max_shift_ms: float = 120.0,

    sidechain_duck_music: float = 0.20,
    sidechain_attack_ms: float = 8.0,
    sidechain_release_ms: float = 120.0,
    vocal_protect: float = 0.30,

    save_debug: str = "off",

    progress_cb: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    def prog(p: float, stage: str) -> None:
        if progress_cb is not None:
            progress_cb(float(p), str(stage))

    t0 = time.perf_counter()
    job_id = uuid.uuid4().hex

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    sr = int(settings.FONKIZ_DEFAULT_SR)

    prog(0.03, "decode")
    beat_in = Path(beat_input_path)
    targ_in = Path(target_input_path)

    beat_wav = CACHE_DIR / f"{beat_in.stem}.{job_id}.beat.decoded.wav"
    targ_wav = CACHE_DIR / f"{targ_in.stem}.{job_id}.target.decoded.wav"
    _ffmpeg_decode_to_wav(beat_in, beat_wav, sr)
    _ffmpeg_decode_to_wav(targ_in, targ_wav, sr)

    if (demucs or "on").strip().lower() != "on":
        raise ValueError("beat transfer requires demucs=on")

    model = demucs_model or str(getattr(settings, "FONKIZ_DEMUCS_MODEL", "htdemucs"))
    device = demucs_device or str(getattr(settings, "FONKIZ_DEMUCS_DEVICE", "auto"))

    prog(0.10, "demucs_beat")
    beat_stems = demucs_separate(beat_wav, cache_root=CACHE_DIR, model=model, device=device)

    prog(0.25, "demucs_target")
    targ_stems = demucs_separate(targ_wav, cache_root=CACHE_DIR, model=model, device=device)

    beat_np_all = {k: load_stem(v, sr=sr) for k, v in beat_stems.items()}
    targ_np_all = {k: load_stem(v, sr=sr) for k, v in targ_stems.items()}

    beat_np_all = align_stems(beat_np_all)
    targ_np_all = align_stems(targ_np_all)

    beat_np, beat_map_dbg = _canonicalize_stems(beat_np_all)
    targ_np, targ_map_dbg = _canonicalize_stems(targ_np_all)

    for need in ("drums", "vocals", "bass", "other"):
        if need not in beat_np:
            raise ValueError(f"Beat demucs output missing required stem: {need}. Available: {sorted(beat_np_all.keys())}")
        if need not in targ_np:
            raise ValueError(f"Target demucs output missing required stem: {need}. Available: {sorted(targ_np_all.keys())}")

    prog(0.32, "tempo")
    beat_bpm_raw, beat_beats_raw = estimate_bpm_and_beats(beat_np["drums"], sr)
    targ_bpm, targ_beats_raw = estimate_bpm_and_beats(targ_np["drums"], sr)

    beat_bpm_eff, fold_k, bpm_match_dbg = _pick_folded_bpm(
        beat_bpm_raw,
        targ_bpm,
        mode=str(bpm_match_mode),
        min_k=int(bpm_fold_min_k),
        max_k=int(bpm_fold_max_k),
        ratio_weight=float(bpm_ratio_weight),
        fold_penalty=float(bpm_fold_penalty),
        stretch_min=float(stretch_min),
        stretch_max=float(stretch_max),
    )

    n_target = int(targ_np["vocals"].shape[1])

    scope_n = (scope or "drums").strip().lower()
    mode_n = (mode or "grid16").strip().lower()

    prog(0.36, "tempo_warp_decide")
    tw_mode = (tempo_warp_mode or "auto").strip().lower()
    if tw_mode == "off":
        tw_mode = "global"

    beat_cv = _beats_cv(beat_beats_raw)
    targ_cv = _beats_cv(targ_beats_raw)

    stretch_eff = float(targ_bpm / max(1e-6, beat_bpm_eff))
    stretch_log = abs(math.log(max(1e-9, stretch_eff), 2.0))

    auto_reason = ""
    if tw_mode == "auto":
        if max(beat_cv, targ_cv) > 0.10:
            tw_mode = "beatmap"
            auto_reason = "beat_interval_cv"
        elif stretch_log > 0.35:
            tw_mode = "beatmap"
            auto_reason = "stretch_far_from_1"
        else:
            tw_mode = "global"
            auto_reason = "default_global"

    tempo_warp_dbg: dict[str, Any] = {
        "mode_requested": str(tempo_warp_mode),
        "mode_used": str(tw_mode),
        "auto_reason": str(auto_reason),
        "beat_cv": float(beat_cv),
        "target_cv": float(targ_cv),
        "stretch_eff": float(stretch_eff),
        "fold_k": int(fold_k),

        "beat_stems_available": sorted([str(k) for k in beat_np_all.keys()]),
        "target_stems_available": sorted([str(k) for k in targ_np_all.keys()]),
        "beat_stem_mapping": beat_map_dbg,
        "target_stem_mapping": targ_map_dbg,
    }

    beat_drums = beat_np["drums"]
    beat_bass = beat_np["bass"]
    beat_other = beat_np["other"]
    beat_vocals = beat_np["vocals"]

    targ_vocals = _fit_length(targ_np["vocals"], n_target, mode="pad")
    targ_bass = _fit_length(targ_np["bass"], n_target, mode="pad")
    targ_other = _fit_length(targ_np["other"], n_target, mode="pad")
    targ_drums = _fit_length(targ_np["drums"], n_target, mode="pad")

    beat_len = int(beat_drums.shape[1])
    beat_beats_eff = _apply_fold_to_beats(
        _make_target_beats(beat_len, beat_beats_raw, bpm=float(beat_bpm_raw), sr=sr),
        fold_k,
        beat_len,
    )
    targ_beats_eff = _make_target_beats(n_target, targ_beats_raw, bpm=float(targ_bpm), sr=sr)

    prog(0.40, "warp")
    if tw_mode == "beatmap":
        src_b = _ensure_end_bound(beat_beats_eff, beat_len)
        tgt_b = _ensure_end_bound(targ_beats_eff, n_target)

        beat_drums, dbg_wd = _beatmap_warp_stereo(
            beat_drums, src_b, tgt_b, sr,
            backend=str(stretch_backend),
            n_fft=int(n_fft),
            hop_length=int(hop_length),
            xfade_ms=float(beatmap_xfade_ms),
            rate_smooth=float(beatmap_rate_smooth),
            rate_min=float(beatmap_rate_min),
            rate_max=float(beatmap_rate_max),
            map_mode=str(beatmap_map_mode),
        )
        beat_drums = _fit_length(beat_drums, n_target, mode="pad")
        tempo_warp_dbg["beatmap_drums"] = dbg_wd

        if scope_n == "full":
            beat_bass, dbg_wb = _beatmap_warp_stereo(
                beat_bass, src_b, tgt_b, sr,
                backend=str(stretch_backend),
                n_fft=int(n_fft),
                hop_length=int(hop_length),
                xfade_ms=float(beatmap_xfade_ms),
                rate_smooth=float(beatmap_rate_smooth),
                rate_min=float(beatmap_rate_min),
                rate_max=float(beatmap_rate_max),
                map_mode=str(beatmap_map_mode),
            )
            beat_other, dbg_wo = _beatmap_warp_stereo(
                beat_other, src_b, tgt_b, sr,
                backend=str(stretch_backend),
                n_fft=int(n_fft),
                hop_length=int(hop_length),
                xfade_ms=float(beatmap_xfade_ms),
                rate_smooth=float(beatmap_rate_smooth),
                rate_min=float(beatmap_rate_min),
                rate_max=float(beatmap_rate_max),
                map_mode=str(beatmap_map_mode),
            )
            beat_vocals, dbg_wv = _beatmap_warp_stereo(
                beat_vocals, src_b, tgt_b, sr,
                backend=str(stretch_backend),
                n_fft=int(n_fft),
                hop_length=int(hop_length),
                xfade_ms=float(beatmap_xfade_ms),
                rate_smooth=float(beatmap_rate_smooth),
                rate_min=float(beatmap_rate_min),
                rate_max=float(beatmap_rate_max),
                map_mode=str(beatmap_map_mode),
            )
            beat_bass = _fit_length(beat_bass, n_target, mode="pad")
            beat_other = _fit_length(beat_other, n_target, mode="pad")
            beat_vocals = _fit_length(beat_vocals, n_target, mode="pad")
            tempo_warp_dbg["beatmap_bass"] = dbg_wb
            tempo_warp_dbg["beatmap_other"] = dbg_wo
            tempo_warp_dbg["beatmap_vocals"] = dbg_wv
        else:
            beat_bass = _fit_length(beat_bass, n_target, mode="pad")
            beat_other = _fit_length(beat_other, n_target, mode="pad")
            beat_vocals = _fit_length(beat_vocals, n_target, mode="pad")

    else:
        stretch_rate = float(targ_bpm / max(1e-6, beat_bpm_eff))

        beat_drums = _fit_length(
            _time_stretch_stereo(
                beat_drums, rate=stretch_rate, sr=sr,
                backend=str(stretch_backend), n_fft=int(n_fft), hop_length=int(hop_length)
            ),
            n_target,
            mode=str(fit_mode),
        )

        if scope_n == "full":
            beat_bass = _fit_length(
                _time_stretch_stereo(
                    beat_bass, rate=stretch_rate, sr=sr,
                    backend=str(stretch_backend), n_fft=int(n_fft), hop_length=int(hop_length)
                ),
                n_target,
                mode=str(fit_mode),
            )
            beat_other = _fit_length(
                _time_stretch_stereo(
                    beat_other, rate=stretch_rate, sr=sr,
                    backend=str(stretch_backend), n_fft=int(n_fft), hop_length=int(hop_length)
                ),
                n_target,
                mode=str(fit_mode),
            )
            beat_vocals = _fit_length(
                _time_stretch_stereo(
                    beat_vocals, rate=stretch_rate, sr=sr,
                    backend=str(stretch_backend), n_fft=int(n_fft), hop_length=int(hop_length)
                ),
                n_target,
                mode=str(fit_mode),
            )
        else:
            beat_bass = _fit_length(beat_bass, n_target, mode="pad")
            beat_other = _fit_length(beat_other, n_target, mode="pad")
            beat_vocals = _fit_length(beat_vocals, n_target, mode="pad")

    key_dbg: dict[str, Any] = {"enabled": False}
    if (key_match or "off").strip().lower() == "on" and scope_n == "full":
        prog(0.50, "key_match")
        try:
            km = (key_match_mode or "chroma").strip().lower()
            if km == "chroma":
                beat_instr = (beat_bass + beat_other).astype(np.float32)
                targ_instr = (targ_bass + targ_other).astype(np.float32)
                steps, extra = _best_pitch_steps_by_chroma(beat_instr, targ_instr, sr)
                steps = _wrap_steps(steps)

                beat_bass = _fit_length(_pitch_shift_stereo(beat_bass, sr, steps), n_target, mode="pad")
                beat_other = _fit_length(_pitch_shift_stereo(beat_other, sr, steps), n_target, mode="pad")

                key_dbg = {"enabled": True, "mode": "chroma", "steps": int(steps), "detail": extra}
            else:
                key_dbg = {"enabled": False, "mode": km, "reason": "unsupported_mode"}
        except Exception as e:
            key_dbg = {"enabled": False, "error": str(e)}

    align_dbg: dict[str, Any] = {"enabled": False}
    if (micro_align or "off").strip().lower() == "on":
        prog(0.58, "micro_align")
        try:
            mm = (micro_align_mode or "per_beat").strip().lower()
            beats = _ensure_end_bound(_make_target_beats(n_target, targ_beats_raw, bpm=float(targ_bpm), sr=sr), n_target)
            if beats.size < 3:
                mm = "global"

            if mm == "per_beat":
                hop_ma = 256
                oa = _compute_onset_env(beat_drums, sr, hop=hop_ma)
                ob = _compute_onset_env(targ_drums, sr, hop=hop_ma)

                lags_frames = _per_beat_lags_frames(
                    oa, ob, beats, sr=sr, hop=hop_ma, max_shift_ms=float(micro_align_max_shift_ms)
                )
                lags_samples = (lags_frames.astype(np.int64) * int(hop_ma)).astype(np.int64)

                beat_drums = _warp_by_segments(beat_drums, beats, lags_samples, fade=256)
                if scope_n == "full":
                    beat_bass = _warp_by_segments(beat_bass, beats, lags_samples, fade=256)
                    beat_other = _warp_by_segments(beat_other, beats, lags_samples, fade=256)
                    beat_vocals = _warp_by_segments(beat_vocals, beats, lags_samples, fade=256)

                align_dbg = {
                    "enabled": True,
                    "mode": "per_beat",
                    "max_shift_ms": float(micro_align_max_shift_ms),
                    "lag_ms_mean": float(np.mean(lags_samples) * 1000.0 / sr) if lags_samples.size else 0.0,
                    "lag_ms_abs_max": float(np.max(np.abs(lags_samples)) * 1000.0 / sr) if lags_samples.size else 0.0,
                    "segments": int(lags_samples.size),
                }
            else:
                align_dbg = {"enabled": True, "mode": "global", "note": "global mode not implemented in this version"}
        except Exception as e:
            align_dbg = {"enabled": False, "error": str(e)}

    grid_dbg: dict[str, Any] = {"enabled": False, "mode": mode_n}
    if mode_n in ("grid16", "grid", "v2"):
        prog(0.70, "grid16")
        boundaries = _make_grid_boundaries(
            n=n_target,
            beats=targ_beats_raw,
            sr=sr,
            bpm=float(targ_bpm),
            steps_per_beat=int(steps_per_beat),
        )
        grid_dbg = {"enabled": True, "steps_per_beat": int(steps_per_beat), "stems": {}}

        gs = (guide_source or "target_drums").strip().lower()
        drums_guide = targ_other if gs == "target_other" else targ_drums

        beat_drums, dbg_d = _adapt_stem_grid16(
            beat_drums, drums_guide, sr,
            boundaries=boundaries,
            band_low_hz=float(band_low_hz),
            band_high_hz=float(band_high_hz),
            adapt_strength=float(adapt_strength),
            max_eq_db=float(max_eq_db),
            gate_strength=float(gate_strength),
            density_gamma=float(density_gamma),
            high_gate_min=float(high_gate_min),
            env_attack_ms=float(env_attack_ms),
            env_release_ms=float(env_release_ms),
            analysis_hop_length=int(analysis_hop_length),
            eq_mode=str(eq_mode),
            label="beat_drums",
        )
        grid_dbg["stems"]["drums"] = dbg_d
        grid_dbg["drums_guide_source"] = gs

        if scope_n == "full":
            beat_bass, dbg_b = _adapt_stem_grid16(
                beat_bass, targ_bass, sr,
                boundaries=boundaries,
                band_low_hz=float(band_low_hz),
                band_high_hz=float(band_high_hz),
                adapt_strength=float(adapt_strength),
                max_eq_db=float(max_eq_db),
                gate_strength=float(gate_strength),
                density_gamma=float(density_gamma),
                high_gate_min=float(high_gate_min),
                env_attack_ms=float(env_attack_ms),
                env_release_ms=float(env_release_ms),
                analysis_hop_length=int(analysis_hop_length),
                eq_mode=str(eq_mode),
                label="beat_bass",
            )
            beat_other, dbg_o = _adapt_stem_grid16(
                beat_other, targ_other, sr,
                boundaries=boundaries,
                band_low_hz=float(band_low_hz),
                band_high_hz=float(band_high_hz),
                adapt_strength=float(adapt_strength),
                max_eq_db=float(max_eq_db),
                gate_strength=float(gate_strength),
                density_gamma=float(density_gamma),
                high_gate_min=float(high_gate_min),
                env_attack_ms=float(env_attack_ms),
                env_release_ms=float(env_release_ms),
                analysis_hop_length=int(analysis_hop_length),
                eq_mode=str(eq_mode),
                label="beat_other",
            )
            grid_dbg["stems"]["bass"] = dbg_b
            grid_dbg["stems"]["other"] = dbg_o

    vocal_protect_dbg: dict[str, Any] = {"enabled": False}
    if scope_n == "full":
        beat_other, vocal_protect_dbg = _apply_vocal_protect(beat_other, targ_vocals, sr, amount=float(vocal_protect))

    sidechain_dbg: dict[str, Any] = {"enabled": False}
    if scope_n == "drums":
        duck = float(np.clip(sidechain_duck_music, 0.0, 1.0))
        if duck > 1e-6:
            env = _sidechain_envelope(beat_drums, sr, attack_ms=float(sidechain_attack_ms), release_ms=float(sidechain_release_ms))
            targ_bass = _apply_sidechain(targ_bass, env, amount=duck)
            targ_other = _apply_sidechain(targ_other, env, amount=duck)
            sidechain_dbg = {
                "enabled": True,
                "duck_music": float(duck),
                "attack_ms": float(sidechain_attack_ms),
                "release_ms": float(sidechain_release_ms),
            }

    prog(0.90, "mix")
    if scope_n == "full":
        y_out = (
            targ_vocals * float(vocals_gain)
            + targ_bass * float(bass_gain)
            + targ_other * float(other_gain)
            + targ_drums * float(target_drums_gain)
            + beat_vocals * float(beat_vocals_gain)
            + beat_bass * float(beat_bass_gain)
            + beat_other * float(beat_other_gain)
            + beat_drums * float(drums_gain)
        ).astype(np.float32)
    else:
        y_out = (
            targ_vocals * float(vocals_gain)
            + targ_bass * float(bass_gain)
            + targ_other * float(other_gain)
            + targ_drums * float(target_drums_gain)
            + beat_drums * float(drums_gain)
        ).astype(np.float32)

    y_out = normalize_to_lufs(y_out, sr, float(target_lufs))

    debug_outputs: dict[str, str] = {}
    if (save_debug or "off").strip().lower() == "on":
        prog(0.94, "debug_save")

        def _save_dbg(name: str, y: np.ndarray) -> None:
            p = OUT_DIR / f"debug.{job_id}.{name}.wav"
            save_audio(p, y.astype(np.float32), sr)
            debug_outputs[name] = str(p)

        _save_dbg("target_vocals", targ_vocals)
        _save_dbg("target_drums", targ_drums)
        _save_dbg("beat_drums", beat_drums)
        _save_dbg("target_other", targ_other)
        _save_dbg("beat_other", beat_other)
        if scope_n == "full":
            _save_dbg("beat_bass", beat_bass)
            _save_dbg("target_bass", targ_bass)

    prog(0.97, "save")
    out_audio = OUT_DIR / f"beat_transfer.{job_id}.wav"
    save_audio(out_audio, y_out, sr)

    t1 = time.perf_counter()
    prog(1.0, "done")

    stretch_eff_used = float(targ_bpm / max(1e-6, beat_bpm_eff))

    return {
        "job_id": job_id,
        "output_audio": str(out_audio),
        "sr": sr,

        "scope": scope_n,

        "beat_bpm": float(beat_bpm_raw),
        "beat_bpm_effective": float(beat_bpm_eff),
        "target_bpm": float(targ_bpm),

        "stretch_rate": float(stretch_eff_used),
        "stretch_rate_effective": float(stretch_eff_used),

        "bpm_match": bpm_match_dbg,
        "tempo_warp": tempo_warp_dbg,

        "demucs": {"model": model, "device": device},
        "quality": {
            "key_match": {"enabled": (key_match or "off").strip().lower() == "on", "debug": key_dbg},
            "micro_align": {"enabled": (micro_align or "off").strip().lower() == "on", "debug": align_dbg},
        },
        "integration": {
            "eq_mode": str(eq_mode),
            "sidechain": sidechain_dbg,
            "vocal_protect": vocal_protect_dbg,
        },
        "grid16": grid_dbg,
        "debug_outputs": debug_outputs,
        "timings_sec": {"total": float(t1 - t0)},
        "errors": [],
    }