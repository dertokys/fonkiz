from __future__ import annotations
import numpy as np
import librosa
import pyloudnorm as pyln

def peak_normalize(y: np.ndarray, peak: float = 0.98) -> np.ndarray:
    m = np.max(np.abs(y)) + 1e-9
    return y * (peak / m)

def limiter_soft(y: np.ndarray, drive: float = 1.0) -> np.ndarray:
    x = y * drive
    return np.tanh(x)

def highpass(y: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    x = y.copy()
    rc = 1.0 / (2.0 * np.pi * cutoff_hz)
    dt = 1.0 / sr
    alpha = rc / (rc + dt)
    for ch in range(x.shape[0]):
        out = np.zeros_like(x[ch])
        prev_y = 0.0
        prev_x = x[ch][0]
        for i in range(1, x.shape[1]):
            out[i] = alpha * (prev_y + x[ch][i] - prev_x)
            prev_y = out[i]
            prev_x = x[ch][i]
        x[ch] = out
    return x

def lowpass_fft(y: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    x = y.copy()
    n = x.shape[1]
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    mask = (freqs <= cutoff_hz).astype(np.float32)
    for ch in range(x.shape[0]):
        spec = np.fft.rfft(x[ch])
        spec *= mask
        x[ch] = np.fft.irfft(spec, n=n).astype(np.float32)
    return x

def time_stretch(y: np.ndarray, rate: float) -> np.ndarray:
    out = []
    for ch in range(y.shape[0]):
        out.append(librosa.effects.time_stretch(y[ch], rate=rate).astype(np.float32))
    min_len = min(o.shape[0] for o in out)
    out = [o[:min_len] for o in out]
    return np.stack(out, axis=0)

def pitch_shift(y: np.ndarray, sr: int, n_steps: float) -> np.ndarray:
    out = []
    for ch in range(y.shape[0]):
        out.append(librosa.effects.pitch_shift(y[ch], sr=sr, n_steps=n_steps).astype(np.float32))
    min_len = min(o.shape[0] for o in out)
    out = [o[:min_len] for o in out]
    return np.stack(out, axis=0)

def add_wow(y: np.ndarray, sr: int, depth_ms: float = 6.0, rate_hz: float = 0.4) -> np.ndarray:
    x = y
    n = x.shape[1]
    t = np.arange(n, dtype=np.float32) / sr
    depth = (depth_ms / 1000.0) * sr
    delay = (np.sin(2.0 * np.pi * rate_hz * t) * depth).astype(np.float32)
    idx = np.arange(n, dtype=np.float32) + delay
    idx = np.clip(idx, 0, n - 1)
    i0 = np.floor(idx).astype(np.int64)
    i1 = np.clip(i0 + 1, 0, n - 1)
    frac = (idx - i0).astype(np.float32)
    out = np.zeros_like(x)
    for ch in range(x.shape[0]):
        out[ch] = (1.0 - frac) * x[ch, i0] + frac * x[ch, i1]
    return out

def sidechain_duck(y: np.ndarray, sr: int, bpm: float, amount: float = 0.45, attack_ms: float = 6.0, release_ms: float = 160.0) -> np.ndarray:
    n = y.shape[1]
    spb = 60.0 / max(bpm, 1e-6)
    beat_samples = int(spb * sr)
    env = np.ones(n, dtype=np.float32)
    attack = int((attack_ms / 1000.0) * sr)
    release = int((release_ms / 1000.0) * sr)
    for start in range(0, n, beat_samples):
        a0 = start
        a1 = min(n, start + attack)
        r1 = min(n, start + attack + release)
        if a0 < a1:
            env[a0:a1] = np.linspace(1.0, 1.0 - amount, a1 - a0, dtype=np.float32)
        if a1 < r1:
            env[a1:r1] = np.linspace(1.0 - amount, 1.0, r1 - a1, dtype=np.float32)
    return y * env[None, :]

def add_808_sub(y: np.ndarray, sr: int, bpm: float, level: float = 0.18, freq_hz: float = 55.0, decay_ms: float = 280.0) -> np.ndarray:
    n = y.shape[1]
    spb = 60.0 / max(bpm, 1e-6)
    beat_samples = int(spb * sr)
    t = np.arange(n, dtype=np.float32) / sr
    sub = np.zeros(n, dtype=np.float32)
    decay = np.exp(-np.arange(int((decay_ms / 1000.0) * sr), dtype=np.float32) / (0.15 * sr + 1e-9)).astype(np.float32)
    for start in range(0, n, beat_samples):
        end = min(n, start + decay.shape[0])
        length = end - start
        if length > 0:
            tt = t[start:end]
            w = np.sin(2.0 * np.pi * freq_hz * tt).astype(np.float32)
            sub[start:end] += w * decay[:length]
    sub = sub / (np.max(np.abs(sub)) + 1e-9)
    out = y.copy()
    out[0] += level * sub
    out[1] += level * sub
    return out.astype(np.float32)

def loudness_normalize(y: np.ndarray, sr: int, target_lufs: float = -9.5) -> np.ndarray:
    meter = pyln.Meter(sr)
    mono = 0.5 * (y[0] + y[1])
    loudness = meter.integrated_loudness(mono.astype(np.float64))
    gain_db = target_lufs - loudness
    gain = 10 ** (gain_db / 20.0)
    return (y * gain).astype(np.float32)

def sidechain_duck_events(y: np.ndarray, sr: int, events: np.ndarray, amount: float = 0.45, attack_ms: float = 6.0, release_ms: float = 160.0) -> np.ndarray:
    n = y.shape[1]
    env = np.ones(n, dtype=np.float32)
    attack = max(1, int((attack_ms / 1000.0) * sr))
    release = max(1, int((release_ms / 1000.0) * sr))
    for start in events.tolist():
        start = int(start)
        if start < 0 or start >= n:
            continue
        a0 = start
        a1 = min(n, start + attack)
        r1 = min(n, start + attack + release)
        if a0 < a1:
            env[a0:a1] = np.minimum(env[a0:a1], np.linspace(1.0, 1.0 - amount, a1 - a0, dtype=np.float32))
        if a1 < r1:
            env[a1:r1] = np.minimum(env[a1:r1], np.linspace(1.0 - amount, 1.0, r1 - a1, dtype=np.float32))
    return y * env[None, :]

def add_808_sub_events(y: np.ndarray, sr: int, events: np.ndarray, level: float = 0.18, freq_hz: float = 55.0, decay_ms: float = 280.0) -> np.ndarray:
    n = y.shape[1]
    t = np.arange(n, dtype=np.float32) / sr
    sub = np.zeros(n, dtype=np.float32)
    decay_len = max(8, int((decay_ms / 1000.0) * sr))
    decay = np.exp(-np.arange(decay_len, dtype=np.float32) / (0.18 * sr + 1e-9)).astype(np.float32)
    for start in events.tolist():
        start = int(start)
        if start < 0 or start >= n:
            continue
        end = min(n, start + decay_len)
        length = end - start
        if length <= 0:
            continue
        tt = t[start:end]
        w = np.sin(2.0 * np.pi * freq_hz * tt).astype(np.float32)
        sub[start:end] += w * decay[:length]
    sub = sub / (np.max(np.abs(sub)) + 1e-9)
    out = y.copy()
    out[0] += level * sub
    out[1] += level * sub
    return out.astype(np.float32)