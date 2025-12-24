from __future__ import annotations

from typing import Any
import math
import numpy as np
import torch
import torch.nn.functional as F

def _coerce_torch_device(device: Any, like: Any = None) -> torch.device:
    if torch.is_tensor(like):
        return like.device
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if isinstance(device, torch.device):
        return device
    return torch.device(str(device))


def _coerce_torch_dtype(dtype: Any, like: Any = None) -> torch.dtype:
    if torch.is_tensor(like):
        return like.dtype
    if isinstance(dtype, torch.dtype):
        return dtype
    if dtype is None:
        return torch.float32
    if isinstance(dtype, np.dtype):
        if dtype == np.float16:
            return torch.float16
        if dtype == np.float32:
            return torch.float32
        if dtype == np.float64:
            return torch.float64
        return torch.float32
    s = str(dtype).lower()
    if "float16" in s:
        return torch.float16
    if "float64" in s:
        return torch.float64
    return torch.float32


def _as_2d_audio(y: Any, *, device: Any = None, dtype: Any = None) -> torch.Tensor:
    dev = _coerce_torch_device(device, y)
    dt = _coerce_torch_dtype(dtype, y)

    if torch.is_tensor(y):
        yt = y.to(device=dev, dtype=dt)
    else:
        yt = torch.as_tensor(y, device=dev, dtype=dt)

    if yt.ndim == 1:
        yt = yt.unsqueeze(0)
    elif yt.ndim == 2:
        if yt.shape[0] not in (1, 2) and yt.shape[1] in (1, 2):
            yt = yt.transpose(0, 1)
    else:
        raise ValueError(f"Unsupported audio shape: {tuple(yt.shape)}")

    if yt.shape[0] == 1:
        yt = torch.cat([yt, yt], dim=0)
    if yt.shape[0] != 2:
        raise ValueError(f"Expected stereo (2,n), got {tuple(yt.shape)}")
    return yt


def _mono(y: torch.Tensor) -> torch.Tensor:
    return (0.5 * (y[0] + y[1])).to(dtype=torch.float32)

def resample_linear(y: Any, factor: float, *, device: Any = None, dtype: Any = None) -> torch.Tensor:
    factor = float(factor)
    if not (factor > 0.0) or abs(factor - 1.0) < 1e-6:
        return _as_2d_audio(y, device=device, dtype=dtype)

    yt = _as_2d_audio(y, device=device, dtype=dtype)
    b, n = int(yt.shape[0]), int(yt.shape[1])
    new_n = max(1, int(round(n / factor)))

    x = yt.view(b, 1, n)
    x2 = F.interpolate(x, size=new_n, mode="linear", align_corners=False)
    return x2.view(b, new_n)


def phase_vocoder_time_stretch(
    y: Any,
    rate: float,
    sr: int,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    device: Any = None,
    dtype: Any = None,
) -> torch.Tensor:
    if rate is None or not float(rate) > 0.0:
        rate = 1.0

    win_length = int(win_length) if win_length is not None else int(n_fft)
    dev = _coerce_torch_device(device, y)
    dt = _coerce_torch_dtype(dtype, y)

    yt = _as_2d_audio(y, device=dev, dtype=dt)
    n_samples = int(yt.shape[-1])
    if n_samples < 2 or abs(float(rate) - 1.0) < 1e-6:
        return yt

    window = torch.hann_window(win_length, dtype=dt, device=dev)

    D = torch.stft(
        yt,
        n_fft=int(n_fft),
        hop_length=int(hop_length),
        win_length=int(win_length),
        window=window,
        center=True,
        return_complex=True,
    )

    B, Freq, T = int(D.shape[0]), int(D.shape[1]), int(D.shape[2])
    if T < 2:
        return yt

    time_steps = torch.arange(0, T, float(rate), device=dev, dtype=torch.float32)
    if int(time_steps.numel()) < 2:
        return yt

    eps = 1e-4
    time_steps = torch.clamp(time_steps, 0.0, float(T - 1) - eps)

    omega = (2.0 * math.pi * float(hop_length) / float(n_fft)) * torch.arange(Freq, device=dev, dtype=torch.float32)
    omega = omega.unsqueeze(0).expand(B, -1)

    phase_acc = torch.angle(D[:, :, 0]).to(dtype=torch.float32)
    out_frames = int(time_steps.numel())
    D_out = torch.empty((B, Freq, out_frames), device=dev, dtype=torch.complex64)

    for i in range(out_frames):
        t = time_steps[i]
        t0 = int(torch.floor(t).item())
        if t0 < 0:
            t0 = 0
        if t0 > T - 2:
            t0 = T - 2
        t1 = t0 + 1

        alpha = float((t - float(t0)).item())

        D0 = D[:, :, t0]
        D1 = D[:, :, t1]

        mag = (1.0 - alpha) * torch.abs(D0) + alpha * torch.abs(D1)

        p0 = torch.angle(D0).to(dtype=torch.float32)
        p1 = torch.angle(D1).to(dtype=torch.float32)

        delta = p1 - p0 - omega
        delta = delta - (2.0 * math.pi) * torch.round(delta / (2.0 * math.pi))

        phase_acc = phase_acc + omega + delta
        D_out[:, :, i] = torch.polar(mag.to(dtype=torch.float32), phase_acc).to(dtype=torch.complex64)

    out_len = int(round(float(n_samples) / float(rate)))
    out_len = max(1, out_len)

    y_out = torch.istft(
        D_out,
        n_fft=int(n_fft),
        hop_length=int(hop_length),
        win_length=int(win_length),
        window=window,
        center=True,
        length=out_len,
    )

    return y_out


def pitch_shift_resample(
    y: Any,
    sr: int,
    steps: float,
    *,
    n_fft: int = 2048,
    hop_length: int = 512,
    win_length: int | None = None,
    device: Any = None,
    dtype: Any = None,
) -> torch.Tensor:
    steps = float(steps)
    if abs(steps) < 1e-6:
        return _as_2d_audio(y, device=device, dtype=dtype)

    dev = _coerce_torch_device(device, y)
    dt = _coerce_torch_dtype(dtype, y)

    yt = _as_2d_audio(y, device=dev, dtype=dt)
    n_in = int(yt.shape[1])

    factor = float(2.0 ** (steps / 12.0))

    a = resample_linear(yt, factor=factor, device=dev, dtype=dt)

    b = phase_vocoder_time_stretch(
        a,
        rate=1.0 / factor,
        sr=int(sr),
        n_fft=int(n_fft),
        hop_length=int(hop_length),
        win_length=int(win_length) if win_length is not None else None,
        device=dev,
        dtype=dt,
    )

    if b.shape[1] > n_in:
        b = b[:, :n_in]
    elif b.shape[1] < n_in:
        pad = torch.zeros((2, n_in - b.shape[1]), device=b.device, dtype=b.dtype)
        b = torch.cat([b, pad], dim=1)

    return b

def limiter_soft(y: Any, drive: float = 1.0, *, device: Any = None, dtype: Any = None) -> torch.Tensor:
    yt = _as_2d_audio(y, device=device, dtype=dtype)
    g = float(max(0.05, drive))
    return torch.tanh(yt * g)


def peak_normalize(y: Any, peak: float = 0.98, *, device: Any = None, dtype: Any = None) -> torch.Tensor:
    yt = _as_2d_audio(y, device=device, dtype=dtype)
    p = float(max(1e-6, peak))
    m = torch.max(torch.abs(yt))
    m = torch.clamp(m, min=1e-9)
    return yt * (p / m)


def loudness_like_gain(y: Any, target_peak: float = 0.98, *, device: Any = None, dtype: Any = None) -> torch.Tensor:
    yt = _as_2d_audio(y, device=device, dtype=dtype).to(dtype=torch.float32)

    mono = _mono(yt)
    rms = torch.sqrt(torch.mean(mono * mono) + 1e-12)
    tgt = float(target_peak) / 3.2
    gain = (tgt / torch.clamp(rms, min=1e-6)).to(dtype=torch.float32)

    gain = torch.clamp(gain, 0.25, 6.0)
    return (yt * gain).to(dtype=torch.float32)


def lowpass_fft(y: Any, sr: int, cutoff_hz: float, *, device: Any = None, dtype: Any = None) -> torch.Tensor:
    yt = _as_2d_audio(y, device=device, dtype=dtype).to(dtype=torch.float32)
    n = int(yt.shape[1])
    Y = torch.fft.rfft(yt, dim=1)
    freqs = torch.fft.rfftfreq(n, d=1.0 / float(sr)).to(device=yt.device)

    mask = (freqs <= float(cutoff_hz)).to(dtype=torch.float32)
    Y = Y * mask.unsqueeze(0)
    out = torch.fft.irfft(Y, n=n, dim=1)
    return out.to(dtype=torch.float32)


def highpass_1pole(y: Any, sr: int, cutoff_hz: float, *, device: Any = None, dtype: Any = None) -> torch.Tensor:
    yt = _as_2d_audio(y, device=device, dtype=dtype).to(dtype=torch.float32)
    n = int(yt.shape[1])
    Y = torch.fft.rfft(yt, dim=1)
    freqs = torch.fft.rfftfreq(n, d=1.0 / float(sr)).to(device=yt.device)

    mask = (freqs >= float(cutoff_hz)).to(dtype=torch.float32)
    Y = Y * mask.unsqueeze(0)
    out = torch.fft.irfft(Y, n=n, dim=1)
    return out.to(dtype=torch.float32)


def add_wow(y: Any, sr: int, depth_ms: float = 6.0, rate_hz: float = 0.4, *, device: Any = None, dtype: Any = None) -> torch.Tensor:
    yt = _as_2d_audio(y, device=device, dtype=dtype).to(dtype=torch.float32)
    depth_ms = float(depth_ms)
    rate_hz = float(rate_hz)
    if depth_ms <= 0.0 or rate_hz <= 0.0:
        return yt

    n = int(yt.shape[1])
    t = torch.arange(n, device=yt.device, dtype=torch.float32) / float(sr)
    depth_samp = (depth_ms / 1000.0) * float(sr)
    delay = torch.sin(2.0 * math.pi * rate_hz * t) * float(depth_samp)

    idx = torch.arange(n, device=yt.device, dtype=torch.float32) + delay
    idx = torch.clamp(idx, 0.0, float(n - 1))

    i0 = torch.floor(idx).to(torch.int64)
    i1 = torch.clamp(i0 + 1, 0, n - 1)
    frac = (idx - i0.to(torch.float32)).to(torch.float32)

    out = torch.zeros_like(yt)
    for ch in range(2):
        y0 = yt[ch].gather(0, i0)
        y1 = yt[ch].gather(0, i1)
        out[ch] = (1.0 - frac) * y0 + frac * y1
    return out.to(dtype=torch.float32)


def add_808_sub_events(
    y: Any,
    sr: int,
    events: torch.Tensor,
    level: float = 0.18,
    freq_hz: float = 55.0,
    decay_ms: float = 280.0,
    *,
    device: Any = None,
    dtype: Any = None,
) -> torch.Tensor:
    yt = _as_2d_audio(y, device=device, dtype=dtype).to(dtype=torch.float32)
    lvl = float(level)
    if lvl <= 1e-6:
        return yt

    n = int(yt.shape[1])
    ev = events
    if ev is None:
        return yt
    if not torch.is_tensor(ev):
        ev = torch.as_tensor(ev, device=yt.device, dtype=torch.int64)
    else:
        ev = ev.to(device=yt.device, dtype=torch.int64)

    if ev.numel() == 0:
        return yt

    f = float(freq_hz)
    decay_len = int(max(32, round((float(decay_ms) / 1000.0) * float(sr))))
    decay = torch.exp(-torch.arange(decay_len, device=yt.device, dtype=torch.float32) / (0.18 * float(sr) + 1e-9))
    decay = decay.to(dtype=torch.float32)

    sub = torch.zeros((n,), device=yt.device, dtype=torch.float32)

    for s in ev.flatten().tolist():
        s = int(s)
        if s < 0 or s >= n:
            continue
        end = min(n, s + decay_len)
        length = end - s
        if length <= 0:
            continue
        tt = torch.arange(length, device=yt.device, dtype=torch.float32) / float(sr)
        w = torch.sin(2.0 * math.pi * f * tt).to(dtype=torch.float32)
        sub[s:end] += w * decay[:length]

    m = torch.max(torch.abs(sub))
    m = torch.clamp(m, min=1e-6)
    sub = sub / m

    out = yt.clone()
    out[0] = out[0] + lvl * sub
    out[1] = out[1] + lvl * sub
    return out.to(dtype=torch.float32)


def sidechain_duck_events(
    y: Any,
    sr: int,
    events: torch.Tensor,
    amount: float = 0.45,
    attack_ms: float = 6.0,
    release_ms: float = 160.0,
    *,
    device: Any = None,
    dtype: Any = None,
) -> torch.Tensor:
    yt = _as_2d_audio(y, device=device, dtype=dtype).to(dtype=torch.float32)
    a = float(np.clip(float(amount), 0.0, 1.0))
    if a <= 1e-6:
        return yt

    n = int(yt.shape[1])

    ev = events
    if ev is None:
        return yt
    if not torch.is_tensor(ev):
        ev = torch.as_tensor(ev, device=yt.device, dtype=torch.int64)
    else:
        ev = ev.to(device=yt.device, dtype=torch.int64)

    if ev.numel() == 0:
        return yt

    attack = max(1, int(round((float(attack_ms) / 1000.0) * float(sr))))
    release = max(1, int(round((float(release_ms) / 1000.0) * float(sr))))

    env = torch.ones((n,), device=yt.device, dtype=torch.float32)

    for s in ev.flatten().tolist():
        s = int(s)
        if s < 0 or s >= n:
            continue
        a0 = s
        a1 = min(n, s + attack)
        r1 = min(n, s + attack + release)

        if a0 < a1:
            down = torch.linspace(1.0, 1.0 - a, a1 - a0, device=yt.device, dtype=torch.float32)
            env[a0:a1] = torch.minimum(env[a0:a1], down)
        if a1 < r1:
            up = torch.linspace(1.0 - a, 1.0, r1 - a1, device=yt.device, dtype=torch.float32)
            env[a1:r1] = torch.minimum(env[a1:r1], up)

    return (yt * env.unsqueeze(0)).to(dtype=torch.float32)