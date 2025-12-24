from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Any

import torch

from app.audio.torch_dsp import (
    phase_vocoder_time_stretch,
    pitch_shift_resample,
    add_wow,
    add_808_sub_events,
    sidechain_duck_events,
    highpass_1pole,
    lowpass_fft,
    limiter_soft,
    loudness_like_gain,
    peak_normalize,
)


@dataclass
class FonkParams:
    bpm: float = 92.0
    stretch_rate: float = 0.985
    pitch_steps: float = -2.0
    wow_depth_ms: float = 4.0
    wow_rate_hz: float = 0.30
    duck_amount: float = 0.45
    sub_level: float = 0.18
    sub_freq_hz: float = 55.0
    drive: float = 1.12
    lowpass_hz: float = 14000.0
    highpass_hz: float = 28.0


def _to_torch_stereo(y: Any, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(y):
        t = y
    else:
        t = torch.as_tensor(y, dtype=torch.float32)
    if t.ndim == 1:
        t = torch.stack([t, t], dim=0)
    if t.ndim == 2 and t.shape[0] != 2 and t.shape[1] == 2:
        t = t.transpose(0, 1)
    if t.ndim != 2 or t.shape[0] != 2:
        raise ValueError(f"Expected stereo (2,n), got {tuple(t.shape)}")
    return t.to(device=device, dtype=torch.float32)


def _beats_from_bpm(n: int, sr: int, bpm: float, device: torch.device) -> torch.Tensor:
    b = float(bpm)
    if not (b > 0.0):
        b = 92.0
    spb = 60.0 / b
    step = int(round(spb * float(sr)))
    step = max(1, step)
    return torch.arange(0, n, step, device=device, dtype=torch.int64)


def fonkify_gpu(
    y_stereo: Any,
    sr: int,
    p: FonkParams,
    beats: torch.Tensor | None = None,
) -> torch.Tensor:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    y = _to_torch_stereo(y_stereo, device=device)

    y = phase_vocoder_time_stretch(y, rate=float(p.stretch_rate), sr=int(sr), device=device, dtype=torch.float32)
    y = pitch_shift_resample(y, sr=int(sr), steps=float(p.pitch_steps), device=device, dtype=torch.float32)

    y = add_wow(y, sr=int(sr), depth_ms=float(p.wow_depth_ms), rate_hz=float(p.wow_rate_hz), device=device, dtype=torch.float32)

    if beats is None:
        beats_t = torch.empty((0,), device=device, dtype=torch.int64)
    else:
        beats_t = beats.to(device=device, dtype=torch.int64) if torch.is_tensor(beats) else torch.as_tensor(beats, device=device, dtype=torch.int64)

    if beats_t.numel() == 0:
        beats_t = _beats_from_bpm(int(y.shape[1]), int(sr), float(p.bpm), device=device)

    y = add_808_sub_events(y, sr=int(sr), events=beats_t, level=float(p.sub_level), freq_hz=float(p.sub_freq_hz), device=device, dtype=torch.float32)
    y = sidechain_duck_events(y, sr=int(sr), events=beats_t, amount=float(p.duck_amount), device=device, dtype=torch.float32)

    y = highpass_1pole(y, sr=int(sr), cutoff_hz=float(p.highpass_hz), device=device, dtype=torch.float32)
    y = lowpass_fft(y, sr=int(sr), cutoff_hz=float(p.lowpass_hz), device=device, dtype=torch.float32)

    y = limiter_soft(y, drive=float(p.drive), device=device, dtype=torch.float32)

    y = loudness_like_gain(y, target_peak=0.98, device=device, dtype=torch.float32)
    y = peak_normalize(y, peak=0.98, device=device, dtype=torch.float32)
    return y


def fonkify(y_stereo: Any, sr: int, p: FonkParams, beats: Any = None) -> torch.Tensor:
    return fonkify_gpu(y_stereo, sr, p, beats=beats)