from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from .dsp import (
    time_stretch,
    pitch_shift,
    add_wow,
    sidechain_duck,
    add_808_sub,
    sidechain_duck_events,
    add_808_sub_events,
    lowpass_fft,
    highpass,
    limiter_soft,
    peak_normalize,
    loudness_normalize,
)

@dataclass
class FonkParams:
    bpm: float = 92.0
    stretch_rate: float = 0.92
    pitch_steps: float = -2.0
    wow_depth_ms: float = 5.0
    wow_rate_hz: float = 0.35
    duck_amount: float = 0.5
    sub_level: float = 0.2
    sub_freq_hz: float = 55.0
    drive: float = 1.15
    lowpass_hz: float = 12000.0
    highpass_hz: float = 28.0
    target_lufs: float = -9.5

def fonkify(y_stereo: np.ndarray, sr: int, p: FonkParams, beats: np.ndarray | None = None) -> np.ndarray:
    y = y_stereo.astype(np.float32)
    y = time_stretch(y, rate=p.stretch_rate)
    y = pitch_shift(y, sr=sr, n_steps=p.pitch_steps)
    y = add_wow(y, sr=sr, depth_ms=p.wow_depth_ms, rate_hz=p.wow_rate_hz)

    if beats is not None and beats.size > 0:
        y = add_808_sub_events(y, sr=sr, events=beats, level=p.sub_level, freq_hz=p.sub_freq_hz)
        y = sidechain_duck_events(y, sr=sr, events=beats, amount=p.duck_amount)
    else:
        y = add_808_sub(y, sr=sr, bpm=p.bpm, level=p.sub_level, freq_hz=p.sub_freq_hz)
        y = sidechain_duck(y, sr=sr, bpm=p.bpm, amount=p.duck_amount)

    y = highpass(y, sr=sr, cutoff_hz=p.highpass_hz)
    y = lowpass_fft(y, sr=sr, cutoff_hz=p.lowpass_hz)
    y = limiter_soft(y, drive=p.drive)
    y = loudness_normalize(y, sr=sr, target_lufs=p.target_lufs)
    y = peak_normalize(y, peak=0.98)
    return y