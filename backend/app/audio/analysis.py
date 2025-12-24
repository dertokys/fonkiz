from __future__ import annotations
import numpy as np
import librosa


def _choose_tempo(tempo: float, lo: float, hi: float, prefer: float) -> tuple[float, int]:
    if not np.isfinite(tempo) or tempo <= 0:
        return float(prefer), 0

    cand: list[tuple[float, int]] = []
    for k in range(-3, 5):
        t = float(tempo) * (2.0 ** k)
        cand.append((t, k))

    in_range = [(t, k) for (t, k) in cand if lo <= t <= hi]
    if in_range:
        t, k = min(in_range, key=lambda x: abs(x[0] - prefer))
        return float(t), int(k)

    def score(x: tuple[float, int]) -> float:
        t, _ = x
        tc = float(np.clip(t, lo, hi))
        return abs(tc - prefer)

    t, k = min(cand, key=score)
    return float(t), int(k)


def estimate_bpm_and_beats(
    y_stereo: np.ndarray,
    sr: int,
    target_lo: float = 55.0,
    target_hi: float = 105.0,
    prefer: float = 92.0,
) -> tuple[float, np.ndarray]:
    if y_stereo.ndim != 2 or y_stereo.shape[0] != 2:
        raise ValueError(f"Expected stereo (2, n), got {y_stereo.shape}")

    mono = 0.5 * (y_stereo[0] + y_stereo[1])
    tempo, beat_frames = librosa.beat.beat_track(y=mono, sr=sr, units="frames")

    beat_times = librosa.frames_to_time(beat_frames, sr=sr).astype(np.float32)
    beat_samples = np.clip((beat_times * sr).astype(np.int64), 0, mono.shape[0] - 1)

    folded_tempo, fold_k = _choose_tempo(float(tempo), float(target_lo), float(target_hi), float(prefer))

    if fold_k < 0:
        fold_k = 0

    if fold_k >= 1:
        step = 2 ** fold_k
        beat_samples = beat_samples[::step]

    return float(folded_tempo), beat_samples