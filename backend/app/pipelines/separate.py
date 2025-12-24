from __future__ import annotations
from pathlib import Path
import time
import uuid
import subprocess
import shutil
from typing import Any

import numpy as np

from app.core.config import settings
from app.core.paths import OUT_DIR, CACHE_DIR
from app.audio.separate_demucs import separate as demucs_separate
from app.audio.io import load_audio, save_audio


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


def _fft_bandpass(y_stereo: np.ndarray, sr: int, lo_hz: float | None, hi_hz: float | None) -> np.ndarray:
    y = np.asarray(y_stereo, dtype=np.float32)
    if y.ndim != 2 or y.shape[0] != 2:
        raise ValueError(f"Expected stereo (2,n), got {y.shape}")

    n = int(y.shape[1])
    Y = np.fft.rfft(y, axis=1)
    freqs = np.fft.rfftfreq(n, d=1.0 / float(sr)).astype(np.float32)

    mask = np.ones_like(freqs, dtype=np.float32)
    if lo_hz is not None and float(lo_hz) > 0:
        mask *= (freqs >= float(lo_hz)).astype(np.float32)
    if hi_hz is not None and float(hi_hz) > 0:
        mask *= (freqs < float(hi_hz)).astype(np.float32)

    Y = Y * mask[None, :].astype(Y.dtype)
    out = np.fft.irfft(Y, n=n, axis=1).astype(np.float32)
    return out


def separate_file(
    input_path: str,
    *,
    model: str | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    job_id = uuid.uuid4().hex

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    in_path = Path(input_path)
    sr = int(settings.FONKIZ_DEFAULT_SR)

    decoded_wav = CACHE_DIR / f"{in_path.stem}.{job_id}.decoded.wav"
    _ffmpeg_decode_to_wav(in_path, decoded_wav, sr)
    t1 = time.perf_counter()

    use_model = str(model or getattr(settings, "FONKIZ_DEMUCS_MODEL", "htdemucs"))
    use_device = str(device or getattr(settings, "FONKIZ_DEMUCS_DEVICE", "auto"))

    stems_paths = demucs_separate(
        decoded_wav,
        cache_root=CACHE_DIR,
        model=use_model,
        device=use_device,
    )
    t2 = time.perf_counter()

    out_stems: dict[str, str] = {}
    for k, p in stems_paths.items():
        key = str(k).strip().lower()
        out_p = OUT_DIR / f"stems.{in_path.stem}.{job_id}.{key}.wav"
        shutil.copyfile(str(p), str(out_p))
        out_stems[key] = str(out_p)

    t_extra0 = time.perf_counter()
    extra_created: list[str] = []

    drums_path = out_stems.get("drums")
    if drums_path:
        try:
            y_drums, _ = load_audio(drums_path, sr=sr)

            kick = _fft_bandpass(y_drums, sr, None, 140.0)
            snare = _fft_bandpass(y_drums, sr, 140.0, 2500.0)
            hats = _fft_bandpass(y_drums, sr, 2500.0, None)

            kick_p = OUT_DIR / f"stems.{in_path.stem}.{job_id}.kick.wav"
            snare_p = OUT_DIR / f"stems.{in_path.stem}.{job_id}.snare.wav"
            hats_p = OUT_DIR / f"stems.{in_path.stem}.{job_id}.hats.wav"

            save_audio(kick_p, kick, sr)
            save_audio(snare_p, snare, sr)
            save_audio(hats_p, hats, sr)

            out_stems["kick"] = str(kick_p)
            out_stems["snare"] = str(snare_p)
            out_stems["hats"] = str(hats_p)

            extra_created = ["kick", "snare", "hats"]
        except Exception:
            extra_created = []

    t_extra1 = time.perf_counter()

    t3 = time.perf_counter()
    return {
        "ok": True,
        "job_id": job_id,
        "input_file": str(in_path.name),
        "sr": sr,
        "demucs": {"model": use_model, "device": use_device},
        "output_stems": out_stems,
        "extras": {
            "drums_split": {
                "enabled": True,
                "created": extra_created,
                "bands_hz": {"kick": [0, 140], "snare": [140, 2500], "hats": [2500, None]},
            }
        },
        "timings_sec": {
            "decode": float(t1 - t0),
            "demucs": float(t2 - t1),
            "extras": float(t_extra1 - t_extra0),
            "save": float(t3 - t2),
            "total": float(t3 - t0),
        },
        "errors": [],
    }