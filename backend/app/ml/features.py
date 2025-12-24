from __future__ import annotations
from pathlib import Path
import numpy as np
import librosa

from app.audio.io import load_audio

def extract_features(audio_path: str | Path, sr: int) -> np.ndarray:
    y, _ = load_audio(audio_path, sr=sr)
    mono = 0.5 * (y[0] + y[1])

    rms = librosa.feature.rms(y=mono)[0]
    zcr = librosa.feature.zero_crossing_rate(y=mono)[0]
    cent = librosa.feature.spectral_centroid(y=mono, sr=sr)[0]
    roll = librosa.feature.spectral_rolloff(y=mono, sr=sr, roll_percent=0.85)[0]
    mfcc = librosa.feature.mfcc(y=mono, sr=sr, n_mfcc=13)

    feat = np.concatenate(
        [
            np.array([rms.mean(), rms.std()], dtype=np.float32),
            np.array([zcr.mean(), zcr.std()], dtype=np.float32),
            np.array([cent.mean(), cent.std()], dtype=np.float32),
            np.array([roll.mean(), roll.std()], dtype=np.float32),
            mfcc.mean(axis=1).astype(np.float32),
            mfcc.std(axis=1).astype(np.float32),
        ],
        axis=0,
    )
    return feat.astype(np.float32)