from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import uuid
import numpy as np

from app.core.paths import ensure_dirs, OUT_DIR
from app.core.config import settings
from app.audio.io import load_audio, save_audio
from app.audio.analysis import estimate_bpm_and_beats
from app.audio.styles import get_style
from app.audio.fonkify import fonkify, FonkParams
from app.audio.edit import slice_samples, apply_fade, crossfade_concat
from app.stt.whisper_stt import transcribe, save_json, save_srt

def _group_words(words: list[dict], max_gap_s: float = 0.25) -> list[tuple[float, float, list[dict]]]:
    groups: list[tuple[float, float, list[dict]]] = []
    cur: list[dict] = []
    for w in words:
        if not w.get("word"):
            continue
        if not cur:
            cur = [w]
            continue
        gap = float(w["start"]) - float(cur[-1]["end"])
        if gap > max_gap_s:
            groups.append((float(cur[0]["start"]), float(cur[-1]["end"]), cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        groups.append((float(cur[0]["start"]), float(cur[-1]["end"]), cur))
    return groups

def _energy_score(y_chunk: np.ndarray) -> float:
    if y_chunk.shape[1] == 0:
        return 0.0
    mono = 0.5 * (y_chunk[0] + y_chunk[1])
    rms = float(np.sqrt(np.mean(mono * mono) + 1e-9))
    return rms

def _variant_params(base: FonkParams, energy: float) -> FonkParams:
    p = FonkParams(**asdict(base))
    if energy < 0.06:
        p.drive = min(1.10, p.drive)
        p.lowpass_hz = min(p.lowpass_hz, 9500.0)
        p.duck_amount = min(p.duck_amount, 0.45)
        p.sub_level = min(p.sub_level, 0.16)
    elif energy > 0.12:
        p.drive = max(p.drive, 1.25)
        p.lowpass_hz = min(p.lowpass_hz, 11000.0)
        p.duck_amount = max(p.duck_amount, 0.55)
        p.sub_level = max(p.sub_level, 0.22)
    return p

def process_file_segmented(input_path: str, bpm: float | None = None, style: str | None = None) -> dict:
    ensure_dirs()
    sr = int(settings.FONKIZ_DEFAULT_SR)
    inp = Path(input_path)
    if not inp.exists():
        raise FileNotFoundError(str(inp))

    job_id = uuid.uuid4().hex
    out_audio = OUT_DIR / f"{inp.stem}.fonkseg.{job_id}.wav"
    out_json = OUT_DIR / f"{inp.stem}.fonkseg.{job_id}.json"
    out_srt = OUT_DIR / f"{inp.stem}.fonkseg.{job_id}.srt"

    y, _ = load_audio(inp, sr=sr)

    base_params = get_style(style)

    beats = None
    auto_bpm = None
    if bpm is None:
        auto_bpm, beats = estimate_bpm_and_beats(y, sr=sr, target_lo=70.0, target_hi=105.0)
        base_params.bpm = float(auto_bpm)
    else:
        base_params.bpm = float(bpm)

    tmp_for_stt = out_audio.with_suffix(".tmp.stt.wav")
    save_audio(tmp_for_stt, y, sr=sr)
    tr0 = transcribe(tmp_for_stt, model_name=settings.FONKIZ_WHISPER_MODEL)

    groups = _group_words(tr0.words, max_gap_s=0.25)
    chunks: list[np.ndarray] = []
    meta_chunks: list[dict] = []

    for (a, b, ws) in groups:
        pad = 0.06
        a2 = max(0.0, a - pad)
        b2 = min(y.shape[1] / sr, b + pad)

        y_chunk = slice_samples(y, a2, b2, sr=sr)
        e = _energy_score(y_chunk)
        p = _variant_params(base_params, e)

        y_proc = fonkify(y_chunk, sr=sr, p=p, beats=None)
        y_proc = apply_fade(y_proc, sr=sr, fade_ms=12.0)

        chunks.append(y_proc)
        meta_chunks.append(
            {
                "start": a2,
                "end": b2,
                "energy": e,
                "text": "".join([w["word"] for w in ws]).strip(),
                "params": asdict(p),
            }
        )

    y_out = crossfade_concat(chunks, sr=sr, xfade_ms=25.0)
    save_audio(out_audio, y_out, sr=sr)

    tr = transcribe(out_audio, model_name=settings.FONKIZ_WHISPER_MODEL)

    payload = {
        "job_id": job_id,
        "mode": "segmented",
        "style": (style or "classic"),
        "input_path": str(inp),
        "output_audio": str(out_audio),
        "output_json": str(out_json),
        "output_srt": str(out_srt),
        "sr": sr,
        "params_base": asdict(base_params),
        "analysis": {
            "auto_bpm": auto_bpm,
            "groups_count": len(groups),
        },
        "chunks": meta_chunks,
        "transcript": {
            "text": tr.text,
            "segments": tr.segments,
            "words": tr.words,
        },
    }
    save_json(out_json, payload)
    save_srt(out_srt, tr.segments)

    try:
        tmp_for_stt.unlink(missing_ok=True)
    except Exception:
        pass

    return payload