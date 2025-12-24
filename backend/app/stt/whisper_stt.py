from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import json
import threading
import whisper
import torch

_MODEL_CACHE: dict[tuple[str, str], object] = {}
_MODEL_LOCK = threading.Lock()

@dataclass
class TranscriptResult:
    text: str
    segments: list[dict]
    words: list[dict]
    device: str
    model_name: str
    word_timestamps: bool
    language: str | None

def _get_model(model_name: str, device: str):
    key = (model_name, device)
    with _MODEL_LOCK:
        m = _MODEL_CACHE.get(key)
        if m is None:
            m = whisper.load_model(model_name, device=device)
            _MODEL_CACHE[key] = m
        return m

def transcribe(
    audio_path: str | Path,
    model_name: str,
    *,
    device: str | None = None,
    word_timestamps: bool = False,
    language: str | None = None,
) -> TranscriptResult:
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = _get_model(model_name, dev)
    use_fp16 = dev == "cuda"

    lang = None
    if language is not None:
        s = str(language).strip().lower()
        if s and s != "auto":
            lang = s

    result = model.transcribe(
        str(audio_path),
        fp16=use_fp16,
        word_timestamps=word_timestamps,
        verbose=False,
        language=lang,
        task="transcribe",
    )

    text = (result.get("text") or "").strip()
    segments = result.get("segments") or []

    words: list[dict] = []
    if word_timestamps:
        for seg in segments:
            ws = seg.get("words") or []
            for w in ws:
                words.append(
                    {
                        "start": float(w.get("start", 0.0)),
                        "end": float(w.get("end", 0.0)),
                        "word": str(w.get("word", "")).strip(),
                    }
                )

    return TranscriptResult(
        text=text,
        segments=segments,
        words=words,
        device=dev,
        model_name=model_name,
        word_timestamps=word_timestamps,
        language=lang,
    )

def save_json(path: str | Path, obj: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def to_srt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000.0))
    h = ms // 3600000
    ms -= h * 3600000
    m = ms // 60000
    ms -= m * 60000
    s = ms // 1000
    ms -= s * 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def save_srt(path: str | Path, segments: list[dict]) -> None:
    lines: list[str] = []
    for i, seg in enumerate(segments, start=1):
        start = to_srt_time(float(seg.get("start", 0.0)))
        end = to_srt_time(float(seg.get("end", 0.0)))
        text = str(seg.get("text", "")).strip()
        lines.append(str(i))
        lines.append(f"{start} --> {end}")
        lines.append(text)
        lines.append("")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines), encoding="utf-8")