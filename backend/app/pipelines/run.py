from __future__ import annotations
from pathlib import Path
import inspect
import subprocess
import time
import uuid
import traceback
import json
from typing import Any, Callable

import numpy as np
import torch

from app.core.config import settings
from app.core.paths import OUT_DIR, CACHE_DIR
from app.audio.io import load_audio, save_audio
from app.audio.analysis import estimate_bpm_and_beats
from app.audio.styles import get_style_dict
from app.audio.separate_demucs import separate as demucs_separate
from app.audio.stems_mix import load_stem, align_stems, mix, apply_gain_db
from app.audio.stem_policy import stem_params_and_gain
from app.audio.loudness import normalize_to_lufs
from app.audio.weights import compute_mix_gains_db
from app.stt.whisper_stt import transcribe, save_json, save_srt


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


def _resolve_fonkify_callable(mod: Any) -> tuple[Callable[..., Any] | None, str | None]:
    candidates = [
        "fonkify",
        "fonkify_torch",
        "fonkify_gpu",
        "fonkify_cuda",
        "process",
        "process_audio",
        "process_track",
        "apply",
        "apply_fonk",
        "run",
        "run_fonk",
        "transform",
        "transform_audio",
        "convert",
        "convert_audio",
        "make_fonk",
        "make_fonk_torch",
    ]
    for name in candidates:
        fn = getattr(mod, name, None)
        if callable(fn):
            return fn, name
    cls = getattr(mod, "Fonkifier", None)
    if cls is not None:
        try:
            inst = cls()
            if callable(inst):
                return inst, "Fonkifier()"
        except Exception:
            pass
    return None, None


def _to_numpy_audio(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        y = x
    elif torch.is_tensor(x):
        y = x.detach().float().cpu().numpy()
    else:
        raise TypeError(f"Unsupported audio type: {type(x)}")

    y = np.asarray(y, dtype=np.float32)

    if y.ndim == 1:
        return np.stack([y, y], axis=0)

    if y.ndim == 2:
        if y.shape[0] == 2:
            return y
        if y.shape[1] == 2:
            return y.T

    raise ValueError(f"Unsupported audio shape: {y.shape}")


def _make_p_value(mod: Any, params: dict) -> Any:
    for cls_name in ["FonkParams", "Params", "FonkifyParams", "FonkizParams"]:
        cls = getattr(mod, cls_name, None)
        if cls is None:
            continue
        try:
            sig = inspect.signature(cls)
            allowed = set(sig.parameters.keys())
            kw = {k: v for k, v in params.items() if k in allowed}
            return cls(**kw)
        except Exception:
            continue
    return params


def _call_fonkify(
    fn: Callable[..., Any],
    y: np.ndarray,
    sr: int,
    bpm: float | None,
    params: dict,
    p_value: Any | None,
) -> Any:
    sig = inspect.signature(fn)
    pmap = sig.parameters
    params_list = list(pmap.values())

    has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params_list)

    name_sr = None
    name_bpm = None
    name_p = None

    for p in params_list:
        n = p.name
        if name_p is None and n in ("p", "params", "cfg", "config", "settings"):
            name_p = n
        if name_sr is None and n in ("sr", "sample_rate", "rate"):
            name_sr = n
        if name_bpm is None and n in ("bpm", "tempo"):
            name_bpm = n

    provided: set[str] = set()
    args: list[Any] = []
    kwargs: dict[str, Any] = {}

    args.append(y)
    if params_list:
        provided.add(params_list[0].name)

    positional_phase = True
    for p in params_list[1:]:
        if not positional_phase:
            continue
        if p.kind not in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            positional_phase = False
            continue

        val_set = False
        if name_p is not None and p.name == name_p and p_value is not None:
            args.append(p_value)
            provided.add(p.name)
            val_set = True
        elif name_sr is not None and p.name == name_sr:
            args.append(sr)
            provided.add(p.name)
            val_set = True
        elif bpm is not None and name_bpm is not None and p.name == name_bpm:
            args.append(float(bpm))
            provided.add(p.name)
            val_set = True
        elif p_value is None and p.name in params:
            args.append(params[p.name])
            provided.add(p.name)
            val_set = True

        if not val_set:
            positional_phase = False

    for p in params_list[1:]:
        if p.kind == inspect.Parameter.VAR_POSITIONAL or p.kind == inspect.Parameter.VAR_KEYWORD:
            continue
        if p.name in provided:
            continue

        if name_p is not None and p.name == name_p and p_value is not None:
            kwargs[p.name] = p_value
            provided.add(p.name)
            continue

        if name_sr is not None and p.name == name_sr:
            kwargs[p.name] = sr
            provided.add(p.name)
            continue

        if bpm is not None and name_bpm is not None and p.name == name_bpm:
            kwargs[p.name] = float(bpm)
            provided.add(p.name)
            continue

        if p_value is None and p.name in params:
            kwargs[p.name] = params[p.name]
            provided.add(p.name)
            continue

    if has_varkw and p_value is None:
        for k, v in params.items():
            if k in kwargs:
                continue
            if k in provided:
                continue
            kwargs[k] = v

    missing_required: list[str] = []
    for p in params_list:
        if p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if p.default is not inspect._empty:
            continue
        if p.name in provided:
            continue
        missing_required.append(p.name)

    if missing_required:
        raise TypeError(f"Missing required parameters: {missing_required}")

    return fn(*args, **kwargs)


def _parse_params_json(params_json: str) -> dict:
    s = (params_json or "").strip()
    if not s:
        return {}
    obj = json.loads(s)
    if not isinstance(obj, dict):
        return {}
    out: dict[str, float] = {}
    for k, v in obj.items():
        kk = str(k)
        if isinstance(v, (int, float)):
            out[kk] = float(v)
        elif isinstance(v, str):
            try:
                out[kk] = float(v.strip())
            except Exception:
                continue
    return out


def process_file(
    input_path: str,
    *,
    bpm: float | None = None,
    style: str = "classic",
    engine: str = "cpu",
    separate: str = "off",
    save_stems: str = "off",
    stt: str = "auto",
    word_timestamps: str = "auto",
    language: str = "auto",
    stt_source: str = "auto",
    params_json: str = "",
) -> dict:
    t0 = time.perf_counter()
    in_path = Path(input_path)
    job_id = uuid.uuid4().hex

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    decoded_wav = CACHE_DIR / f"{in_path.stem}.{job_id}.decoded.wav"
    try:
        _ffmpeg_decode_to_wav(in_path, decoded_wav, int(settings.FONKIZ_DEFAULT_SR))
        load_path = decoded_wav
        decoded_ok = True
    except Exception:
        load_path = in_path
        decoded_ok = False

    t_decode = time.perf_counter()

    y_mix, sr = load_audio(load_path, sr=int(settings.FONKIZ_DEFAULT_SR))
    t_load = time.perf_counter()

    params_style = get_style_dict(style)
    overrides = {}
    try:
        overrides = _parse_params_json(params_json)
    except Exception:
        overrides = {}

    if overrides:
        for k, v in overrides.items():
            params_style[str(k)] = float(v)

    used_params = dict(params_style)

    requested_engine = (engine or "cpu").strip().lower()
    sep_mode = (separate or "off").strip().lower()
    do_separate = sep_mode == "on"

    fn: Callable[..., Any] | None = None
    fn_name: str | None = None
    fx_mod: Any = None

    actual_engine = requested_engine
    actual_device = "cpu"
    errors: list[dict] = []

    if requested_engine == "gpu" and torch.cuda.is_available():
        try:
            from app.audio import fonkify_torch as ft
            f, name = _resolve_fonkify_callable(ft)
            if f is None:
                raise RuntimeError("No callable found in app.audio.fonkify_torch")
            fn = f
            fn_name = name
            fx_mod = ft
            actual_engine = "gpu"
            actual_device = "cuda"
        except Exception:
            errors.append({"stage": "gpu_fx_init", "traceback": traceback.format_exc()})
            fn = None
            fx_mod = None
            actual_engine = "cpu"
            actual_device = "cpu"

    if fn is None:
        from app.audio import fonkify as fc
        f = getattr(fc, "fonkify", None)
        if f is None or not callable(f):
            raise RuntimeError("fonkify() not found in app.audio.fonkify")
        fn = f
        fn_name = "fonkify"
        fx_mod = fc
        actual_engine = "cpu"
        actual_device = "cpu"

    used_bpm = float(bpm) if bpm is not None else None

    stems_info: dict[str, Any] = {"enabled": do_separate}
    stt_audio_path: str | Path | None = None
    processed_vocals_cache: Path | None = None

    t_fx0 = time.perf_counter()

    if do_separate:
        demucs_model = getattr(settings, "FONKIZ_DEMUCS_MODEL", "htdemucs")
        demucs_device = getattr(settings, "FONKIZ_DEMUCS_DEVICE", "auto")

        t_sep0 = time.perf_counter()
        stems_paths = demucs_separate(
            load_path,
            cache_root=CACHE_DIR,
            model=str(demucs_model),
            device=str(demucs_device),
        )
        t_sep1 = time.perf_counter()

        stems_info["model"] = str(demucs_model)
        stems_info["device"] = str(demucs_device)
        stems_info["paths"] = {k: str(v) for k, v in stems_paths.items()}
        stems_info["timing_sec"] = float(t_sep1 - t_sep0)

        stems_np = {k: load_stem(v, sr=sr) for k, v in stems_paths.items()}
        stems_np = align_stems(stems_np)

        if used_bpm is None:
            used_bpm, _ = estimate_bpm_and_beats(stems_np["drums"], sr)

        processed: dict[str, np.ndarray] = {}

        for stem_name, stem_y in stems_np.items():
            stem_params, _old_gain_db = stem_params_and_gain(params_style, stem_name)
            call_params = dict(stem_params)
            call_params.pop("target_lufs", None)

            sig = inspect.signature(fn)
            p_value = None
            if any(n in sig.parameters for n in ("p", "params", "cfg", "config", "settings")):
                p_value = _make_p_value(fx_mod, call_params)

            out = _call_fonkify(fn, stem_y, sr, used_bpm, call_params, p_value)
            processed[stem_name] = _to_numpy_audio(out)

        gains_db, gains_debug = compute_mix_gains_db(stems_np, processed, params_style)
        stems_info["mix_gains_db"] = {k: float(v) for k, v in gains_db.items()}
        stems_info["mix_debug"] = gains_debug

        y_out = mix(processed, gains_db)

        target_lufs = float(params_style.get("target_lufs", -9.5))
        y_out = normalize_to_lufs(y_out, sr, target_lufs)

        if (save_stems or "off").strip().lower() == "on":
            saved = {}
            for stem_name, stem_y in processed.items():
                gdb = float(gains_db.get(stem_name, 0.0))
                stem_to_save = apply_gain_db(stem_y, gdb)
                out_stem = OUT_DIR / f"{in_path.stem}.{job_id}.{stem_name}.wav"
                save_audio(out_stem, stem_to_save, sr)
                saved[stem_name] = str(out_stem)
            stems_info["saved"] = saved

        processed_vocals_cache = CACHE_DIR / f"{in_path.stem}.{job_id}.vocals_out.wav"
        save_audio(processed_vocals_cache, processed.get("vocals", stems_np["vocals"]), sr)

        stt_choice = (stt_source or "auto").strip().lower()
        if stt_choice == "auto":
            stt_choice = "vocals_in"

        if stt_choice == "vocals_in":
            stt_audio_path = stems_paths.get("vocals")
        elif stt_choice == "vocals_out":
            stt_audio_path = processed_vocals_cache
        else:
            stt_audio_path = None

    else:
        if used_bpm is None:
            used_bpm, _ = estimate_bpm_and_beats(y_mix, sr)

        call_params = dict(params_style)
        call_params.pop("target_lufs", None)

        sig = inspect.signature(fn)
        p_value = None
        if any(n in sig.parameters for n in ("p", "params", "cfg", "config", "settings")):
            p_value = _make_p_value(fx_mod, call_params)

        out = _call_fonkify(fn, y_mix, sr, used_bpm, call_params, p_value)
        y_out = _to_numpy_audio(out)

        target_lufs = float(params_style.get("target_lufs", -9.5))
        y_out = normalize_to_lufs(y_out, sr, target_lufs)

        stt_audio_path = None

    t_fx1 = time.perf_counter()

    out_audio = OUT_DIR / f"{in_path.stem}.{job_id}.fonk.wav"
    save_audio(out_audio, y_out, sr)
    t_save = time.perf_counter()

    stt_norm = (stt or "auto").strip().lower()
    wt_norm = (word_timestamps or "auto").strip().lower()
    lang_norm = str(language or "auto").strip().lower()

    has_cuda = torch.cuda.is_available()
    do_stt = (stt_norm == "on") or (stt_norm == "auto" and has_cuda)
    do_word_ts = (wt_norm == "on") or (wt_norm == "auto" and has_cuda)
    if not has_cuda:
        do_word_ts = False

    if stt_audio_path is None:
        stt_audio_path = out_audio

    out_json = OUT_DIR / f"{in_path.stem}.{job_id}.json"
    out_srt = OUT_DIR / f"{in_path.stem}.{job_id}.srt"

    payload: dict = {
        "job_id": job_id,
        "input_file": str(in_path.name),
        "decoded_with_ffmpeg": decoded_ok,
        "requested_engine": requested_engine,
        "engine": actual_engine,
        "device": actual_device,
        "fx_impl": f"{getattr(fx_mod, '__name__', 'unknown')}:{fn_name}",
        "sr": int(sr),
        "bpm": float(used_bpm),
        "style": str(style),
        "used_params": used_params,
        "separation": stems_info,
        "stt": {
            "enabled": bool(do_stt),
            "word_timestamps": bool(do_word_ts),
            "model": str(settings.FONKIZ_WHISPER_MODEL),
            "language": lang_norm,
            "source": (stt_source or "auto").strip().lower(),
        },
        "timings_sec": {
            "decode": float(t_decode - t0),
            "load": float(t_load - t_decode),
            "fx_and_mix": float(t_fx1 - t_fx0),
            "save": float(t_save - t_fx1),
        },
        "transcript": {
            "text": "",
            "segments": [],
            "words": [],
        },
        "errors": errors,
    }

    t_stt0 = time.perf_counter()
    if do_stt:
        try:
            tr = transcribe(
                stt_audio_path,
                str(settings.FONKIZ_WHISPER_MODEL),
                word_timestamps=do_word_ts,
                language=lang_norm,
            )
            payload["transcript"]["text"] = tr.text
            payload["transcript"]["segments"] = tr.segments
            payload["transcript"]["words"] = tr.words
            payload["stt"]["device"] = tr.device
        except Exception:
            payload["errors"].append({"stage": "stt", "traceback": traceback.format_exc()})

    t_stt1 = time.perf_counter()
    payload["timings_sec"]["stt"] = float(t_stt1 - t_stt0)
    payload["timings_sec"]["total"] = float(t_stt1 - t0)

    save_json(out_json, payload)
    save_srt(out_srt, payload["transcript"]["segments"])

    return {
        "job_id": job_id,
        "engine": actual_engine,
        "device": actual_device,
        "bpm": float(used_bpm),
        "style": str(style),
        "used_params": used_params,
        "output_audio": str(out_audio),
        "output_json": str(out_json),
        "output_srt": str(out_srt),
        "decoded_with_ffmpeg": decoded_ok,
        "timings_sec": payload["timings_sec"],
        "errors": payload["errors"],
        "separation": stems_info,
        "transcript": payload["transcript"],
    }