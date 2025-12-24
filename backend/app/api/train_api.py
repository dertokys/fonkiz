from __future__ import annotations
from pathlib import Path
import shutil
import uuid
import subprocess
import json
from fastapi import APIRouter, UploadFile, File, Form, HTTPException

import numpy as np
import torch

from app.core.config import settings
from app.core.paths import ensure_dirs, TRAIN_PAIRS_DIR, TRAIN_CKPT_DIR, CACHE_DIR
from app.ml.storage import new_pair_id, pair_dir, write_json, read_json, list_pairs
from app.ml.features import extract_features
from app.ml.params import PARAM_KEYS, clip_params
from app.ml.train_loop import train_model
from app.ml.predictor import predict_params
from app.audio.styles import get_style_dict

router = APIRouter(prefix="/train", tags=["train"])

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

def _ckpt_path() -> Path:
    return TRAIN_CKPT_DIR / "params_predictor.pt"

@router.get("/status")
def status():
    ensure_dirs()
    return {
        "ok": True,
        "pairs": len(list_pairs(TRAIN_PAIRS_DIR)),
        "checkpoint": str(_ckpt_path()),
        "checkpoint_exists": _ckpt_path().exists(),
    }

def _parse_params_json(params_json: str) -> dict | None:
    s = (params_json or "").strip()
    if not s:
        return None
    obj = json.loads(s)
    if not isinstance(obj, dict):
        return None
    out = {}
    for k in PARAM_KEYS:
        if k in obj:
            out[k] = float(obj[k])
    if not out:
        return None
    return out

@router.post("/add_pair")
def add_pair(
    original: UploadFile = File(...),
    target: UploadFile = File(...),
    style: str = Form(default="classic"),
    params_json: str = Form(default=""),
):
    ensure_dirs()

    if not original.filename or not target.filename:
        raise HTTPException(status_code=400, detail="Empty filename")

    pair_id = new_pair_id()
    pd = pair_dir(TRAIN_PAIRS_DIR, pair_id)
    pd.mkdir(parents=True, exist_ok=True)

    orig_path = pd / f"original{Path(original.filename).suffix.lower()}"
    targ_path = pd / f"target{Path(target.filename).suffix.lower()}"

    with orig_path.open("wb") as f:
        shutil.copyfileobj(original.file, f)
    with targ_path.open("wb") as f:
        shutil.copyfileobj(target.file, f)

    orig_wav = pd / "original.wav"
    targ_wav = pd / "target.wav"

    _ffmpeg_decode_to_wav(orig_path, orig_wav, settings.FONKIZ_DEFAULT_SR)
    _ffmpeg_decode_to_wav(targ_path, targ_wav, settings.FONKIZ_DEFAULT_SR)

    fitted = None
    try:
        fitted = _parse_params_json(params_json)
    except Exception:
        fitted = None

    if fitted is None:
        base = get_style_dict(style)
        fitted = {}
        for k in PARAM_KEYS:
            if k in base:
                fitted[k] = float(base[k])

    meta = {
        "pair_id": pair_id,
        "style": str(style),
        "original_file": orig_path.name,
        "target_file": targ_path.name,
        "original_wav": orig_wav.name,
        "target_wav": targ_wav.name,
        "fitted_params": fitted,
    }
    write_json(pd / "meta.json", meta)

    return {"ok": True, "pair_id": pair_id}

@router.post("/train_model")
def train_model_endpoint(
    epochs: int = Form(default=40),
    lr: float = Form(default=1e-3),
    batch_size: int = Form(default=32),
    resume: str = Form(default="on"),
):
    ensure_dirs()

    pair_ids = list_pairs(TRAIN_PAIRS_DIR)
    X_list = []
    Y_list = []

    for pid in pair_ids:
        pd = pair_dir(TRAIN_PAIRS_DIR, pid)
        meta_path = pd / "meta.json"
        if not meta_path.exists():
            continue
        meta = read_json(meta_path)
        fitted = meta.get("fitted_params")
        if not isinstance(fitted, dict):
            continue
        orig_wav = pd / str(meta["original_wav"])
        if not orig_wav.exists():
            continue

        x = extract_features(orig_wav, sr=settings.FONKIZ_DEFAULT_SR)
        y = np.array([float(fitted[k]) for k in PARAM_KEYS], dtype=np.float32)
        X_list.append(x)
        Y_list.append(y)

    if not X_list:
        raise HTTPException(status_code=400, detail="No fitted pairs found.")

    X = np.stack(X_list, axis=0).astype(np.float32)
    Y = np.stack(Y_list, axis=0).astype(np.float32)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = train_model(
        X,
        Y,
        ckpt_path=_ckpt_path(),
        epochs=int(epochs),
        lr=float(lr),
        batch_size=int(batch_size),
        device=dev,
        resume=((resume or "on").strip().lower() == "on"),
    )
    return res

@router.post("/predict")
def predict_endpoint(
    file: UploadFile = File(...),
):
    ensure_dirs()

    ckpt = _ckpt_path()
    if not ckpt.exists():
        raise HTTPException(status_code=400, detail="Checkpoint not found. Train model first.")

    suffix = Path(file.filename).suffix.lower() if file.filename else ".wav"
    tmp_in = CACHE_DIR / f"ml_pred.{uuid.uuid4().hex}{suffix}"
    with tmp_in.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    tmp_wav = CACHE_DIR / f"ml_pred.{uuid.uuid4().hex}.wav"
    _ffmpeg_decode_to_wav(tmp_in, tmp_wav, settings.FONKIZ_DEFAULT_SR)

    feat = extract_features(tmp_wav, sr=settings.FONKIZ_DEFAULT_SR)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    y = predict_params(feat, ckpt, device=dev)

    pred = {k: float(v) for k, v in zip(PARAM_KEYS, y)}
    pred = clip_params(pred)

    return {"ok": True, "params": pred, "checkpoint": str(ckpt)}