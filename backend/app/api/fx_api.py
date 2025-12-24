from __future__ import annotations

from pathlib import Path
import shutil
import uuid
import traceback
import json

from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Request

from app.core.paths import ensure_dirs, IN_DIR
from app.pipelines.fx_transform import transform_fx

router = APIRouter(prefix="/fx", tags=["fx"])


@router.post("/transform")
def fx_transform(
    request: Request,
    file: UploadFile = File(...),

    preset: str = Form(default=""),
    effects_json: str = Form(default=""),

    target_lufs: float = Form(default=-9.5),
):
    ensure_dirs()

    if not file.filename:
        raise HTTPException(status_code=400, detail="Empty filename")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in [".wav", ".mp3", ".m4a", ".flac", ".ogg"]:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {suffix}")

    job_id = uuid.uuid4().hex
    dst = IN_DIR / f"{Path(file.filename).stem}.{job_id}{suffix}"

    try:
        with dst.open("wb") as f:
            shutil.copyfileobj(file.file, f)

        chain = None
        if effects_json.strip():
            obj = json.loads(effects_json)
            if not isinstance(obj, list):
                raise HTTPException(status_code=400, detail="effects_json must be a JSON array")
            chain = obj

        res = transform_fx(
            str(dst),
            preset=(preset.strip() or None),
            effects_chain=chain,
            target_lufs=float(target_lufs),
        )

        base = str(request.base_url).rstrip("/")
        audio_name = Path(res["output_audio"]).name
        res["download_audio_url"] = f"{base}/out/{audio_name}"
        return res

    except HTTPException:
        raise
    except Exception as e:
        print("ERROR in /fx/transform", flush=True)
        print(traceback.format_exc(), flush=True)
        raise HTTPException(status_code=500, detail=str(e))