from __future__ import annotations
from pathlib import Path
import shutil
import uuid
import traceback

from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Request

from app.core.paths import ensure_dirs, IN_DIR
from app.pipelines.separate import separate_file

router = APIRouter(prefix="/stems", tags=["stems"])


@router.post("/separate")
def stems_separate_endpoint(
    request: Request,
    file: UploadFile = File(...),
    model: str = Form(default=""),
    device: str = Form(default=""),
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

        use_model = model.strip() if model.strip() else None
        use_device = device.strip() if device.strip() else None

        res = separate_file(str(dst), model=use_model, device=use_device)

        base = str(request.base_url).rstrip("/")
        out_urls: dict[str, str] = {}
        for k, p in (res.get("output_stems") or {}).items():
            out_urls[k] = f"{base}/out/{Path(p).name}"

        res["download_stems_urls"] = out_urls
        return res

    except Exception as e:
        print("ERROR in /stems/separate", flush=True)
        print(traceback.format_exc(), flush=True)
        raise HTTPException(status_code=500, detail=str(e))