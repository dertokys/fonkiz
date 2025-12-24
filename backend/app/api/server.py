from __future__ import annotations
from pathlib import Path
import shutil
import uuid
import traceback

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.staticfiles import StaticFiles

from app.core.paths import ensure_dirs, IN_DIR, OUT_DIR
from app.pipelines.run import process_file

from app.api.train_api import router as train_router
from app.api.beat_api import router as beat_router
from app.api.stems_api import router as stems_router
from app.api.jobs_api import router as jobs_router
from app.api.fx_api import router as fx_router

app = FastAPI(title="Fonkiz Backend", version="0.9.0")

ensure_dirs()
app.mount("/out", StaticFiles(directory=str(OUT_DIR)), name="out")

app.include_router(train_router)
app.include_router(beat_router)
app.include_router(stems_router)
app.include_router(jobs_router)
app.include_router(fx_router)

@app.get("/health")
def health():
    return {"ok": True}


@app.post("/fonk")
def fonk(
    request: Request,
    file: UploadFile = File(...),
    bpm: float | None = Form(default=None),
    style: str = Form(default="classic"),
    engine: str = Form(default="cpu"),
    separate: str = Form(default="off"),
    save_stems: str = Form(default="off"),
    stt: str = Form(default="auto"),
    word_timestamps: str = Form(default="auto"),
    language: str = Form(default="auto"),
    stt_source: str = Form(default="auto"),
    params_json: str = Form(default=""),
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

        result = process_file(
            str(dst),
            bpm=bpm,
            style=style,
            engine=engine,
            separate=separate,
            save_stems=save_stems,
            stt=stt,
            word_timestamps=word_timestamps,
            language=language,
            stt_source=stt_source,
            params_json=params_json,
        )

        base = str(request.base_url).rstrip("/")
        audio_name = Path(result["output_audio"]).name
        json_name = Path(result["output_json"]).name
        srt_name = Path(result["output_srt"]).name

        result["download_audio_url"] = f"{base}/out/{audio_name}"
        result["download_json_url"] = f"{base}/out/{json_name}"
        result["download_srt_url"] = f"{base}/out/{srt_name}"

        return result

    except Exception as e:
        print("ERROR in /fonk", flush=True)
        print(traceback.format_exc(), flush=True)
        raise HTTPException(status_code=500, detail=str(e))