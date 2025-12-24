from __future__ import annotations
from pathlib import Path
import shutil
import uuid
import traceback

from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Request

from app.core.paths import ensure_dirs, IN_DIR
from app.pipelines.beat_transfer import transfer_beat

router = APIRouter(prefix="/beat", tags=["beat"])


@router.post("/transfer")
def beat_transfer_endpoint(
    request: Request,
    beat: UploadFile = File(...),
    target: UploadFile = File(...),

    demucs: str = Form(default="on"),
    target_lufs: float = Form(default=-9.5),
    demucs_model: str = Form(default=""),
    demucs_device: str = Form(default=""),

    stretch_backend: str = Form(default="auto"),
    fit_mode: str = Form(default="repeat"),
    n_fft: int = Form(default=2048),
    hop_length: int = Form(default=512),

    bpm_match_mode: str = Form(default="auto"),
    bpm_fold_min_k: int = Form(default=-3),
    bpm_fold_max_k: int = Form(default=3),
    bpm_ratio_weight: float = Form(default=1.0),
    bpm_fold_penalty: float = Form(default=0.15),
    stretch_min: float = Form(default=0.70),
    stretch_max: float = Form(default=1.45),

    tempo_warp_mode: str = Form(default="auto"),
    beatmap_map_mode: str = Form(default="scale"),
    beatmap_xfade_ms: float = Form(default=10.0),
    beatmap_rate_smooth: float = Form(default=0.35),
    beatmap_rate_min: float = Form(default=0.70),
    beatmap_rate_max: float = Form(default=1.45),

    scope: str = Form(default="drums"),

    vocals_gain: float = Form(default=1.00),
    bass_gain: float = Form(default=1.00),
    other_gain: float = Form(default=0.95),
    target_drums_gain: float = Form(default=0.0),

    beat_vocals_gain: float = Form(default=0.0),
    beat_bass_gain: float = Form(default=1.00),
    beat_other_gain: float = Form(default=1.00),
    drums_gain: float = Form(default=1.15),

    mode: str = Form(default="grid16"),
    steps_per_beat: int = Form(default=4),
    guide_source: str = Form(default="target_drums"),

    adapt_strength: float = Form(default=0.75),
    max_eq_db: float = Form(default=9.0),
    eq_mode: str = Form(default="both"),

    gate_strength: float = Form(default=0.85),
    density_gamma: float = Form(default=1.0),
    high_gate_min: float = Form(default=0.20),

    env_attack_ms: float = Form(default=35.0),
    env_release_ms: float = Form(default=120.0),

    band_low_hz: float = Form(default=140.0),
    band_high_hz: float = Form(default=2500.0),

    analysis_hop_length: int = Form(default=512),

    key_match: str = Form(default="on"),
    key_match_mode: str = Form(default="chroma"),
    micro_align: str = Form(default="on"),
    micro_align_mode: str = Form(default="per_beat"),
    micro_align_max_shift_ms: float = Form(default=120.0),

    sidechain_duck_music: float = Form(default=0.20),
    sidechain_attack_ms: float = Form(default=8.0),
    sidechain_release_ms: float = Form(default=120.0),
    vocal_protect: float = Form(default=0.30),

    save_debug: str = Form(default="off"),
):
    ensure_dirs()

    if not beat.filename or not target.filename:
        raise HTTPException(status_code=400, detail="Empty filename")

    def _save(up: UploadFile) -> Path:
        suffix = Path(up.filename).suffix.lower()
        job = uuid.uuid4().hex
        p = IN_DIR / f"{Path(up.filename).stem}.{job}{suffix}"
        with p.open("wb") as f:
            shutil.copyfileobj(up.file, f)
        return p

    try:
        beat_path = _save(beat)
        target_path = _save(target)

        res = transfer_beat(
            str(beat_path),
            str(target_path),

            demucs=str(demucs),
            target_lufs=float(target_lufs),
            demucs_model=(demucs_model.strip() or None),
            demucs_device=(demucs_device.strip() or None),

            stretch_backend=str(stretch_backend),
            fit_mode=str(fit_mode),
            n_fft=int(n_fft),
            hop_length=int(hop_length),

            bpm_match_mode=str(bpm_match_mode),
            bpm_fold_min_k=int(bpm_fold_min_k),
            bpm_fold_max_k=int(bpm_fold_max_k),
            bpm_ratio_weight=float(bpm_ratio_weight),
            bpm_fold_penalty=float(bpm_fold_penalty),
            stretch_min=float(stretch_min),
            stretch_max=float(stretch_max),

            tempo_warp_mode=str(tempo_warp_mode),
            beatmap_map_mode=str(beatmap_map_mode),
            beatmap_xfade_ms=float(beatmap_xfade_ms),
            beatmap_rate_smooth=float(beatmap_rate_smooth),
            beatmap_rate_min=float(beatmap_rate_min),
            beatmap_rate_max=float(beatmap_rate_max),

            scope=str(scope),

            vocals_gain=float(vocals_gain),
            bass_gain=float(bass_gain),
            other_gain=float(other_gain),
            target_drums_gain=float(target_drums_gain),

            beat_vocals_gain=float(beat_vocals_gain),
            beat_bass_gain=float(beat_bass_gain),
            beat_other_gain=float(beat_other_gain),
            drums_gain=float(drums_gain),

            mode=str(mode),
            steps_per_beat=int(steps_per_beat),
            guide_source=str(guide_source),

            adapt_strength=float(adapt_strength),
            max_eq_db=float(max_eq_db),
            eq_mode=str(eq_mode),

            gate_strength=float(gate_strength),
            density_gamma=float(density_gamma),
            high_gate_min=float(high_gate_min),

            env_attack_ms=float(env_attack_ms),
            env_release_ms=float(env_release_ms),

            band_low_hz=float(band_low_hz),
            band_high_hz=float(band_high_hz),

            analysis_hop_length=int(analysis_hop_length),

            key_match=str(key_match),
            key_match_mode=str(key_match_mode),
            micro_align=str(micro_align),
            micro_align_mode=str(micro_align_mode),
            micro_align_max_shift_ms=float(micro_align_max_shift_ms),

            sidechain_duck_music=float(sidechain_duck_music),
            sidechain_attack_ms=float(sidechain_attack_ms),
            sidechain_release_ms=float(sidechain_release_ms),
            vocal_protect=float(vocal_protect),

            save_debug=str(save_debug),
        )

        base = str(request.base_url).rstrip("/")
        audio_name = Path(res["output_audio"]).name
        res["download_audio_url"] = f"{base}/out/{audio_name}"

        dbg = res.get("debug_outputs") or {}
        if isinstance(dbg, dict) and dbg:
            urls: dict[str, str] = {}
            for k, p in dbg.items():
                try:
                    urls[str(k)] = f"{base}/out/{Path(str(p)).name}"
                except Exception:
                    continue
            res["debug_outputs_urls"] = urls

        return res

    except Exception as e:
        print("ERROR in /beat/transfer", flush=True)
        print(traceback.format_exc(), flush=True)
        raise HTTPException(status_code=500, detail=str(e))