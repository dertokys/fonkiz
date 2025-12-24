from pydantic import BaseModel, Field

class FonkRequest(BaseModel):
    bpm: float | None = Field(default=None, ge=40, le=200)
    style: str | None = Field(default="classic")

class FonkResponse(BaseModel):
    job_id: str
    style: str
    input_path: str
    output_audio: str
    output_json: str
    output_srt: str
    sr: int
    params: dict
    analysis: dict
    transcript: dict
    download_audio_url: str
    download_json_url: str
    download_srt_url: str