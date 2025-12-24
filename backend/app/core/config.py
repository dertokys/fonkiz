from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]

DEFAULT_DATA_DIR = BACKEND_DIR / "data"
DEFAULT_CACHE_DIR = DEFAULT_DATA_DIR / "cache"
DEFAULT_TRAIN_DIR = DEFAULT_DATA_DIR / "train"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(BACKEND_DIR / ".env"), extra="ignore")

    FONKIZ_DATA_DIR: str = "data"
    FONKIZ_CACHE_DIR: str = "data/cache"
    FONKIZ_DEFAULT_SR: int = 44100
    FONKIZ_WHISPER_MODEL: str = "base"
    FONKIZ_DEMUCS_MODEL: str = "htdemucs"
    FONKIZ_DEMUCS_DEVICE: str = "auto"
    FONKIZ_TRAIN_DIR: str = "data/train"


settings = Settings()