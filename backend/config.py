"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path
from typing import Set

from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings for TruthTrace AI."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "TruthTrace AI"
    app_env: str = "development"
    app_host: str = "127.0.0.1"
    app_port: int = 8000
    debug: bool = False

    database_url: str = f"sqlite:///{(BASE_DIR / 'storage' / 'truthtrace.db').as_posix()}"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"
    ollama_timeout_seconds: int = 300

    max_upload_size_mb: int = 100
    video_max_sampled_frames: int = 8
    agent_timeout_seconds: int = 60
    audio_agent_timeout_seconds: int = 1800
    agent_max_retries: int = 1
    max_audio_analysis_hours: float = 4.0
    audio_transcription_max_seconds: int = 60

    source_fetch_timeout_seconds: int = 12
    enable_public_search: bool = False
    api_access_token: str = ""

    @property
    def base_dir(self) -> Path:
        return BASE_DIR

    @property
    def storage_dir(self) -> Path:
        return BASE_DIR / "storage"

    @property
    def evidence_dir(self) -> Path:
        return self.storage_dir / "evidence"

    @property
    def analysis_dir(self) -> Path:
        return self.storage_dir / "analysis"

    @property
    def reports_dir(self) -> Path:
        return self.storage_dir / "reports"

    @property
    def temporary_dir(self) -> Path:
        return self.storage_dir / "temporary"

    @property
    def backups_dir(self) -> Path:
        return self.storage_dir / "backups"

    @property
    def frontend_dir(self) -> Path:
        return BASE_DIR / "frontend"

    @property
    def templates_dir(self) -> Path:
        return self.frontend_dir / "templates"

    @property
    def static_dir(self) -> Path:
        return self.frontend_dir / "static"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def allowed_image_extensions(self) -> Set[str]:
        return {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

    @property
    def allowed_video_extensions(self) -> Set[str]:
        return {".mp4", ".mov", ".avi", ".mkv", ".webm"}

    @property
    def allowed_audio_extensions(self) -> Set[str]:
        return {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac"}

    def ensure_directories(self) -> None:
        """Create required runtime storage directories."""
        for folder in (
            self.storage_dir,
            self.evidence_dir,
            self.analysis_dir,
            self.reports_dir,
            self.temporary_dir,
            self.backups_dir,
        ):
            folder.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
