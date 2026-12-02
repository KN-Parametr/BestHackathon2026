"""Configuration, read from environment variables (and an optional .env file)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    upload_dir: Path = Path("./uploads")
    max_upload_mb: int = Field(2048, gt=0)
    jpeg_quality: int = Field(80, ge=1, le=100)
    queue_size: int = Field(4, ge=1)
    # Default is passthrough (NO detection) until the ml-pipeline API in src/ lands.
    pipeline_adapter: Literal["dlstreamer", "passthrough"] = "passthrough"
    # Path to a src/configs/*.yaml file, handed to the DL Streamer adapter as-is.
    pipeline_config: str | None = None
    # Optional directory added to sys.path so `import detection.api` works (e.g. the repo's src/).
    pipeline_src_path: str | None = None
    # Comma-separated origins, for local dev without the proxy. Empty disables CORS.
    cors_origins: str = ""
    max_sessions: int = Field(64, ge=1)

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
