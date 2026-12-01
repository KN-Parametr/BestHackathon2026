"""Backend settings, read from environment variables (see compose.yaml)."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=None, extra="ignore", protected_namespaces=())

    # YOLO labels forwarded to the flashing-light stage.
    candidate_classes: list[str] = ["ambulance", "police", "fire_truck"]

    # Temporal state: a track unseen for this many frames is forgotten.
    track_ttl_frames: int = Field(15, ge=1)

    # Output and transport.
    jpeg_quality: int = Field(80, ge=1, le=100)
    queue_size: int = Field(3, ge=1)
    fps_window_seconds: float = Field(1.0, gt=0)
