"""Backend settings, read from environment variables (see compose.yaml)."""

from typing import Literal, Optional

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

    # Frame source: "opencv" (decode only, no detector) or "dlstreamer" (DL Streamer + YOLO, needs the Intel container).
    pipeline: Literal["opencv", "dlstreamer"] = "opencv"

    # Teammates' detector YAML (read via src/detection) and optional overrides of its device / threshold.
    detector_config: str = "/app/configs/stage_a_trained.yaml"
    device: Optional[str] = None  # CPU | GPU | NPU | AUTO
    detect_threshold: Optional[float] = Field(None, gt=0, le=1)

    # Debug overlay: also draw every YOLO detection (JSON still lists only confirmed vehicles).
    show_raw_detections: bool = False

    # Video upload (POST /videos). Files live at <upload_dir>/<video_id>.mp4 and expire after upload_ttl_hours.
    upload_dir: str = "/tmp/evd-uploads"
    upload_ttl_hours: float = Field(6, gt=0)
    max_upload_mb: int = Field(2048, ge=1)

    # Comma-separated allowed CORS origins. "*" is acceptable only because the service is local-only.
    cors_origins: str = "*"
