"""Video file input: path validation and the default pipeline factory."""

from pathlib import Path

from app.config import Settings
from app.pipeline.opencv_pipeline import OpenCvPipeline
from app.pipeline.types import FramePipeline, PipelineError


def validate_video_path(path: str) -> Path:
    video = Path(path)
    if not video.exists():
        raise PipelineError("file_not_found", f"File does not exist: {path}")
    if not video.is_file():
        raise PipelineError("not_a_file", f"Not a regular file: {path}")
    if video.suffix.lower() != ".mp4":
        raise PipelineError("unsupported_extension", f"Expected an .mp4 file: {path}")
    try:
        with video.open("rb") as handle:
            first = handle.read(1)
    except OSError as error:
        raise PipelineError("unreadable", f"Cannot read file: {error}") from error
    if not first:
        raise PipelineError("empty_video", f"File is empty: {path}")
    return video


def create_pipeline(path: str, settings: Settings) -> FramePipeline:
    """Default pipeline factory: validates the path, then picks the frame source by settings.pipeline."""
    video = str(validate_video_path(path))
    if settings.pipeline == "dlstreamer":
        from app.pipeline.gst_pipeline import GstPipeline  # lazy: keeps GStreamer optional

        return GstPipeline(video, settings)
    return OpenCvPipeline(video)
