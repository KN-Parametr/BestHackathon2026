"""Frame -> envelope serialization (JPEG + base64 + contract validation)."""
from __future__ import annotations

import base64

import cv2
import numpy as np

from .adapters.base import FrameOutput
from .schemas import FrameEnvelope, validate_result


class SerializationError(RuntimeError):
    pass


def encode_jpeg_b64(frame: np.ndarray, quality: int) -> str:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise SerializationError("JPEG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def build_envelope(out: FrameOutput, pipeline_fps: float, quality: int) -> FrameEnvelope:
    """Validate the result against the contract and the frame size, then encode the image."""
    frame = out.annotated_frame
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
        raise SerializationError("annotated_frame must be a HxWx3 BGR numpy array")
    height, width = frame.shape[:2]
    try:
        result = validate_result(out.result, width, height)
    except ValueError as exc:  # pydantic.ValidationError subclasses ValueError
        raise SerializationError(f"Pipeline result violates the contract on frame {out.frame_id}: {exc}") from exc
    return FrameEnvelope(
        frame_id=out.frame_id,
        timestamp_ms=out.timestamp_ms,
        width=width,
        height=height,
        pipeline_fps=pipeline_fps,
        image=encode_jpeg_b64(frame, quality),
        result=result,
    )
