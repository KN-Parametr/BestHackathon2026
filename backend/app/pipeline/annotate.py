"""Draw confirmed vehicles and pipeline FPS, then encode JPEG."""

import cv2
import numpy as np

from app.pipeline.types import PipelineError
from app.schemas import FrameResult

_RED = (0, 0, 255)
_WHITE = (255, 255, 255)


def annotate_jpeg(image: np.ndarray, result: FrameResult, pipeline_fps: float, quality: int) -> bytes:
    canvas = image.copy()
    for vehicle in result.vehicles:
        x_min, y_min, x_max, y_max = vehicle.box_2d
        cv2.rectangle(canvas, (x_min, y_min), (x_max - 1, y_max - 1), _RED, 3)
        cv2.putText(canvas, f"{vehicle.confidence:.2f}", (x_min, max(18, y_min - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, _RED, 2)
    cv2.putText(canvas, f"Pipeline FPS: {pipeline_fps:.1f}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, _WHITE, 3)
    cv2.putText(canvas, f"Pipeline FPS: {pipeline_fps:.1f}", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1)
    ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise PipelineError("encode_failed", "JPEG encoding failed")
    return encoded.tobytes()
