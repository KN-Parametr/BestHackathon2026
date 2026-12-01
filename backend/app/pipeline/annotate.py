"""Draw confirmed vehicles and pipeline FPS, then encode JPEG."""

from typing import Optional, Sequence

import cv2
import numpy as np

from app.pipeline.types import PipelineError, Region
from app.schemas import FrameResult

_RED = (0, 0, 255)
_WHITE = (255, 255, 255)
_RAW = (255, 160, 0)  # debug overlay: raw YOLO detections (blue-ish in BGR)


def annotate_jpeg(image: np.ndarray, result: FrameResult, pipeline_fps: float, quality: int,
                  raw_regions: Optional[Sequence[Region]] = None) -> bytes:
    """`raw_regions` is a debug overlay of unconfirmed detections; it never affects the JSON result."""
    canvas = image.copy()
    for region in raw_regions or ():
        x1, y1, x2, y2 = (int(v) for v in region.box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), _RAW, 2)
        tag = f"{region.label} {region.confidence:.2f}" + (f" #{region.track_id}" if region.track_id is not None else "")
        cv2.putText(canvas, tag, (x1, min(canvas.shape[0] - 6, y2 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _RAW, 1)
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
