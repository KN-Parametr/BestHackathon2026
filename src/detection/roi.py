"""Coordinate conversion and zero-copy cropping for NumPy images."""

import math
from collections.abc import Sequence
from numbers import Integral

import numpy as np


Box = tuple[float, float, float, float]
BoxInput = Sequence[float] | np.ndarray


def _coordinates(bbox: BoxInput) -> Box:
    if isinstance(bbox, (str, bytes)):
        raise ValueError("A bounding box must contain four numeric coordinates.")
    try:
        x1, y1, x2, y2 = (float(value) for value in bbox)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("A bounding box must contain four numeric coordinates.") from None
    if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
        raise ValueError("Bounding-box coordinates must be finite.")
    return x1, y1, x2, y2


def extract_roi(image: np.ndarray, bbox: BoxInput, *, margin: float = 0) -> np.ndarray:
    """Return a clipped view of a pixel xyxy box, with an optional margin in pixels."""
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array.")
    if image.ndim not in (2, 3) or not image.size:
        raise ValueError("Image must be a nonempty HW or HWC array.")
    height, width = image.shape[:2]
    x1, y1, x2, y2 = _coordinates(bbox)
    if x1 >= x2 or y1 >= y2:
        raise ValueError("Bounding box must have positive width and height.")
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("Margin must be finite and nonnegative.")
    if x2 + margin <= 0 or y2 + margin <= 0 or x1 - margin >= width or y1 - margin >= height:
        raise ValueError("Bounding box falls outside the image.")
    left = math.floor(max(0, x1 - margin))
    top = math.floor(max(0, y1 - margin))
    right = math.ceil(min(width, x2 + margin))
    bottom = math.ceil(min(height, y2 + margin))
    return image[top:bottom, left:right]


def yolo_to_xyxy(bbox: BoxInput, image_width: int, image_height: int) -> Box:
    """Convert normalized YOLO cx/cy/width/height into continuous pixel edges."""
    if any(not isinstance(size, Integral) or isinstance(size, bool) or size <= 0
           for size in (image_width, image_height)):
        raise ValueError("Image width and height must be positive integers.")
    x, y, width, height = _coordinates(bbox)
    if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
        raise ValueError("YOLO box coordinates must be normalized with positive dimensions.")
    return (
        (x - width / 2) * image_width,
        (y - height / 2) * image_height,
        (x + width / 2) * image_width,
        (y + height / 2) * image_height,
    )
