"""Build the challenge result object from confirmed vehicles only.

The challenge object itself is fixed:
    {"emergency_active": bool, "vehicles": [{"confidence": float, "box_2d": [x1, y1, x2, y2]}]}
(optional ``lightbar_box_2d`` is only added when a real estimate is supplied).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class ConfirmedVehicle:
    box: tuple[float, float, float, float]  # original-frame pixels, x1 y1 x2 y2 (floats ok)
    det_conf: float                         # detector confidence of the vehicle box
    mean_score: float                       # mean emergency score over the track window
    lightbar_box: tuple[float, float, float, float] | None = None


def clamp_box(box: Sequence[float], width: int, height: int) -> list[int] | None:
    """Clamp a float xyxy box to the frame and round to ints.

    Returns None if the box is degenerate after clamping (must satisfy
    0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height).
    """
    x1, y1, x2, y2 = (float(v) for v in box)
    x1 = max(0, min(width, int(round(x1))))
    x2 = max(0, min(width, int(round(x2))))
    y1 = max(0, min(height, int(round(y1))))
    y2 = max(0, min(height, int(round(y2))))
    if x1 >= x2 or y1 >= y2:
        return None
    return [x1, y1, x2, y2]


def combine_confidence(det_conf: float, mean_score: float) -> float:
    """End-to-end confidence = detection confidence x mean emergency score over the window.

    Both factors are in [0, 1], so the product is too. The temporal decision itself
    (N of last M) gates whether a vehicle is reported at all.
    """
    return round(min(1.0, max(0.0, float(det_conf))) * min(1.0, max(0.0, float(mean_score))), 4)


def build_result(vehicles: Sequence[ConfirmedVehicle], width: int, height: int) -> dict:
    out = []
    for v in vehicles:
        box = clamp_box(v.box, width, height)
        if box is None:
            continue
        item = {"confidence": combine_confidence(v.det_conf, v.mean_score), "box_2d": box}
        if v.lightbar_box is not None:
            lb = clamp_box(v.lightbar_box, width, height)
            if lb is not None:
                item["lightbar_box_2d"] = lb
        out.append(item)
    return {"emergency_active": bool(out), "vehicles": out}
