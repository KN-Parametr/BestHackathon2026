"""Use confirmed vehicle lights as context without modifying class memory."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

from yolo_polishing.class_memory import Detection

if TYPE_CHECKING:
    from tracking.strobe_detector import ActiveVehicle
EMERGENCY = "emergency_vehicle"
ORDINARY = "other_vehicle"


def is_verified_lightbar(vehicle: "ActiveVehicle", detection: Detection) -> bool:
    """Require independent blue strobe evidence near the detected vehicle roof."""
    lightbar = vehicle.lightbar_box_2d
    metrics = vehicle.metrics
    if lightbar is None or not (
        metrics.dominant_channel == "blue"
        and metrics.num_samples >= 12
        and metrics.blue_transitions >= 4
        and metrics.full_blue_p2p >= 0.20
        and metrics.band_rms >= 0.09
        and metrics.band_ratio >= 0.48
        and 2.0 <= metrics.dominant_hz <= 12.0
    ):
        return False
    x, y, width, height = detection.box
    center_x = (lightbar.x_min + lightbar.x_max) / 2
    center_y = (lightbar.y_min + lightbar.y_max) / 2
    return x <= center_x <= x + width and y - .02 * height <= center_y <= y + .42 * height


@dataclass(frozen=True)
class LightDecision:
    label: str
    emergency_score: float | None = None
    lights_confirmed: bool = False


def classify_with_lights(
    track_id: int,
    detection: Detection,
    memory_label: str,
    confirmed_ids: set[int],
    mode: str,
    penalty: float,
    threshold: float,
) -> LightDecision:
    if track_id in confirmed_ids:
        return LightDecision(EMERGENCY, lights_confirmed=True)
    if not confirmed_ids or memory_label != EMERGENCY:
        return LightDecision(memory_label)
    if mode == "hard":
        return LightDecision(ORDINARY, emergency_score=0.0)

    # The binary detector reports only the winning class score. A positive
    # score is available only when its latest detection was emergency.
    score = detection.confidence * penalty if detection.label == EMERGENCY else 0.0
    return LightDecision(EMERGENCY if score >= threshold else ORDINARY, emergency_score=score)
