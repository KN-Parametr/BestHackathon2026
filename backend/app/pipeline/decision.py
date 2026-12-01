"""Per-track temporal state and construction of the challenge result."""

from typing import Optional

from app.config import Settings
from app.pipeline.light_stage import FlashingLightAdapter
from app.pipeline.types import Frame
from app.schemas import FrameResult, Vehicle


def clamp_box(box, width: int, height: int) -> Optional[tuple[int, int, int, int]]:
    """Clamp to the frame; None when nothing valid remains (needs x_min < x_max and y_min < y_max)."""
    x1, y1, x2, y2 = box
    x_min = max(0, min(width, int(x1)))
    y_min = max(0, min(height, int(y1)))
    x_max = max(0, min(width, int(-(-x2 // 1))))
    y_max = max(0, min(height, int(-(-y2 // 1))))
    if x_min >= x_max or y_min >= y_max:
        return None
    return x_min, y_min, x_max, y_max


class Decider:
    def __init__(self, settings: Settings, adapter: FlashingLightAdapter):
        self._candidates = set(settings.candidate_classes)
        self._ttl = settings.track_ttl_frames
        self._adapter = adapter
        self._frame_index = 0
        self._last_seen: dict[int, int] = {}  # track_id -> frame index

    def process(self, frame: Frame) -> FrameResult:
        self._frame_index += 1
        vehicles = []
        for region in frame.regions:
            if region.label not in self._candidates:
                continue
            box = clamp_box(region.box, frame.width, frame.height)
            if box is None:
                continue
            if region.track_id is not None:
                self._last_seen[region.track_id] = self._frame_index
            x_min, y_min, x_max, y_max = box
            crop = frame.image[y_min:y_max, x_min:x_max]
            score = self._adapter.update(region.track_id, crop, box, frame.pts_ms)
            # Only the adapter's confirmation counts; YOLO's score is never used as the final confidence.
            if score is not None and score.confirmed:
                vehicles.append(Vehicle(confidence=min(1.0, max(0.0, score.confidence)), box_2d=box))
        self._prune()
        result = FrameResult(emergency_active=bool(vehicles), vehicles=vehicles)
        result.check_bounds(frame.width, frame.height)
        return result

    def _prune(self) -> None:
        for track_id in [t for t, seen in self._last_seen.items() if self._frame_index - seen > self._ttl]:
            del self._last_seen[track_id]
            self._adapter.forget(track_id)
