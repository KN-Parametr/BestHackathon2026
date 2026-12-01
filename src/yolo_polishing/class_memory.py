"""Class-agnostic association and per-vehicle class hysteresis."""
from dataclasses import dataclass
from math import isfinite


Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Detection:
    box: Box
    label: str
    confidence: float


@dataclass(frozen=True)
class MemoryConfig:
    class_memory_seconds: float = 1.0
    switch_seconds: float = 0.25
    locked_switch_seconds: float = 0.75
    override_seconds: float = 0.20
    emergency_release_seconds: float = 3.0
    switch_confidence: float = 0.80
    track_timeout: float = 0.50
    match_iou: float = 0.30
    hold_box_seconds: float = 0.0

    def __post_init__(self):
        if any(not isfinite(value) or value < 0 for value in vars(self).values()):
            raise ValueError("Memory options must be finite and nonnegative.")
        if not (0 < self.match_iou <= 1 and 0 <= self.switch_confidence <= 1):
            raise ValueError("Match IoU must be in (0, 1] and switch confidence in [0, 1].")
        if self.track_timeout <= 0 or self.hold_box_seconds > self.track_timeout:
            raise ValueError("Track timeout must be positive and cover the box-hold duration.")
        if self.locked_switch_seconds < self.switch_seconds:
            raise ValueError("Locked switch duration must be at least the initial switch duration.")


@dataclass
class Track:
    detection: Detection
    last_seen: float
    label: str
    class_since: float
    pending_label: str | None = None
    pending_since: float = 0.0
    strong_since: float | None = None

    def observe(self, detection: Detection, now: float, cfg: MemoryConfig) -> None:
        self.detection, self.last_seen = detection, now
        if detection.label == self.label:
            self.clear_pending()
            return
        if self.pending_label != detection.label:
            self.pending_label, self.pending_since = detection.label, now
            self.strong_since = None
        if self.label == "emergency_vehicle" and cfg.emergency_release_seconds > 0:
            if elapsed(now, self.pending_since, cfg.emergency_release_seconds):
                self.label, self.class_since = detection.label, now
                self.clear_pending()
            return
        if detection.confidence >= cfg.switch_confidence:
            if self.strong_since is None:
                self.strong_since = now
        else:
            self.strong_since = None
        # Determine lock status when the competing class first appears.
        locked = self.pending_since - self.class_since >= cfg.class_memory_seconds
        required = cfg.locked_switch_seconds if locked else cfg.switch_seconds
        strong = self.strong_since is not None and elapsed(now, self.strong_since, cfg.override_seconds)
        if strong or elapsed(now, self.pending_since, required):
            self.label, self.class_since = detection.label, now
            self.clear_pending()

    def clear_pending(self) -> None:
        self.pending_label = None
        self.strong_since = None


def elapsed(now: float, start: float, duration: float) -> bool:
    return now - start + 1e-9 >= duration


def iou(a: Box, b: Box) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    overlap = max(0, x2 - x1) * max(0, y2 - y1)
    union = a[2] * a[3] + b[2] * b[3] - overlap
    return overlap / union if union else 0.0


class ClassMemory:
    def __init__(self, config: MemoryConfig):
        self.config = config
        self.tracks: dict[int, Track] = {}
        self.next_id = 1
        self.previous_time: float | None = None

    def update(self, detections: list[Detection], now: float) -> list[tuple[int, Track, bool]]:
        if self.previous_time is not None and now < self.previous_time:
            self.tracks.clear()
        self.previous_time = now
        cfg = self.config
        self.tracks = {key: track for key, track in self.tracks.items()
                       if now - track.last_seen <= cfg.track_timeout}
        matches = sorted((
            (iou(track.detection.box, detection.box), key, index)
            for key, track in self.tracks.items() for index, detection in enumerate(detections)
        ), reverse=True)
        assigned: dict[int, int] = {}
        used: set[int] = set()
        for score, key, index in matches:
            if score < cfg.match_iou:
                break
            if key not in used and index not in assigned:
                assigned[index] = key
                used.add(key)
        visible = []
        for index, detection in enumerate(detections):
            key = assigned.get(index)
            if key is None:
                key = self.next_id
                self.next_id += 1
                self.tracks[key] = Track(detection, now, detection.label, now)
            else:
                self.tracks[key].observe(detection, now, cfg)
            used.add(key)
            visible.append((key, self.tracks[key], False))
        for key, track in self.tracks.items():
            if key not in used:
                track.clear_pending()
                if cfg.hold_box_seconds and now - track.last_seen <= cfg.hold_box_seconds:
                    visible.append((key, track, True))
        return visible
