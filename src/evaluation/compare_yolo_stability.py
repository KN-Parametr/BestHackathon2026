"""Replay YOLO metadata and compare frame-wise and stable vehicle labels."""

import argparse
import json
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import mkdtemp

import cv2


@dataclass
class Track:
    box: tuple[int, int, int, int]
    seen_at: float
    votes: deque = field(default_factory=lambda: deque(maxlen=5))
    stable: bool = False
    ordinary_streak: int = 0
    raw: bool | None = None
    raw_changes: int = 0
    stable_changes: int = 0
    first_raw_alarm: float | None = None
    first_stable_alarm: float | None = None
    observations: int = 0

    def observe(self, emergency: bool, timestamp: float, release_streak: int) -> None:
        self.observations += 1
        self.votes.append(emergency)
        self.ordinary_streak = 0 if emergency else self.ordinary_streak + 1
        next_label = self.ordinary_streak < release_streak if self.stable else sum(self.votes) >= 2
        self.raw_changes += self.raw is not None and emergency != self.raw
        self.stable_changes += self.observations > 1 and next_label != self.stable
        self.raw = emergency
        self.stable = next_label
        if emergency and self.first_raw_alarm is None:
            self.first_raw_alarm = timestamp
        if self.stable and self.first_stable_alarm is None:
            self.first_stable_alarm = timestamp


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[0] + a[2], b[0] + b[2]), min(a[1] + a[3], b[1] + b[3])
    overlap = max(0, x2 - x1) * max(0, y2 - y1)
    union = a[2] * a[3] + b[2] * b[3] - overlap
    return overlap / union if union else 0.0


def update_tracks(tracks, objects, timestamp, release_streak):
    boxes = [(obj["x"], obj["y"], obj["w"], obj["h"]) for obj in objects]
    matches = sorted((
        (iou(track.box, box), track_id, index)
        for track_id, track in tracks.items() if timestamp - track.seen_at <= 0.5
        for index, box in enumerate(boxes)
    ), reverse=True)
    assigned = {}
    used = set()
    for overlap, track_id, index in matches:
        if overlap < 0.3:
            break
        if index not in assigned and track_id not in used:
            assigned[index] = track_id
            used.add(track_id)
    for index, (obj, box) in enumerate(zip(objects, boxes)):
        track_id = assigned.get(index)
        if track_id is None:
            track_id = len(tracks) + 1
            tracks[track_id] = Track(box, timestamp)
        track = tracks[track_id]
        track.box, track.seen_at = box, timestamp
        track.observe(obj.get("roi_type", obj.get("label")) == "emergency_vehicle", timestamp, release_streak)
        yield track_id, track


def draw(image, title, observations, stabilized):
    cv2.putText(image, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 4)
    cv2.putText(image, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 1)
    for track_id, track in observations:
        emergency = track.stable if stabilized else track.raw
        color = (0, 0, 255) if emergency else (0, 210, 0)
        x, y, w, h = track.box
        cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
        text = f"#{track_id} {'emergency' if emergency else 'other_vehicle'}"
        cv2.putText(image, text, (x, max(20, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)


def compare(video: Path, metadata: Path, output: Path, release_streak: int = 5) -> None:
    output.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="stability-", dir=output))
    run.chmod(0o755)
    capture = cv2.VideoCapture(str(video))
    writer = None
    tracks = {}
    labels = Counter()
    frames = 0
    try:
        if not capture.isOpened():
            raise ValueError(f"Unable to read {video}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            raise ValueError("Video frame rate is unavailable.")
        with metadata.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                message = json.loads(line)
                timestamp = message["timestamp"] / 1e9
                if abs(timestamp - frames / fps) > 0.75 / fps:
                    raise ValueError("Video and metadata timestamps do not match a constant-frame-rate input.")
                ok, frame = capture.read()
                if not ok:
                    raise ValueError("Metadata has more frames than the video.")
                if writer is None:
                    height, width = frame.shape[:2]
                    if (width, height) != (message["resolution"]["width"], message["resolution"]["height"]):
                        raise ValueError("Video and metadata resolutions differ.")
                    writer = cv2.VideoWriter(str(run / "porownanie.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (width * 2, height))
                    if not writer.isOpened():
                        raise ValueError("Unable to create the comparison MP4.")
                objects = [obj for obj in message.get("objects", [])
                           if obj.get("roi_type", obj.get("label")) in {"emergency_vehicle", "other_vehicle"}]
                observations = list(update_tracks(tracks, objects, timestamp, release_streak))
                labels["raw_emergency_boxes"] += sum(bool(track.raw) for _, track in observations)
                labels["stable_emergency_boxes"] += sum(track.stable for _, track in observations)
                left, right = frame.copy(), frame
                draw(left, "YOLO 0.50 - klatka po klatce", observations, False)
                draw(right, f"YOLO 0.50 - stabilizacja ID ({release_streak})", observations, True)
                writer.write(cv2.hconcat((left, right)))
                frames += 1
        if not frames or capture.read()[0]:
            raise ValueError("Frame counts differ between video and metadata.")
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    report = {
        "frames": frames, "release_streak": release_streak, **labels,
        "raw_color_changes": sum(track.raw_changes for track in tracks.values()),
        "stable_color_changes": sum(track.stable_changes for track in tracks.values()),
        "tracks": {track_id: {
            "observations": track.observations, "raw_changes": track.raw_changes,
            "stable_changes": track.stable_changes, "first_raw_alarm_s": track.first_raw_alarm,
            "first_stable_alarm_s": track.first_stable_alarm,
        } for track_id, track in tracks.items()},
    }
    (run / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(run)
    print({key: value for key, value in report.items() if key != "tracks"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--release-streak", type=int, default=5,
                        help="Consecutive ordinary detections required to clear an emergency label")
    args = parser.parse_args()
    if args.release_streak < 1:
        parser.error("--release-streak must be positive.")
    compare(args.video, args.metadata, args.output, args.release_streak)
