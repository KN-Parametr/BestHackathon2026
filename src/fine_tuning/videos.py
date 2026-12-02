"""Generate held-out overlays and an auditable false-alarm track inventory."""

import json

import cv2
import numpy as np

from yolo_polishing.class_memory import ClassMemory, Detection, MemoryConfig


def video_comparison(models, video, output, cfg):
    cap = cv2.VideoCapture(str(video))
    width, height, fps = (cap.get(key) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS))
    if not cap.isOpened() or min(width, height, fps) <= 0:
        cap.release()
        raise ValueError(f"Unreadable video: {video}")
    partial = output.with_name(output.stem + ".partial.mp4")
    size = (int(width) * len(models), int(height))
    writer = cv2.VideoWriter(str(partial), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        cap.release()
        writer.release()
        raise OSError(f"Could not write {output}")
    evidence = output.parent / (output.stem + "-tracks")
    evidence.mkdir(exist_ok=True)
    trackers = {name: ClassMemory(MemoryConfig(track_timeout=.5, match_iou=.25)) for name in models}
    events = {name: {} for name in models}
    frames = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            panels = []
            for name, model in models.items():
                result = model.predict(frame, conf=cfg["validation_confidence"], imgsz=cfg["train"]["imgsz"],
                                       device=cfg["device"], verbose=False)[0]
                panel = result.plot()
                cv2.putText(panel, name, (12, 35), cv2.FONT_HERSHEY_SIMPLEX, .9, (255, 255, 255), 2)
                panels.append(panel)
                detections = [
                    Detection((int(x1), int(y1), max(1, int(x2-x1)), max(1, int(y2-y1))),
                              result.names[int(label)], score)
                    for x1, y1, x2, y2, score, label in result.boxes.data.cpu().tolist()
                ]
                for key, track, _ in trackers[name].update(detections, frames / fps):
                    hit = track.detection
                    if hit.label != "emergency_vehicle":
                        continue
                    event = events[name].setdefault(key, dict(first_frame=frames, peak_score=-1, frames=0))
                    event["last_frame"] = frames
                    event["frames"] += 1
                    if hit.confidence > event["peak_score"]:
                        filename = f"{name}-{key}.jpg"
                        event.update(peak_score=hit.confidence, peak_frame=frames, preview=filename)
                        x, y, w, h = hit.box
                        preview = frame.copy()
                        cv2.rectangle(preview, (x, y), (x+w, y+h), (0, 0, 255), 2)
                        if not cv2.imwrite(str(evidence / filename), preview):
                            raise OSError(f"Could not write {filename}")
            writer.write(np.hstack(panels))
            frames += 1
    finally:
        writer.release()
        cap.release()
    if not frames or not readable_video(partial):
        raise ValueError(f"Comparison produced no readable frames: {output}")
    (evidence / "events.json").write_text(json.dumps(dict(seconds=frames/fps, models=events), indent=2))
    partial.replace(output)


def readable_video(path):
    if not path.is_file():
        return False
    cap = cv2.VideoCapture(str(path))
    try:
        return cap.read()[0]
    finally:
        cap.release()


def audited_rates(project, sources, audit_file):
    audit = json.loads(audit_file.read_text()) if audit_file.is_file() else {}
    totals = {}
    for source in sources:
        identifier = source["id"]
        ledger = project / (identifier + "-tracks") / "events.json"
        if source["split"] != "test" or not ledger.is_file():
            continue
        data = json.loads(ledger.read_text())
        for model, events in data["models"].items():
            stats = totals.setdefault(model, dict(seconds=0, ordinary=0, emergency=0, background=0, unknown=0))
            stats["seconds"] += data["seconds"]
            labels = audit.get(identifier, {}).get(model, {})
            if set(labels) - set(events) or set(labels.values()) - {"ordinary", "emergency", "background", "unknown"}:
                raise ValueError(f"Unexpected track ID or audit label for {identifier}/{model}")
            for key in events:
                stats[labels.get(key, "unknown")] += 1
    return {
        model: {
            **stats,
            "false_alarms_per_minute": rate(stats) if not stats["unknown"] else None,
            "false_alarms_per_minute_bounds": [rate(stats), rate(stats, stats["unknown"])],
        }
        for model, stats in totals.items()
    }


def rate(stats, possible_false_alarms=0):
    return 60 * (stats["ordinary"] + stats["background"] + possible_false_alarms) / stats["seconds"]
