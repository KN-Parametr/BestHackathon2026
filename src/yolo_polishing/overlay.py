"""DL Streamer callback for raw or stabilized YOLO vehicle labels."""

import json

from yolo_polishing.class_memory import ClassMemory, Detection, MemoryConfig


COLORS = {"emergency_vehicle": (0, 0, 255), "other_vehicle": (0, 210, 0)}


class YoloOverlay:
    def __init__(self, display_threshold: float, memory_config: dict | None = None):
        self.display_threshold = display_threshold
        self.memory = ClassMemory(MemoryConfig(**memory_config)) if memory_config is not None else None

    def process_frame(self, frame) -> bool:
        import cv2
        from gi.repository import Gst

        messages = frame.messages()
        if not messages:
            raise RuntimeError("Missing YOLO frame metadata.")
        metadata = json.loads(messages[-1])
        detections = []
        for obj in metadata.get("objects", []):
            result = obj.get("detection", {})
            label = result.get("label") or obj.get("roi_type") or obj.get("label")
            if label in COLORS and obj["w"] > 0 and obj["h"] > 0:
                detections.append(Detection(
                    (obj["x"], obj["y"], obj["w"], obj["h"]), label, float(result["confidence"])
                ))
        if self.memory is not None:
            now = metadata["timestamp"] / 1e9
            visible = [(key, track.detection, track.label, held)
                       for key, track, held in self.memory.update(detections, now)]
        else:
            visible = [(None, detection, detection.label, False) for detection in detections]

        with frame.data(Gst.MapFlags.READ | Gst.MapFlags.WRITE) as pixels:
            title = "YOLO + class memory" if self.memory is not None else "YOLO"
            cv2.putText(pixels, title, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 4)
            cv2.putText(pixels, title, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 1)
            for key, detection, label, held in visible:
                if detection.confidence < self.display_threshold:
                    continue
                x, y, width, height = detection.box
                color = COLORS[label]
                cv2.rectangle(pixels, (x, y), (x + width, y + height), color, 1 if held else 2)
                text = f"{label} {detection.confidence:.0%}"
                if key is not None:
                    text = f"#{key} {text}"
                if held:
                    text += " [held]"
                cv2.putText(pixels, text, (x, max(20, y - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, color, 1)
        return True
