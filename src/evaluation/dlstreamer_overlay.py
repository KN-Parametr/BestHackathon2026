"""Draw comparison boxes from the same DL Streamer metadata used in the report."""

import json


EMERGENCY = "emergency_vehicle"
OTHER = "other_vehicle"
VEHICLES = {EMERGENCY, OTHER}


def detection_label(obj):
    return obj.get("label") or obj.get("roi_type") or obj.get("detection", {}).get("label")


def classifier_label(obj):
    return _find_classifier_label({key: value for key, value in obj.items() if key != "label"})


def _find_classifier_label(value):
    """Classifiers appear as nested attributes in DL Streamer object JSON."""
    if isinstance(value, dict):
        if value.get("label") in ("emergency", "other_vehicle"):
            return value["label"]
        for key, child in value.items():
            if key != "detection" and (label := _find_classifier_label(child)):
                return label
    elif isinstance(value, list):
        for child in value:
            if label := _find_classifier_label(child):
                return label
    return None


def final_label(obj, classify: bool) -> str | None:
    if classify:
        return classifier_label(obj)
    return "emergency" if detection_label(obj) == EMERGENCY else OTHER


def draw_overlay(frame, title: str, classify: bool) -> bool:
    import cv2
    from gi.repository import Gst

    messages = frame.messages()
    if not messages:
        raise RuntimeError("Missing DL Streamer frame metadata for overlay.")
    objects = json.loads(messages[-1]).get("objects", [])
    with frame.data(Gst.MapFlags.READ | Gst.MapFlags.WRITE) as pixels:
        height, width = pixels.shape[:2]
        cv2.putText(pixels, title, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 0), 4)
        cv2.putText(pixels, title, (12, 27), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 1)
        for obj in objects:
            if detection_label(obj) not in VEHICLES:
                continue
            label = final_label(obj, classify)
            color = {"emergency": (0, 0, 255), OTHER: (0, 210, 0)}.get(label, (170, 170, 170))
            x, y = obj["x"], obj["y"]
            right = min(width - 1, x + obj["w"])
            bottom = min(height - 1, y + obj["h"])
            cv2.rectangle(pixels, (x, y), (right, bottom), color, 2)
            cv2.putText(pixels, label or "unclassified", (x, max(20, y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, .55, color, 2)
    return True


def show_yolo(frame) -> bool:
    return draw_overlay(frame, "YOLO", False)


def show_cnn(frame) -> bool:
    return draw_overlay(frame, "YOLO + CNN", True)


def show_resnet18(frame) -> bool:
    return draw_overlay(frame, "YOLO + ResNet-18", True)
