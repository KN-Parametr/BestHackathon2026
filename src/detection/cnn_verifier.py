"""Small binary classifier and ROI verifier for YOLO detections."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms.functional import normalize, to_tensor

from .roi import Box, extract_roi


CLASSES = ("emergency", "other_vehicle")
EMERGENCY_NAMES = {"emergency", "emergency_vehicle", "ambulance", "police", "fire_truck", "firetruck"}


class VehicleCNN(nn.Sequential):
    def __init__(self) -> None:
        super().__init__(
            nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, len(CLASSES)),
        )


def build_classifier(architecture: str, *, pretrained: bool = False) -> nn.Module:
    if architecture == "vehicle_cnn":
        return VehicleCNN()
    if architecture == "resnet18":
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        model = resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
        return model
    raise ValueError(f"Unknown classifier architecture: {architecture}")


@dataclass(frozen=True)
class Letterbox:
    size: int
    architecture: str = "vehicle_cnn"

    def __call__(self, image: Image.Image) -> torch.Tensor:
        scale = self.size / max(image.size)
        dimensions = tuple(max(1, round(length * scale)) for length in image.size)
        fitted = image.convert("RGB").resize(dimensions, Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (self.size, self.size), (114, 114, 114))
        canvas.paste(fitted, ((self.size - fitted.width) // 2, (self.size - fitted.height) // 2))
        tensor = to_tensor(canvas)
        if self.architecture == "resnet18":
            tensor = normalize(tensor, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        return tensor


@dataclass(frozen=True)
class Detection:
    box: Box
    confidence: float


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class CNNVerifier:
    def __init__(self, checkpoint: Path, device: torch.device) -> None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if tuple(state["classes"]) != CLASSES:
            raise ValueError(f"Unexpected CNN classes: {state['classes']}")
        self.device = device
        architecture = state.get("architecture", "vehicle_cnn")
        self.transform = Letterbox(state["image_size"], architecture)
        self.margin = state["margin_px"]
        self.source_hashes = set(state["source_hashes"])
        self.model = build_classifier(architecture)
        self.model.load_state_dict(state["model"])
        self.model.to(device).eval()

    @torch.inference_mode()
    def scores(self, rgb: np.ndarray, detections: list[Detection]) -> list[float | None]:
        """Return emergency scores in input order. Invalid crops have no score."""
        scores: list[float | None] = [None] * len(detections)
        crops = []
        indices = []
        for index, detection in enumerate(detections):
            try:
                crop = extract_roi(rgb, detection.box, margin=self.margin)
            except ValueError:
                continue
            crops.append(self.transform(Image.fromarray(crop)))
            indices.append(index)
        for start in range(0, len(crops), 64):
            batch = torch.stack(crops[start:start + 64]).to(self.device)
            probabilities = self.model(batch).softmax(dim=1)[:, 0].cpu().tolist()
            for index, probability in zip(indices[start:start + 64], probabilities):
                scores[index] = probability
        return scores


def binary_metrics(tp: int, fp: int, fn: int) -> dict[str, int | float]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


class YOLOCNNPipeline:
    def __init__(
        self, yolo_checkpoint: Path, cnn_checkpoint: Path, device: torch.device,
        yolo_conf: float, cnn_conf: float, image_size: int,
    ) -> None:
        from ultralytics import YOLO

        if not yolo_checkpoint.is_file():
            raise FileNotFoundError(f"YOLO checkpoint does not exist: {yolo_checkpoint}")
        self.yolo = YOLO(str(yolo_checkpoint), task="detect")
        self.cnn = CNNVerifier(cnn_checkpoint, device)
        self.yolo_conf = yolo_conf
        self.cnn_conf = cnn_conf
        self.image_size = image_size
        self.device = str(device)
        self.class_ids = {index for index, name in self.yolo.names.items()
                          if name.casefold() in EMERGENCY_NAMES}
        if not self.class_ids:
            raise ValueError(f"YOLO checkpoint has no emergency-vehicle class: {self.yolo.names}")

    def predict(self, rgb: np.ndarray) -> tuple[list[Detection], list[Detection]]:
        """Return YOLO emergency candidates and the subset confirmed by the CNN."""
        result = self.yolo.predict(
            Image.fromarray(rgb), conf=self.yolo_conf, imgsz=self.image_size, device=self.device, verbose=False,
        )[0]
        candidates = [
            Detection(tuple(row[:4]), row[4])
            for row in result.boxes.data.cpu().tolist()
            if int(row[5]) in self.class_ids
        ]
        confirmed = [
            detection for detection, score in zip(candidates, self.cnn.scores(rgb, candidates))
            if score is not None and score >= self.cnn_conf
        ]
        return candidates, confirmed
