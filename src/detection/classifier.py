"""Stage 2 classifier on vehicle crops using the OpenVINO runtime (no torch / PIL needed).

Reproduces training preprocessing (detection/cnn_verifier.py::Letterbox): aspect-preserving
resize so that the longer side == image_size, centred on a (114,114,114) RGB canvas.
ImageNet mean/std normalisation and the softmax are inside the IR (see
scripts/export_classifier_to_openvino.py), so the input here is raw RGB 0..255.
"""

from __future__ import annotations

import logging
from typing import Sequence

import cv2
import numpy as np

from detection.errors import ModelNotFoundError, PipelineError
from detection.roi import extract_roi

log = logging.getLogger(__name__)
EMERGENCY_INDEX = 0  # CLASSES = ("emergency", "other_vehicle")


def letterbox_rgb(crop_rgb: np.ndarray, size: int, pad_value: int = 114) -> np.ndarray:
    """HxWx3 uint8 RGB crop -> size x size x 3 uint8 RGB, aspect preserved, centred, padded."""
    h, w = crop_rgb.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    # INTER_AREA when shrinking approximates PIL's antialiased BILINEAR used in training.
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    fitted = cv2.resize(crop_rgb, (new_w, new_h), interpolation=interp)
    canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = fitted
    return canvas


class OpenVinoClassifier:
    def __init__(self, xml, device: str, image_size: int, margin_px: float = 0.0) -> None:
        import openvino as ov

        if not xml.is_file() or not xml.with_suffix(".bin").is_file():
            raise ModelNotFoundError(f"Classifier IR not found: {xml} (+ .bin). Export it with "
                                     "scripts/export_classifier_to_openvino.py")
        self.size, self.margin = image_size, margin_px
        core = ov.Core()
        try:
            model = core.read_model(str(xml))
        except Exception as exc:  # noqa: BLE001
            raise PipelineError(f"Cannot read classifier {xml}: {exc}") from exc
        # One infer() per frame for all crops needs a dynamic batch. Not every model/device accepts it
        # (e.g. NPU), so fall back to the static batch-1 IR and one infer() per crop.
        self.batched = False
        self._compiled = None
        if list(model.input(0).shape)[0] == 1:
            try:
                model.reshape({0: [-1, 3, image_size, image_size]})
                self._compiled = core.compile_model(model, device, {"PERFORMANCE_HINT": "LATENCY"})
                self.batched = True
            except Exception as exc:  # noqa: BLE001
                log.warning("Dynamic-batch classifier unavailable on %s (%s); classifying crop by crop", device, exc)
                model = core.read_model(str(xml))
        if self._compiled is None:
            try:
                self._compiled = core.compile_model(model, device, {"PERFORMANCE_HINT": "LATENCY"})
            except Exception as exc:  # noqa: BLE001
                raise PipelineError(f"Cannot compile classifier {xml} on {device}: {exc}") from exc
        self._request = self._compiled.create_infer_request()
        shape = list(self._compiled.input(0).partial_shape) if self.batched else list(self._compiled.input(0).shape)
        if [str(d) for d in shape[-2:]] != [str(image_size), str(image_size)]:
            raise PipelineError(f"Classifier IR input {shape} does not match image_size={image_size}")
        log.info("Classifier on %s: %s", device, "dynamic batch" if self.batched else "batch 1 per crop")

    def _prepare(self, frame_bgr: np.ndarray, box: Sequence[float]) -> np.ndarray | None:
        try:
            crop = extract_roi(frame_bgr, box, margin=self.margin)
        except ValueError:
            return None
        if crop.shape[0] < 2 or crop.shape[1] < 2:
            return None
        return letterbox_rgb(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), self.size).transpose(2, 0, 1)

    def scores(self, frame_bgr: np.ndarray, boxes: Sequence[Sequence[float]]) -> list[float | None]:
        """Emergency probability per box (None for an unusable crop)."""
        chw = [self._prepare(frame_bgr, b) for b in boxes]
        valid = [i for i, t in enumerate(chw) if t is not None]
        out: list[float | None] = [None] * len(boxes)
        if not valid:
            return out
        if self.batched:
            batch = np.empty((len(valid), 3, self.size, self.size), dtype=np.float32)
            for j, i in enumerate(valid):
                batch[j] = chw[i]
            probs = self._request.infer({0: batch})[self._compiled.output(0)].reshape(len(valid), -1)
            for j, i in enumerate(valid):
                out[i] = float(probs[j, EMERGENCY_INDEX])
        else:
            for i in valid:
                tensor = np.ascontiguousarray(chw[i][None], dtype=np.float32)
                probs = self._request.infer({0: tensor})[self._compiled.output(0)]
                out[i] = float(probs.reshape(-1)[EMERGENCY_INDEX])
        return out
