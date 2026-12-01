"""GStreamer / Intel DL Streamer pipeline string for the two-stage analysis pipeline.

    filesrc ! decodebin3 ! videoconvert(BGRx) ! gvadetect(YOLO IR) ! gvatrack
            [! gvaclassify(ResNet IR)]                      (classifier.mode = gvaclassify)
            ! videoconvert(BGR) ! appsink

Frame-level logic (classification in "openvino" mode, N-of-M confirmation, JSON, annotation)
runs in Python on the appsink buffers (detection/api.py).
"""

from __future__ import annotations

import logging
from pathlib import Path

from detection.config import PipelineConfig
from detection.errors import ModelNotFoundError

log = logging.getLogger(__name__)


def available_devices() -> list[str]:
    try:
        import openvino as ov

        return list(ov.Core().available_devices)
    except Exception as exc:  # noqa: BLE001
        log.warning("Cannot query OpenVINO devices (%s); assuming CPU only", exc)
        return ["CPU"]


def resolve_device(requested: str, available: list[str], what: str) -> str:
    """Return the requested device if present, else CPU (logged). AUTO is always allowed."""
    req = requested.strip()
    if req.upper() == "AUTO" or any(d == req or d.split(".")[0] == req.split(".")[0].upper() for d in available):
        return req
    log.warning("%s: device %s not available (found %s); falling back to CPU", what, req, available)
    return "CPU"


def check_models(cfg: PipelineConfig) -> None:
    """Raise ModelNotFoundError with a clear message if any required model file is missing."""
    missing = []
    for label, xml in (("YOLO vehicle detector", cfg.vehicle_model.xml), ("light classifier", cfg.classifier.xml)):
        for f in (xml, xml.with_suffix(".bin")):
            if not f.is_file():
                missing.append(f"{label}: {f}")
    if cfg.vehicle_model.labels and not cfg.vehicle_model.labels.is_file():
        missing.append(f"YOLO labels: {cfg.vehicle_model.labels}")
    if cfg.classifier.mode == "gvaclassify" and cfg.classifier.model_proc and not cfg.classifier.model_proc.is_file():
        missing.append(f"classifier model-proc: {cfg.classifier.model_proc}")
    if missing:
        raise ModelNotFoundError(
            "Missing model files:\n  " + "\n  ".join(missing) +
            "\nExport them (see src/README commands: scripts/export_to_openvino.py and "
            "scripts/export_classifier_to_openvino.py) or copy the checkpoints/IR from the USB drive.")


def build_pipeline_string(
    cfg: PipelineConfig, video_path: Path, det_device: str | None = None, cls_device: str | None = None,
) -> str:
    vm, cl = cfg.vehicle_model, cfg.classifier
    det_device = det_device or vm.device
    cls_device = cls_device or cl.device
    backend = vm.pre_process_backend or "opencv"

    detect = (
        f'gvadetect name=detect model="{vm.xml}" device={det_device} threshold={vm.threshold} '
        f"nireq={vm.nireq} inference-interval={vm.inference_interval} pre-process-backend={backend}"
    )
    if vm.labels:
        detect += f' labels-file="{vm.labels}"'
    track = f"gvatrack name=track tracking-type={cfg.tracking.type}"

    stages = [
        f'filesrc location="{video_path}"', "decodebin3", "videoconvert",
        "video/x-raw,format=BGRx", "queue", detect, "queue", track, "queue",
    ]
    if cl.mode == "gvaclassify":
        classify = (
            f'gvaclassify name=classify model="{cl.xml}" device={cls_device} nireq={cl.nireq} '
            f"pre-process-backend=opencv reclassify-interval={cl.classify_interval}"
        )
        if cl.model_proc:
            classify += f' model-proc="{cl.model_proc}"'
        stages += [classify, "queue"]
    stages += [
        "videoconvert", "video/x-raw,format=BGR",
        f"appsink name=sink emit-signals=false sync=false max-buffers={cfg.output.queue_size} drop=false",
    ]
    return " ! ".join(stages)
