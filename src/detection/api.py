"""Backend-facing analysis API (consumed by backend/app/adapters/dlstreamer.py).

    iter_analysis(video_path, config_path, cancel_event) -> Iterator[FrameOutput]

Pipeline (Intel DL Streamer, see detection/dls_pipeline.py):
    decode -> gvadetect (YOLO IR) -> gvatrack -> [gvaclassify (ResNet IR)] -> appsink
and in Python on every frame: crop classification (mode "openvino"), per-track N-of-M temporal
confirmation, challenge-result building (confirmed vehicles only), annotation, whole-pipeline FPS.

Per-frame confidence (documented, in [0, 1]):
    confidence = detection_confidence(current frame)
                 x mean(emergency score over the track window)
                 x mean(flash score over the last flash.l frames)      [flash.mode == "gate" only]
A vehicle is only reported once at least N of its last M classified frames have emergency score
>= classifier.threshold; one positive frame never raises the alert (N >= 2 by default). In flash
mode "gate" it must also show flashing red/blue light energy (detection/flash.py) in >= K of its last L frames.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Iterator, NamedTuple

import numpy as np

from detection.analyzer import Candidate, FrameAnalyzer
from detection.config import PipelineConfig, load_pipeline_config
from detection.errors import ModelNotFoundError, PipelineError, VideoOpenError
from detection.flash import FlashResult, FlashTracker, light_roi
from detection.roi import extract_roi

__all__ = ["FrameOutput", "iter_analysis", "PipelineError", "ModelNotFoundError", "VideoOpenError"]

log = logging.getLogger(__name__)
FPS_WINDOW = 30
FALLBACK_FPS = 30.0           # used for timestamps only when a buffer carries no PTS
FLASH_TRACK_TTL_MS = 3000.0   # forget flash state of tracks unseen for this long (video time)
PROFILE_EVERY = 100           # frames per DEBUG stage-timing line
PULL_TIMEOUT_NS = 100_000_000  # 100 ms: also the cancellation polling period while the pipeline is busy


class FrameOutput(NamedTuple):
    frame_id: int               # 0-based source frame index
    timestamp_ms: float
    annotated_frame: np.ndarray  # HxWx3 uint8 BGR at source resolution
    result: dict                 # challenge object
    pipeline_fps: float          # whole pipeline (decode -> inference -> annotate -> hand-off), last FPS_WINDOW frames


def annotate(frame: np.ndarray, result: dict, fps: float, draw_fps: bool = True) -> np.ndarray:
    import cv2

    for v in result["vehicles"]:
        x1, y1, x2, y2 = v["box_2d"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
        text = f"EMERGENCY {v['confidence']:.2f}"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        top = max(0, y1 - th - base - 4)
        cv2.rectangle(frame, (x1, top), (x1 + tw + 6, top + th + base + 4), (0, 0, 255), -1)
        cv2.putText(frame, text, (x1 + 3, top + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if draw_fps:
        label = f"Pipeline FPS: {fps:.1f}"
        cv2.rectangle(frame, (0, 0), (210, 28), (0, 0, 0), -1)
        cv2.putText(frame, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return frame


def _mapped_frame(buffer, width: int, height: int, Gst) -> np.ndarray:
    ok, info = buffer.map(Gst.MapFlags.READ)
    if not ok:
        raise PipelineError("Cannot map video buffer")
    try:
        raw = np.frombuffer(info.data, dtype=np.uint8)
        stride = raw.size // height  # BGR single plane; rows may be padded to a 4-byte boundary
        if stride < width * 3:
            raise PipelineError(f"Unexpected buffer size {raw.size} for {width}x{height} BGR")
        # Always copy: when rows are unpadded the slice is a read-only view of the mapped buffer,
        # which becomes invalid after unmap() and cannot be drawn on.
        return raw[: stride * height].reshape(height, stride)[:, : width * 3].reshape(height, width, 3).copy()
    finally:
        buffer.unmap(info)


def _classifier_score(region) -> float | None:
    """Emergency score from gvaclassify tensors (mode gvaclassify)."""
    for t in region.tensors():
        if t.is_detection():
            continue
        label, conf = t.label(), t.confidence()
        if label and conf is not None:
            c = float(conf if not isinstance(conf, (list, tuple)) else conf[0])
            return c if label == "emergency" else 1.0 - c
    return None


def _raise_bus_error(msg, frames_seen: int) -> None:
    err, debug = msg.parse_error()
    src = msg.src.get_name() if msg.src else "?"
    text = f"{err.message} [{src}]" + (f" ({debug})" if debug else "")
    if frames_seen == 0 and not src.startswith(("detect", "track", "classify", "sink")):
        raise VideoOpenError(f"Cannot decode video: {text}")
    raise PipelineError(f"GStreamer pipeline error: {text}")


def iter_analysis(
    video_path: str, config_path: str | None = None, cancel_event: threading.Event | None = None,
) -> Iterator[FrameOutput]:
    cancel_event = cancel_event or threading.Event()
    cfg: PipelineConfig = load_pipeline_config(config_path)

    video = Path(video_path).expanduser().resolve()
    if not video.is_file() or video.stat().st_size == 0:
        raise VideoOpenError(f"Video file not found or empty: {video}")

    from detection.dls_pipeline import available_devices, build_pipeline_string, check_models, resolve_device

    check_models(cfg)
    devices = available_devices()
    det_dev = resolve_device(cfg.vehicle_model.device, devices, "vehicle_model")
    cls_dev = resolve_device(cfg.classifier.device, devices, "classifier")
    log.info("Devices: detector=%s classifier=%s (available: %s)", det_dev, cls_dev, devices)

    try:
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        from gstgva import VideoFrame
    except (ImportError, ValueError) as exc:
        raise PipelineError(f"DL Streamer / GStreamer Python bindings unavailable: {exc}. "
                            "Run inside the intel/dlstreamer image (PYTHONPATH incl. /opt/intel/dlstreamer/python).") from exc

    classifier = None
    if cfg.classifier.mode == "openvino":
        from detection.classifier import OpenVinoClassifier

        classifier = OpenVinoClassifier(cfg.classifier.xml, cls_dev, cfg.classifier.image_size, cfg.classifier.margin_px)

    wanted = {c.strip().lower() for c in (cfg.vehicle_model.classes or "").split(",") if c.strip()}
    analyzer = FrameAnalyzer(
        cfg.temporal_config(), classify_interval=1 if cfg.classifier.mode == "gvaclassify" else cfg.classifier.classify_interval,
        flash=cfg.flash)
    flash_tracker = FlashTracker(cfg.flash) if cfg.flash.mode != "off" else None
    stage_ms: dict[str, float] = {}

    Gst.init(None)
    pipeline_str = build_pipeline_string(cfg, video, det_dev, cls_dev)
    log.info("Pipeline: %s", pipeline_str)
    try:
        pipeline = Gst.parse_launch(pipeline_str)
    except Exception as exc:  # noqa: BLE001
        raise PipelineError(f"Cannot build pipeline: {exc}") from exc
    sink = pipeline.get_by_name("sink")
    bus = pipeline.get_bus()

    frame_id = 0
    done_times: deque[float] = deque(maxlen=FPS_WINDOW)
    try:
        if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            msg = bus.timed_pop_filtered(2 * Gst.SECOND, Gst.MessageType.ERROR)
            if msg is not None:
                _raise_bus_error(msg, 0)
            raise PipelineError("Pipeline failed to start (state change FAILURE)")
        while not cancel_event.is_set():
            t_pull = time.perf_counter()
            sample = sink.emit("try-pull-sample", PULL_TIMEOUT_NS)
            msg = bus.pop_filtered(Gst.MessageType.ERROR)
            if msg is not None:
                _raise_bus_error(msg, frame_id)
            if sample is None:
                if sink.get_property("eos"):
                    break
                continue

            buffer, caps = sample.get_buffer(), sample.get_caps()
            st = caps.get_structure(0)
            width, height = st.get_value("width"), st.get_value("height")
            frame = _mapped_frame(buffer, width, height, Gst)
            vf = VideoFrame(buffer, caps=caps)

            regions = []
            for r in vf.regions():
                if wanted and (r.label() or "").lower() not in wanted:
                    continue
                rect = r.rect()
                regions.append((r, (float(rect.x), float(rect.y), float(rect.x + rect.w), float(rect.y + rect.h))))

            pts = buffer.pts
            ts_ms = pts / 1e6 if pts != Gst.CLOCK_TIME_NONE else frame_id * 1000.0 / FALLBACK_FPS
            t_flash = time.perf_counter()

            # Flashing evidence for every tracked vehicle on every frame (cheap: 32x32 colour stats).
            flash_res: dict[int, FlashResult] = {}
            if flash_tracker is not None:
                for i, (r, box) in enumerate(regions):
                    oid = r.object_id()
                    if oid is None:
                        continue
                    roi = light_roi(box, cfg.flash.roi_top_fraction)
                    try:
                        crop = extract_roi(frame, roi)
                    except ValueError:
                        crop = None
                    flash_res[i] = flash_tracker.update(oid, ts_ms, crop, roi)
                flash_tracker.prune(ts_ms, FLASH_TRACK_TTL_MS)

            t_cls = time.perf_counter()
            scores: dict[int, float | None] = {}
            if cfg.classifier.mode == "gvaclassify":
                scores = {i: _classifier_score(r) for i, (r, _) in enumerate(regions)}
            elif regions:
                due = [i for i, (r, _) in enumerate(regions) if analyzer.needs_score(r.object_id(), frame_id)]
                if flash_tracker is not None:
                    # Colour gate: a vehicle that never showed bright red/blue in the last window cannot be
                    # "active", so do not spend a CNN call on it (YOLO's own emergency label still passes).
                    due = [i for i in due if (regions[i][0].label() or "").lower() == cfg.flash.emergency_label
                           or (i in flash_res and flash_res[i].peak_energy >= cfg.flash.min_area)]
                due.sort(key=lambda i: -(regions[i][1][2] - regions[i][1][0]) * (regions[i][1][3] - regions[i][1][1]))
                due = due[: cfg.classifier.max_crops_per_frame]
                for i, s in zip(due, classifier.scores(frame, [regions[i][1] for i in due])):
                    scores[i] = s
            t_ana = time.perf_counter()

            candidates = [
                Candidate(
                    r.object_id(), box, float(r.confidence()), scores.get(i),
                    flash_score=(flash_res[i].score if i in flash_res else None),
                    det_label=r.label(),
                    lightbar_box=(flash_res[i].lightbar_box if i in flash_res else None),
                )
                for i, (r, box) in enumerate(regions)
            ]
            if log.isEnabledFor(logging.DEBUG):
                log.debug("frame %d candidates: %s", frame_id, [(c.track_id, [round(v) for v in c.box], round(c.det_conf, 2), c.score) for c in candidates])
            result = analyzer.process(frame_id, candidates, width, height)

            now = time.perf_counter()
            fps = (len(done_times) / (now - done_times[0])) if done_times and now > done_times[0] else 0.0
            annotated = annotate(frame, result, fps, cfg.output.draw_fps)
            done_times.append(time.perf_counter())

            if log.isEnabledFor(logging.DEBUG):
                t_end = time.perf_counter()
                for name, dt in (("pull+map", t_flash - t_pull), ("flash", t_cls - t_flash),
                                 ("classify", t_ana - t_cls), ("analyze", now - t_ana), ("annotate", t_end - now)):
                    stage_ms[name] = stage_ms.get(name, 0.0) + dt * 1000.0
                if (frame_id + 1) % PROFILE_EVERY == 0:
                    log.debug("stage ms/frame (last %d): %s", PROFILE_EVERY,
                              {k: round(v / PROFILE_EVERY, 2) for k, v in stage_ms.items()})
                    stage_ms.clear()

            yield FrameOutput(frame_id, ts_ms, annotated, result, fps)
            frame_id += 1

        if not cancel_event.is_set():
            msg = bus.pop_filtered(Gst.MessageType.ERROR)
            if msg is not None:
                _raise_bus_error(msg, frame_id)
            if frame_id == 0:
                raise VideoOpenError(f"Video contains no decodable frames: {video}")
    finally:
        pipeline.set_state(Gst.State.NULL)
        log.info("Pipeline stopped after %d frames%s", frame_id, " (cancelled)" if cancel_event.is_set() else "")
