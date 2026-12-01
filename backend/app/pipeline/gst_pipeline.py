"""Intel DL Streamer frame source: GStreamer pipeline ending in an appsink that hands frames and detections to Python.

    filesrc ! decodebin3 ! videoconvert ! video/x-raw,format=BGRx ! queue
      ! gvadetect ... ! gvatrack ! queue ! appsink sync=true max-buffers=1 drop=true

The detector element and model validation are reused from the teammates' `src/detection` package (mounted at /app
and put on PYTHONPATH, never copied). `gi` / `gstgva` are imported lazily so this module imports on machines without
GStreamer; the DL Streamer path itself has NOT been run yet (see README).
"""

import threading
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

from app.config import Settings
from app.pipeline.types import Frame, PipelineError, Region

DEFAULT_FPS = 25.0
TRACKING_TYPE = "short-term-imageless"  # gvatrack property value; unverified until a first run on the Intel machine
PULL_TIMEOUT_NS = 100_000_000  # 100 ms, so stop() and bus errors are noticed promptly
DEFAULT_PRE_PROCESS_BACKEND = "opencv"  # frames must be readable from the appsink; va-surface-sharing is unverified


def load_gst() -> tuple[Any, Any]:
    """Import GStreamer lazily. Returns (Gst, VideoFrame class from gstgva)."""
    try:
        import gi

        gi.require_version("Gst", "1.0")
        gi.require_version("GstApp", "1.0")
        # GstApp must be imported, otherwise the appsink methods (try_pull_sample, is_eos) are missing in Python.
        from gi.repository import Gst, GstApp  # noqa: F401

        from gstgva import VideoFrame
    except (ImportError, ValueError) as error:
        raise PipelineError(
            "dlstreamer_unavailable",
            f"GStreamer / DL Streamer Python bindings (gi, gstgva) are not available: {error}. "
            "Run the backend in the intel/dlstreamer container or set PIPELINE=opencv.",
        ) from error
    return Gst, VideoFrame


def load_detector_config(settings: Settings):
    """Load the teammates' detector YAML, apply overrides and validate the local model files."""
    try:
        from detection.config import load_config
    except ImportError as error:
        raise PipelineError(
            "dlstreamer_unavailable",
            f"Cannot import the detection package (is ./src mounted at /app and on PYTHONPATH?): {error}",
        ) from error
    try:
        cfg = load_config(Path(settings.detector_config))
    except (FileNotFoundError, ValueError) as error:
        raise PipelineError("detector_config_invalid", str(error)) from error
    vm = cfg.vehicle_model
    if settings.device:
        vm.device = settings.device
    if settings.detect_threshold is not None:
        vm.threshold = settings.detect_threshold
    if not vm.pre_process_backend:
        vm.pre_process_backend = DEFAULT_PRE_PROCESS_BACKEND
    try:
        vm.validate_local()
    except FileNotFoundError as error:
        raise PipelineError("model_not_found", str(error)) from error
    except ValueError as error:
        raise PipelineError("detector_config_invalid", str(error)) from error
    return cfg


def build_description(video_path: str, cfg) -> str:
    """The pipeline description for Gst.parse_launch. Pure string building (no GStreamer needed)."""
    from detection.builder import build_gvadetect_element

    return (
        f'filesrc location="{Path(video_path).expanduser().resolve()}" ! decodebin3 ! '
        f"videoconvert ! video/x-raw,format=BGRx ! queue ! "
        f"{build_gvadetect_element(cfg)} ! "
        f"gvatrack tracking-type={TRACKING_TYPE} ! queue ! "
        f"appsink name=out sync=true max-buffers=1 drop=true"
    )


def bgrx_to_bgr(data, width: int, height: int, stride: int) -> np.ndarray:
    """Copy a BGRx buffer with row stride `stride` bytes into a contiguous BGR array (drops padding and X)."""
    if stride < width * 4:
        raise PipelineError("pipeline_failed", f"Invalid BGRx stride {stride} for width {width}")
    rows = np.frombuffer(data, dtype=np.uint8, count=height * stride).reshape(height, stride)
    return np.ascontiguousarray(rows[:, : width * 4].reshape(height, width, 4)[:, :, :3])


def region_from_gva(gva_region) -> Region:
    """Convert a gstgva RegionOfInterest-like object to a Region (pixel box in the original frame)."""
    rect = gva_region.rect()
    object_id = gva_region.object_id()
    return Region(
        label=str(gva_region.label() or ""),
        confidence=float(gva_region.confidence()),
        box=(float(rect.x), float(rect.y), float(rect.x + rect.w), float(rect.y + rect.h)),
        track_id=int(object_id) if object_id is not None else None,
    )


class GstPipeline:
    def __init__(self, path: str, settings: Settings):
        self._path = path
        self._stop = threading.Event()
        self._cfg = load_detector_config(settings)
        self._description = build_description(path, self._cfg)
        self._Gst, self._VideoFrame = load_gst()
        self._pipeline = None

    @property
    def description(self) -> str:
        return self._description

    def _start(self):
        Gst = self._Gst
        Gst.init(None)
        try:
            pipeline = Gst.parse_launch(self._description)
        except Exception as error:  # GLib.Error
            code = "dlstreamer_unavailable" if "no element" in str(error) else "pipeline_failed"
            raise PipelineError(code, f"Cannot build the GStreamer pipeline: {error}") from error
        sink = pipeline.get_by_name("out")
        if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            pipeline.set_state(Gst.State.NULL)
            raise PipelineError("pipeline_failed", "GStreamer pipeline failed to start")
        self._pipeline = pipeline
        return pipeline, sink

    def _bus_error(self, pipeline) -> Optional[PipelineError]:
        Gst = self._Gst
        message = pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR)
        if message is None:
            return None
        error, debug = message.parse_error()
        return PipelineError("pipeline_failed", f"GStreamer error: {error}" + (f" ({debug})" if debug else ""))

    def frames(self) -> Iterator[Frame]:
        if self._pipeline is not None or self._stop.is_set():
            raise PipelineError("pipeline_failed", "Pipeline was already consumed or stopped")
        pipeline, sink = self._start()
        Gst = self._Gst
        try:
            first_pts: Optional[float] = None
            last_index = -1
            produced = 0
            while not self._stop.is_set():
                sample = sink.try_pull_sample(PULL_TIMEOUT_NS)
                if sample is None:
                    error = self._bus_error(pipeline)
                    if error is not None:
                        raise error
                    if sink.is_eos():
                        if produced == 0:
                            raise PipelineError("unreadable", f"No frames could be decoded: {self._path}")
                        return
                    continue
                frame, first_pts, last_index = self._to_frame(sample, first_pts, last_index)
                produced += 1
                yield frame
        finally:
            pipeline.set_state(Gst.State.NULL)
            self._pipeline = None

    def _to_frame(self, sample, first_pts: Optional[float], last_index: int):
        Gst = self._Gst
        buffer, caps = sample.get_buffer(), sample.get_caps()
        structure = caps.get_structure(0)
        width, height = structure.get_int("width")[1], structure.get_int("height")[1]
        ok, num, den = structure.get_fraction("framerate")
        fps = num / den if ok and den and num > 0 else DEFAULT_FPS
        period_ms = 1000.0 / fps

        pts_ms = buffer.pts / 1e6 if buffer.pts != Gst.CLOCK_TIME_NONE else (last_index + 1) * period_ms
        first_pts = pts_ms if first_pts is None else first_pts
        pts_ms -= first_pts
        index = int(round(pts_ms / period_ms))
        dropped = max(0, index - last_index - 1) if last_index >= 0 else 0

        ok, info = buffer.map(Gst.MapFlags.READ)
        if not ok:
            raise PipelineError("pipeline_failed", "Cannot map the frame buffer")
        try:
            stride = info.size // height  # BGRx rows may be padded; a VideoMeta stride would be exact (unverified)
            image = bgrx_to_bgr(info.data, width, height, stride)
        finally:
            buffer.unmap(info)
        regions = [region_from_gva(r) for r in self._VideoFrame(buffer, caps=caps).regions()]
        return Frame(image=image, pts_ms=pts_ms, regions=regions, dropped_before=dropped), first_pts, max(index, last_index + 1)

    def stop(self) -> None:
        self._stop.set()
