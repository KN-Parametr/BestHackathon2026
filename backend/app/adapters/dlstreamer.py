"""Adapter for the ml-pipeline (DL Streamer / OpenVINO) API in src/.

Calls `detection.api.iter_analysis(mp4_path: Path, config_path: Path | None, cancel_event)`, a blocking
generator yielding `(frame_id, jpeg_bytes, result_dict, pipeline_fps | None)` in frame order. The JPEG is
the already annotated frame and is forwarded without re-encoding. Frame size and FPS come from the
upload probe (`VideoInfo`), so `timestamp_ms = frame_id * 1000 / fps`.

Errors: `detection.errors.PipelineError` (imported lazily) is mapped to `AdapterError`.
"""
from __future__ import annotations

import importlib
import logging
import sys
import threading
from pathlib import Path
from typing import Callable, Iterator

from ..schemas import VideoInfo
from .base import AdapterError, FrameOutput

log = logging.getLogger(__name__)

API_MODULE = "detection.api"
API_FUNCTION = "iter_analysis"
ERRORS_MODULE = "detection.errors"


def _probe(mp4_path: str) -> VideoInfo:
    from ..storage import probe_video  # local import keeps cv2 out of module import time

    try:
        w, h, fps, count = probe_video(Path(mp4_path))
    except ValueError as exc:
        raise AdapterError(str(exc)) from exc
    return VideoInfo(video_id="", width=w, height=h, fps=fps, frame_count=count)


def _pipeline_error_type() -> type[BaseException] | None:
    try:
        return getattr(importlib.import_module(ERRORS_MODULE), "PipelineError", None)
    except ImportError:
        return None


class DlStreamerAdapter:
    name = "dlstreamer"

    def __init__(self, config_path: str | None, src_path: str | None = None) -> None:
        self._config_path = Path(config_path) if config_path else None
        if src_path and src_path not in sys.path:
            sys.path.insert(0, src_path)
        self._fn: Callable[..., Iterator[tuple]] | None = None

    def _load(self) -> Callable[..., Iterator[tuple]]:
        if self._fn is None:
            try:
                module = importlib.import_module(API_MODULE)
                self._fn = getattr(module, API_FUNCTION)
            except (ImportError, AttributeError) as exc:
                raise AdapterError(
                    f"ML pipeline unavailable: cannot import {API_MODULE}.{API_FUNCTION} ({exc}). "
                    "Set PIPELINE_SRC_PATH to the repo's src/ directory or use PIPELINE_ADAPTER=passthrough."
                ) from exc
        return self._fn

    def iter_analysis(
        self, mp4_path: str, cancel_event: threading.Event, info: VideoInfo | None = None
    ) -> Iterator[FrameOutput]:
        fn = self._load()
        info = info or _probe(mp4_path)
        fps = info.fps if info.fps and info.fps > 0 else 25.0  # container without FPS metadata
        gen = fn(Path(mp4_path), self._config_path, cancel_event)
        try:
            for frame_id, jpeg, result, pipeline_fps in gen:
                yield FrameOutput(
                    frame_id=frame_id,
                    timestamp_ms=frame_id * 1000.0 / fps,
                    annotated_frame=None,
                    result=result,
                    pipeline_fps=pipeline_fps,
                    jpeg=jpeg,
                    width=info.width,
                    height=info.height,
                )
                if cancel_event.is_set():
                    return
        except AdapterError:
            raise
        except Exception as exc:
            perr = _pipeline_error_type()
            if perr is not None and isinstance(exc, perr):
                raise AdapterError(str(exc) or exc.__class__.__name__) from exc
            raise
        finally:
            close = getattr(gen, "close", None)
            if close:
                close()
