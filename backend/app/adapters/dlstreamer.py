"""Adapter for the ml-pipeline (DL Streamer / OpenVINO) API in src/.

PROPOSED API (not yet implemented by ml-pipeline), module `detection.api`:

    def iter_analysis(video_path: str, config_path: str | None, cancel_event: threading.Event) \
            -> Iterator[tuple[int, float, np.ndarray, dict, float]]:
        '''Yield (frame_id, timestamp_ms, annotated_bgr_frame, result_dict, pipeline_fps) per frame.'''

Objects with those attributes (or a dict with those keys) are accepted as well as tuples.
"""
from __future__ import annotations

import importlib
import logging
import sys
import threading
from typing import Callable, Iterator

from .base import AdapterError, FrameOutput

log = logging.getLogger(__name__)

API_MODULE = "detection.api"
API_FUNCTION = "iter_analysis"
_FIELDS = ("frame_id", "timestamp_ms", "annotated_frame", "result", "pipeline_fps")


def _to_output(item: object) -> FrameOutput:
    if isinstance(item, FrameOutput):
        return item
    if isinstance(item, (tuple, list)) and len(item) == 5:
        return FrameOutput(*item)
    if isinstance(item, dict):
        return FrameOutput(*(item[k] for k in _FIELDS))
    return FrameOutput(*(getattr(item, k) for k in _FIELDS))


class DlStreamerAdapter:
    name = "dlstreamer"

    def __init__(self, config_path: str | None, src_path: str | None = None) -> None:
        self._config_path = config_path
        if src_path and src_path not in sys.path:
            sys.path.insert(0, src_path)
        self._fn: Callable[..., Iterator[object]] | None = None

    def _load(self) -> Callable[..., Iterator[object]]:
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

    def iter_analysis(self, mp4_path: str, cancel_event: threading.Event) -> Iterator[FrameOutput]:
        fn = self._load()
        for item in fn(mp4_path, self._config_path, cancel_event):
            yield _to_output(item)
            if cancel_event.is_set():
                return
