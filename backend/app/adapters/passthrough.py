"""Dev-only adapter: decode and show FPS. It performs NO detection."""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Iterator

import cv2

from ..schemas import EMPTY_RESULT
from .base import AdapterError, FrameOutput

log = logging.getLogger(__name__)


class PassthroughAdapter:
    """NO DETECTION. Always emits the empty result. For wiring/demoing the frontend only."""

    name = "passthrough"

    def __init__(self) -> None:
        log.warning("PassthroughAdapter active: NO emergency vehicle detection is performed.")

    def iter_analysis(self, mp4_path: str, cancel_event: threading.Event, info=None) -> Iterator[FrameOutput]:
        cap = cv2.VideoCapture(mp4_path)
        if not cap.isOpened():
            raise AdapterError("Cannot open video file")
        times: deque[float] = deque(maxlen=30)
        try:
            frame_id = 0
            while not cancel_event.is_set():
                ok, frame = cap.read()
                if not ok:
                    if frame_id == 0:
                        raise AdapterError("Video contains no decodable frames")
                    return
                ts = cap.get(cv2.CAP_PROP_POS_MSEC)
                times.append(time.perf_counter())
                fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 0.0
                cv2.putText(frame, f"{fps:.1f} FPS (no detection)", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
                yield FrameOutput(frame_id, max(ts, 0.0), frame, dict(EMPTY_RESULT, vehicles=[]), fps)
                frame_id += 1
        finally:
            cap.release()
