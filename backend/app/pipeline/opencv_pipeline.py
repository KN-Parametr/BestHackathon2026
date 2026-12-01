"""Plain OpenCV frame source: decodes an MP4 in order, paced to the source FPS. No detection (regions stay empty)."""

import threading
import time
from typing import Iterator

import cv2

from app.pipeline.types import Frame, PipelineError

DEFAULT_FPS = 25.0  # used when the container reports no usable frame rate


class OpenCvPipeline:
    def __init__(self, path: str):
        self._path = path
        self._stop = threading.Event()
        self._capture = cv2.VideoCapture(path)
        if not self._capture.isOpened():
            self._release()
            raise PipelineError("unreadable", f"Cannot open video: {path}")
        fps = self._capture.get(cv2.CAP_PROP_FPS)
        self._period = 1.0 / fps if fps and fps > 1e-3 and fps == fps else 1.0 / DEFAULT_FPS

    def _release(self) -> None:
        capture, self._capture = getattr(self, "_capture", None), None
        if capture is not None:
            capture.release()

    def __del__(self):
        self._release()

    def frames(self) -> Iterator[Frame]:
        capture = self._capture
        if capture is None:
            raise PipelineError("pipeline_failed", "Pipeline was already consumed or stopped")
        try:
            start = time.monotonic()
            index = 0  # index in the source stream, counting skipped frames
            dropped = 0
            while not self._stop.is_set():
                ok, image = capture.read()
                if not ok or image is None:
                    if index == 0:
                        raise PipelineError("unreadable", f"No frames could be decoded: {self._path}")
                    return
                wait = start + index * self._period - time.monotonic()
                if wait > 0 and self._stop.wait(wait):
                    return
                yield Frame(image=image, pts_ms=index * self._period * 1000.0, dropped_before=dropped)
                dropped = 0
                index += 1
                # If the consumer was slow, skip the frames whose display time has already passed.
                behind = int((time.monotonic() - (start + index * self._period)) / self._period)
                while behind > 0 and not self._stop.is_set():
                    if not capture.grab():
                        return
                    index += 1
                    dropped += 1
                    behind -= 1
        finally:
            self._release()

    def stop(self) -> None:
        self._stop.set()
