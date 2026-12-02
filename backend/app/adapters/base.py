"""Pipeline adapter interface.

An adapter turns an MP4 path into an ordered stream of analysed frames. It must NOT be asked to
do transport work (base64/WebSocket); the backend does that.

Contract for implementers:
  * `iter_analysis` is a plain (blocking) generator; the backend runs it in a worker thread.
  * Yield frames strictly in source order, one FrameOutput per source frame.
  * Image: either `jpeg` (ready JPEG bytes of the annotated frame, sent as-is, no re-encode; then
    `width`/`height` of the source frame must be set) or `annotated_frame` (HxWx3 uint8 BGR at the
    SOURCE resolution, JPEG-encoded by the backend). `jpeg` wins when both are present.
  * `result`: the challenge dict {"emergency_active": bool, "vehicles": [{"confidence", "box_2d"}]}
    (optional "lightbar_box_2d"; unknown extra keys are ignored). The backend validates it against
    the frame size; a violation aborts the session.
  * Poll `cancel_event.is_set()` between frames and return promptly when set; release resources
    in a `finally`.
  * Raise AdapterError (or any exception) for unreadable input / missing models / inference failure;
    the message is shown to the user.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Iterator, Protocol

import numpy as np

from ..schemas import VideoInfo


class AdapterError(RuntimeError):
    """Pipeline unavailable or failed; message is user-facing."""


@dataclass
class FrameOutput:
    frame_id: int  # 0-based index of the source frame
    timestamp_ms: float  # position in the video
    annotated_frame: np.ndarray | None  # HxWx3 uint8 BGR, or None when `jpeg` is given
    result: dict  # challenge result object
    pipeline_fps: float | None = None  # informational only; the backend measures the delivered FPS itself
    jpeg: bytes | None = None  # ready annotated JPEG (sent without re-encoding)
    width: int | None = None  # source frame size, required with `jpeg`
    height: int | None = None


class PipelineAdapter(Protocol):
    name: str

    def iter_analysis(
        self, mp4_path: str, cancel_event: threading.Event, info: VideoInfo | None = None
    ) -> Iterator[FrameOutput]: ...
