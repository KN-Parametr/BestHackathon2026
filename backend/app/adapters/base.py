"""Pipeline adapter interface.

An adapter turns an MP4 path into an ordered stream of analysed frames. It must NOT be asked to
do transport work (JPEG/base64/WebSocket); the backend does that.

Contract for implementers (ml-pipeline):
  * `iter_analysis` is a plain (blocking) generator; the backend runs it in a worker thread.
  * Yield frames strictly in source order, one FrameOutput per source frame.
  * `annotated_frame`: HxWx3 uint8 BGR numpy array at the SOURCE resolution (box_2d are pixels of it).
  * `result`: the challenge dict {"emergency_active": bool, "vehicles": [{"confidence", "box_2d"}]}
    (optional "lightbar_box_2d"). The backend validates it; a violation aborts the session.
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


class AdapterError(RuntimeError):
    """Pipeline unavailable or failed; message is user-facing."""


@dataclass
class FrameOutput:
    frame_id: int  # 0-based index of the source frame
    timestamp_ms: float  # position in the video
    annotated_frame: np.ndarray  # HxWx3 uint8 BGR
    result: dict  # challenge result object
    pipeline_fps: float  # adapter-measured whole-pipeline FPS (decode -> inference -> annotate)


class PipelineAdapter(Protocol):
    name: str

    def iter_analysis(self, mp4_path: str, cancel_event: threading.Event) -> Iterator[FrameOutput]: ...
