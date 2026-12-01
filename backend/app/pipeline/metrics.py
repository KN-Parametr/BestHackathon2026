"""Whole-pipeline FPS and dropped-frame counters."""

import threading
import time
from collections import deque
from typing import Callable


class PipelineMetrics:
    """tick() must be called once per frame that completed the entire path, including the send."""

    def __init__(self, window_seconds: float = 1.0, clock: Callable[[], float] = time.monotonic):
        self._window = window_seconds
        self._clock = clock
        self._ticks: deque[float] = deque()
        self._dropped = 0
        self._lock = threading.Lock()

    def tick(self) -> None:
        now = self._clock()
        with self._lock:
            self._ticks.append(now)
            self._trim(now)

    def fps(self) -> float:
        with self._lock:
            self._trim(self._clock())
            if len(self._ticks) < 2:
                return 0.0
            span = self._ticks[-1] - self._ticks[0]
            return (len(self._ticks) - 1) / span if span > 0 else 0.0

    def add_dropped(self, count: int = 1) -> None:
        if count > 0:
            with self._lock:
                self._dropped += count

    @property
    def dropped(self) -> int:
        with self._lock:
            return self._dropped

    def _trim(self, now: float) -> None:
        while self._ticks and now - self._ticks[0] > self._window:
            self._ticks.popleft()
