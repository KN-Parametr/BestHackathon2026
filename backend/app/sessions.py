"""Session registry and the bounded drop-oldest frame queue."""
from __future__ import annotations

import threading
import uuid
from collections import deque
from dataclasses import dataclass, field

from .schemas import FrameEnvelope, VideoInfo


class DropOldestQueue:
    """Thread-safe bounded queue. put() never blocks: when full it drops the oldest frame.

    Control items (end/error) are held separately so they are never dropped and always come
    after the remaining frames.
    """

    def __init__(self, maxsize: int) -> None:
        self._frames: deque[FrameEnvelope] = deque()
        self._max = maxsize
        self._final: object | None = None
        self._cond = threading.Condition()
        self.dropped = 0

    def put_frame(self, item: FrameEnvelope) -> None:
        with self._cond:
            if len(self._frames) >= self._max:
                self._frames.popleft()
                self.dropped += 1
            self._frames.append(item)
            self._cond.notify()

    def put_final(self, item: object) -> None:
        with self._cond:
            if self._final is None:
                self._final = item
            self._cond.notify()

    def get(self, timeout: float | None = None) -> object | None:
        """Next frame, else the final item once frames are drained, else None on timeout."""
        with self._cond:
            if not self._frames and self._final is None:
                self._cond.wait(timeout)
            if self._frames:
                return self._frames.popleft()
            return self._final


@dataclass
class Session:
    video_id: str
    path: str
    queue: DropOldestQueue
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    cancel: threading.Event = field(default_factory=threading.Event)
    started: bool = False
    finished: bool = False
    info: VideoInfo | None = None  # upload probe (size, fps), handed to the adapter

    @property
    def streaming(self) -> bool:
        return self.started and not self.finished


class RegistryFull(RuntimeError):
    """All session slots are held by sessions that are currently streaming."""


class SessionRegistry:
    def __init__(self, max_sessions: int, queue_size: int) -> None:
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()
        self._max = max_sessions
        self._queue_size = queue_size

    def create(self, video_id: str, path: str, info: VideoInfo | None = None) -> Session:
        with self._lock:
            if len(self._sessions) >= self._max:
                # Evict the oldest session that is not streaming (idle or finished); dicts keep
                # insertion order. A session that is currently streaming is never evicted.
                victim = next((k for k, v in self._sessions.items() if not v.streaming), None)
                if victim is None:
                    raise RegistryFull("Too many active sessions")
                self._sessions.pop(victim).cancel.set()
            s = Session(video_id, path, DropOldestQueue(self._queue_size), info=info)
            self._sessions[s.session_id] = s
            return s

    def get(self, session_id: str) -> Session | None:
        with self._lock:
            return self._sessions.get(session_id)

    def cancel(self, session_id: str) -> bool:
        with self._lock:
            s = self._sessions.pop(session_id, None)
        if s is None:
            return False
        s.cancel.set()
        return True

    def remove(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)
