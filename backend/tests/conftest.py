import threading
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.adapters.base import FrameOutput
from app.config import Settings
from app.main import create_app

W, H = 64, 48


class FakeAdapter:
    name = "fake"

    def __init__(self, n=5, results=None, delay=0.0, fail_at=None):
        self.n, self.results, self.delay, self.fail_at = n, results or {}, delay, fail_at
        self.produced = 0
        self.stopped = threading.Event()

    def _output(self, i, frame, res):
        return FrameOutput(i, i * 40.0, frame, res, 25.0)

    def iter_analysis(self, mp4_path, cancel_event, info=None):
        try:
            for i in range(self.n):
                if cancel_event.is_set():
                    return
                if self.fail_at == i:
                    raise RuntimeError("inference exploded")
                if self.delay:
                    time.sleep(self.delay)
                frame = np.full((H, W, 3), i * 10, np.uint8)
                res = self.results.get(i, {"emergency_active": False, "vehicles": []})
                self.produced += 1
                yield self._output(i, frame, res)
        finally:
            self.stopped.set()


@pytest.fixture
def mp4_bytes(tmp_path):
    p = tmp_path / "t.mp4"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10, (W, H))
    for i in range(6):
        w.write(np.full((H, W, 3), i * 20, np.uint8))
    w.release()
    return p.read_bytes()


@pytest.fixture
def make_client(tmp_path):
    def _make(adapter=None, **kw):
        s = Settings(upload_dir=tmp_path / "up", **kw)
        return TestClient(create_app(s, adapter or FakeAdapter()))
    return _make


@pytest.fixture
def client(make_client):
    return make_client()


def upload(client, data, name="a.mp4", ctype="video/mp4"):
    return client.post("/videos", files={"file": (name, data, ctype)})


def new_session(client, mp4_bytes):
    vid = upload(client, mp4_bytes).json()["video_id"]
    return client.post("/sessions", json={"video_id": vid}).json()["session_id"]


def make_jpeg(w=W, h=H, value=100):
    ok, buf = cv2.imencode(".jpg", np.full((h, w, 3), value, np.uint8))
    assert ok
    return buf.tobytes()


class JpegAdapter(FakeAdapter):
    """Emits ready JPEG bytes (as the dlstreamer adapter does) and no ndarray."""

    name = "fake-jpeg"

    def __init__(self, jpeg, **kw):
        super().__init__(**kw)
        self.jpeg = jpeg

    def _output(self, i, frame, res):
        return FrameOutput(i, i * 40.0, None, res, None, jpeg=self.jpeg, width=W, height=H)
