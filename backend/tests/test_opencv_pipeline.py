import json
import threading
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.pipeline.opencv_pipeline import OpenCvPipeline
from app.pipeline.types import PipelineError
from app.pipeline.video_input import create_pipeline
from tests.test_ws import read_until_status

W, H, N, FPS = 64, 48, 12, 60.0


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "clip.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    if not writer.isOpened():
        pytest.skip("no mp4v encoder available in this OpenCV build")
    for i in range(N):
        writer.write(np.full((H, W, 3), i * 15, np.uint8))
    writer.release()
    if not path.exists() or path.stat().st_size == 0:
        pytest.skip("mp4v encoder produced no output")
    return str(path)


def test_frames_in_order_with_source_size(clip):
    frames = list(OpenCvPipeline(clip).frames())
    assert len(frames) + sum(f.dropped_before for f in frames) <= N  # never more than the source has
    assert len(frames) >= 1
    assert all((f.width, f.height) == (W, H) and f.regions == [] for f in frames)
    pts = [f.pts_ms for f in frames]
    assert pts == sorted(pts) and len(set(pts)) == len(pts)


def test_first_frame_pts_is_zero_and_pts_follow_source_fps(clip):
    frames = list(OpenCvPipeline(clip).frames())
    assert frames[0].pts_ms == 0.0
    assert frames[-1].pts_ms == pytest.approx(round(frames[-1].pts_ms * FPS / 1000) * 1000 / FPS, abs=0.5)


def test_slow_consumer_skips_and_reports_dropped(clip):
    got = []
    for frame in OpenCvPipeline(clip).frames():
        got.append(frame)
        time.sleep(0.1)  # much slower than the 60 fps source
    assert sum(f.dropped_before for f in got) > 0
    assert len(got) < N


def test_stop_ends_iteration_and_releases_capture(clip):
    pipeline = OpenCvPipeline(clip)
    seen = 0
    for _ in pipeline.frames():
        seen += 1
        pipeline.stop()
    assert seen == 1
    assert pipeline._capture is None


def test_stop_from_another_thread(clip):
    pipeline = OpenCvPipeline(clip)
    threading.Timer(0.01, pipeline.stop).start()
    list(pipeline.frames())
    assert pipeline._capture is None


def test_corrupt_file_is_unreadable(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"garbage" * 100)
    with pytest.raises(PipelineError) as info:
        OpenCvPipeline(str(bad))
    assert info.value.code == "unreadable"


def test_websocket_end_to_end_with_real_factory(clip):
    client = TestClient(create_app(Settings(), pipeline_factory=create_pipeline))
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps({"type": "start", "path": clip}))
        pairs, others = read_until_status(ws, "ended")
    assert pairs
    ids = [m["frame_id"] for m, _ in pairs]
    assert ids == sorted(ids)
    for message, jpeg in pairs:
        assert (message["width"], message["height"]) == (W, H)
        assert message["result"] == {"emergency_active": False, "vehicles": []}
        assert jpeg[:2] == b"\xff\xd8"
    assert not [m for m in others if m["type"] == "error"]
