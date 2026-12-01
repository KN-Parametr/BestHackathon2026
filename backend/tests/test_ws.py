import json
import time

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.pipeline.video_input import create_pipeline
from app.pipeline.light_stage import LightScore
from app.pipeline.types import PipelineError
from app.transport.ws_session import StreamSession, _OutFrame, _Run
from tests.conftest import FakePipeline

START = json.dumps({"type": "start", "path": "/x/clip.mp4"})


def client_for(pipeline=None, factory=None, adapter=None, **settings):
    pipelines = []

    def default_factory(path, s):
        pipelines.append(pipeline)
        return pipeline

    kwargs = {"pipeline_factory": factory or default_factory}
    if adapter:
        kwargs["adapter_factory"] = adapter
    client = TestClient(create_app(Settings(**settings), **kwargs))
    return client


def read_until_status(ws, state):
    """Return (frame pairs, other text messages) up to and including the given status."""
    pairs, others = [], []
    while True:
        message = json.loads(ws.receive_text())
        if message["type"] == "frame":
            pairs.append((message, ws.receive_bytes()))
        else:
            others.append(message)
            if message["type"] == "status" and message["state"] == state:
                return pairs, others


def test_health():
    assert client_for(FakePipeline()).get("/health").json() == {"status": "ok"}


def test_frames_arrive_in_order_as_json_plus_jpeg():
    client = client_for(FakePipeline(count=4))
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(START)
        pairs, others = read_until_status(ws, "ended")
    assert others[0] == {"type": "status", "state": "started"}
    assert [m["frame_id"] for m, _ in pairs] == [0, 1, 2, 3]
    for message, jpeg in pairs:
        assert message["result"] == {"emergency_active": False, "vehicles": []}
        assert (message["width"], message["height"]) == (64, 48)
        decoded = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        assert decoded.shape == (48, 64, 3)


def test_confirmed_vehicle_reaches_client(region):
    class Confirm:
        def update(self, *args):
            return LightScore(True, 0.8)

        def forget(self, track_id):
            pass

    client = client_for(FakePipeline(count=2, regions=[region]), adapter=Confirm)
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(START)
        pairs, _ = read_until_status(ws, "ended")
    assert pairs[0][0]["result"] == {"emergency_active": True, "vehicles": [{"confidence": 0.8, "box_2d": [10, 10, 30, 30]}]}


def test_bad_path_returns_error_then_ended_and_session_survives(tmp_path):
    client = TestClient(create_app(Settings(), pipeline_factory=create_pipeline))
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps({"type": "start", "path": str(tmp_path / "nope.mp4")}))
        assert json.loads(ws.receive_text())["code"] == "file_not_found"
        assert json.loads(ws.receive_text()) == {"type": "status", "state": "ended"}
        empty = tmp_path / "empty.mp4"
        empty.write_bytes(b"")
        ws.send_text(json.dumps({"type": "start", "path": str(empty)}))
        assert json.loads(ws.receive_text())["code"] == "empty_video"


def test_pipeline_without_frames_is_empty_video():
    client = client_for(FakePipeline(count=0))
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(START)
        _, others = read_until_status(ws, "ended")
    assert [m.get("code") for m in others if m["type"] == "error"] == ["empty_video"]


def test_pipeline_failure_midstream():
    client = client_for(FakePipeline(count=5, fail_after=2))
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(START)
        pairs, others = read_until_status(ws, "ended")
    assert len(pairs) == 2
    assert {"type": "error", "code": "pipeline_failed", "message": "decoder blew up"} in others


def test_unexpected_exception_becomes_generic_error():
    def boom(path, s):
        raise RuntimeError("secret detail")

    with client_for(factory=boom).websocket_connect("/ws/stream") as ws:
        ws.send_text(START)
        error = json.loads(ws.receive_text())
    assert error["code"] == "pipeline_failed" and "secret" not in error["message"]


def test_stop_ends_run_cleanly():
    pipeline = FakePipeline(count=None, delay=0.02)
    with client_for(pipeline).websocket_connect("/ws/stream") as ws:
        ws.send_text(START)
        assert json.loads(ws.receive_text())["state"] == "started"
        json.loads(ws.receive_text())
        ws.receive_bytes()
        ws.send_text('{"type":"stop"}')
        _, others = read_until_status(ws, "stopped")
    assert pipeline.stopped.is_set() and pipeline.finished.wait(5)


def test_disconnect_leaves_no_running_pipeline():
    pipeline = FakePipeline(count=None, delay=0.01)
    with client_for(pipeline).websocket_connect("/ws/stream") as ws:
        ws.send_text(START)
        json.loads(ws.receive_text())
    assert pipeline.finished.wait(5)
    assert pipeline.stopped.is_set()


def test_second_start_while_running_is_rejected_and_bad_messages_reported():
    pipeline = FakePipeline(count=None, delay=0.02)
    with client_for(pipeline).websocket_connect("/ws/stream") as ws:
        ws.send_text(START)
        ws.send_text(START)
        ws.send_text("not json")
        codes = set()
        while codes != {"already_running", "bad_message"}:
            message = json.loads(ws.receive_text())
            if message["type"] == "frame":
                ws.receive_bytes()
            elif message["type"] == "error":
                codes.add(message["code"])


def test_full_queue_drops_oldest_and_counts():
    run = _Run(queue_size=2, window=1.0)
    frames = [_OutFrame(i, 0.0, 1, 1, 0.0, None, b"") for i in range(4)]
    for frame in frames:
        StreamSession._enqueue(run, frame)
    assert [run.queue.get_nowait().frame_id for _ in range(2)] == [2, 3]
    assert run.metrics.dropped == 2


def test_pipeline_reported_drops_show_in_envelope():
    class Dropping(FakePipeline):
        def frames(self):
            for frame in super().frames():
                frame.dropped_before = 2
                yield frame

    with client_for(Dropping(count=2)).websocket_connect("/ws/stream") as ws:
        ws.send_text(START)
        pairs, _ = read_until_status(ws, "ended")
    assert pairs[-1][0]["dropped_frames"] >= 2
