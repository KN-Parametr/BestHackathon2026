import json
import os
import re
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.schemas import ClientMessage
from tests.test_ws import read_until_status

MP4_HEAD = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 20
HEADERS = {"Content-Type": "video/mp4", "X-Filename": "clip.mp4"}


@pytest.fixture
def make_client(tmp_path):
    def make(**settings):
        settings.setdefault("upload_dir", str(tmp_path / "up"))
        return TestClient(create_app(Settings(**settings)))
    return make


@pytest.fixture
def real_mp4(tmp_path):
    path = tmp_path / "src.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (64, 48))
    if not writer.isOpened():
        pytest.skip("no mp4v encoder available in this OpenCV build")
    for i in range(6):
        writer.write(np.full((48, 64, 3), i * 30, np.uint8))
    writer.release()
    if not path.exists() or path.stat().st_size == 0:
        pytest.skip("mp4v encoder produced no output")
    return path.read_bytes()


def stored(tmp_path):
    return sorted(p.name for p in (tmp_path / "up").iterdir())


def test_upload_stores_file(make_client, real_mp4, tmp_path):
    response = make_client().post("/videos", content=real_mp4, headers=HEADERS)
    assert response.status_code == 201
    body = response.json()
    assert re.fullmatch(r"[0-9a-f]{32}", body["video_id"]) and body["size_bytes"] == len(real_mp4)
    assert stored(tmp_path) == [body["video_id"] + ".mp4"]
    assert (tmp_path / "up" / f"{body['video_id']}.mp4").read_bytes() == real_mp4


def test_empty_body_rejected(make_client, tmp_path):
    response = make_client().post("/videos", content=b"", headers=HEADERS)
    assert response.status_code == 400 and response.json()["code"] == "empty_video"
    assert stored(tmp_path) == []


@pytest.mark.parametrize("body", [b"this is definitely not an mp4 file", b"abc"])
def test_non_mp4_rejected(make_client, tmp_path, body):
    response = make_client().post("/videos", content=body, headers=HEADERS)
    assert response.status_code == 415 and response.json()["code"] == "unsupported_format"
    assert stored(tmp_path) == []


def test_over_limit_rejected_and_partial_file_removed(make_client, tmp_path):
    client = make_client(max_upload_mb=1)
    big = MP4_HEAD + b"\x01" * (1024 * 1024)

    def chunks():  # no Content-Length: the cap must be enforced while streaming
        for i in range(0, len(big), 65536):
            yield big[i:i + 65536]

    response = client.post("/videos", content=chunks(), headers=HEADERS)
    assert response.status_code == 413 and response.json()["code"] == "too_large"
    assert stored(tmp_path) == []
    response = client.post("/videos", content=big, headers=HEADERS)  # declared length
    assert response.status_code == 413 and response.json()["code"] == "too_large"
    assert stored(tmp_path) == []


def test_delete(make_client, tmp_path):
    client = make_client()
    video_id = client.post("/videos", content=MP4_HEAD, headers=HEADERS).json()["video_id"]
    assert client.delete(f"/videos/{video_id}").status_code == 204
    assert stored(tmp_path) == []
    assert client.delete(f"/videos/{video_id}").status_code == 404
    assert client.delete("/videos/" + "0" * 32).status_code == 404
    assert client.delete("/videos/not-an-id").status_code == 404


def test_ttl_cleanup_on_startup_and_before_upload(make_client, tmp_path):
    up = tmp_path / "up"
    up.mkdir()
    old, fresh, other = up / ("a" * 32 + ".mp4"), up / ("b" * 32 + ".mp4"), up / "keep.txt"
    for path in (old, fresh, other):
        path.write_bytes(b"x")
    long_ago = time.time() - 7 * 3600
    os.utime(old, (long_ago, long_ago))
    os.utime(other, (long_ago, long_ago))
    client = make_client()  # startup cleanup
    assert not old.exists() and fresh.exists() and other.exists()
    os.utime(fresh, (long_ago, long_ago))
    client.post("/videos", content=MP4_HEAD, headers=HEADERS)  # cleanup before upload
    assert not fresh.exists()


def test_cors_preflight_and_simple_response(make_client):
    client = make_client()
    preflight = client.options("/videos", headers={
        "Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type,x-filename"})
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] in ("*", "http://localhost:5173")
    assert "POST" in preflight.headers["access-control-allow-methods"]
    assert "x-filename" in preflight.headers["access-control-allow-headers"].lower()
    response = client.post("/videos", content=MP4_HEAD, headers={**HEADERS, "Origin": "http://localhost:5173"})
    assert "access-control-allow-origin" in response.headers


def test_cors_origins_setting(make_client):
    client = make_client(cors_origins="http://localhost:5173, http://other")
    ok = client.options("/videos", headers={"Origin": "http://other", "Access-Control-Request-Method": "POST"})
    assert ok.headers["access-control-allow-origin"] == "http://other"
    bad = client.options("/videos", headers={"Origin": "http://evil", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers


def test_upload_then_stream_by_video_id(make_client, real_mp4):
    client = make_client()
    video_id = client.post("/videos", content=real_mp4, headers=HEADERS).json()["video_id"]
    with client.websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps({"type": "start", "video_id": video_id}))
        pairs, others = read_until_status(ws, "ended")
    assert others[0] == {"type": "status", "state": "started"}
    assert [m["frame_id"] for m, _ in pairs] == list(range(len(pairs))) and len(pairs) >= 1
    for message, jpeg in pairs:
        assert message["result"] == {"emergency_active": False, "vehicles": []}
        assert cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR).shape == (48, 64, 3)


def test_unknown_video_id_errors_then_session_survives(make_client):
    with make_client().websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps({"type": "start", "video_id": "f" * 32}))
        assert json.loads(ws.receive_text())["code"] == "file_not_found"
        assert json.loads(ws.receive_text()) == {"type": "status", "state": "ended"}


@pytest.mark.parametrize("message", [
    {"type": "start", "video_id": "../../etc/passwd"},
    {"type": "start", "video_id": "A" * 32},
    {"type": "start", "video_id": "a" * 31},
    {"type": "start", "video_id": "a" * 32, "path": "/x/clip.mp4"},
    {"type": "start"},
])
def test_invalid_start_is_bad_message(make_client, message):
    with make_client().websocket_connect("/ws/stream") as ws:
        ws.send_text(json.dumps(message))
        assert json.loads(ws.receive_text())["code"] == "bad_message"


def test_start_schema_accepts_either_one():
    assert ClientMessage.validate_python({"type": "start", "path": "/a.mp4"}).path == "/a.mp4"
    assert ClientMessage.validate_python({"type": "start", "video_id": "a" * 32}).video_id == "a" * 32
