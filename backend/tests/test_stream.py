import time

from conftest import FakeAdapter, new_session

VEH = {"emergency_active": True, "vehicles": [{"confidence": 0.92, "box_2d": [5, 5, 40, 30]}]}


def collect(ws):
    msgs = []
    while True:
        m = ws.receive_json()
        msgs.append(m)
        if m["type"] != "frame":
            return msgs


def test_stream_ordered_frames_then_end(make_client, mp4_bytes):
    # Queue larger than the frame count, so drop-oldest backpressure cannot make this flaky.
    c = make_client(FakeAdapter(n=5, results={2: VEH}), queue_size=16)
    sid = new_session(c, mp4_bytes)
    with c.websocket_connect(f"/sessions/{sid}/stream") as ws:
        msgs = collect(ws)
    frames, last = msgs[:-1], msgs[-1]
    assert last == {"type": "end"}
    assert [m["frame_id"] for m in frames] == list(range(5))
    f = frames[2]
    assert f["result"] == {"emergency_active": True, "vehicles": [{"confidence": 0.92, "box_2d": [5, 5, 40, 30]}]}
    assert (f["width"], f["height"]) == (64, 48) and f["pipeline_fps"] > 0 and f["image"]
    assert frames[0]["result"] == {"emergency_active": False, "vehicles": []}


def test_contract_violation_sends_error(make_client, mp4_bytes):
    bad = {"emergency_active": True, "vehicles": [{"confidence": 0.9, "box_2d": [0, 0, 999, 10]}]}
    c = make_client(FakeAdapter(n=3, results={1: bad}))
    sid = new_session(c, mp4_bytes)
    with c.websocket_connect(f"/sessions/{sid}/stream") as ws:
        msgs = collect(ws)
    assert msgs[-1]["type"] == "error" and "contract" in msgs[-1]["message"]


def test_pipeline_exception_sends_error(make_client, mp4_bytes):
    c = make_client(FakeAdapter(n=3, fail_at=1))
    sid = new_session(c, mp4_bytes)
    with c.websocket_connect(f"/sessions/{sid}/stream") as ws:
        msgs = collect(ws)
    assert msgs[-1] == {"type": "error", "message": "inference exploded"}


def test_unknown_session(client):
    with client.websocket_connect("/sessions/nope/stream") as ws:
        assert ws.receive_json()["type"] == "error"


def test_cancel_stops_pipeline(make_client, mp4_bytes):
    ad = FakeAdapter(n=10_000, delay=0.01)
    c = make_client(ad)
    sid = new_session(c, mp4_bytes)
    with c.websocket_connect(f"/sessions/{sid}/stream") as ws:
        assert ws.receive_json()["type"] == "frame"
        assert c.delete(f"/sessions/{sid}").status_code == 204
        msgs = collect(ws)
    assert msgs[-1] == {"type": "error", "message": "Session cancelled"}
    assert ad.stopped.wait(3) and ad.produced < 10_000


def test_disconnect_stops_pipeline(make_client, mp4_bytes):
    ad = FakeAdapter(n=10_000, delay=0.01)
    c = make_client(ad)
    sid = new_session(c, mp4_bytes)
    with c.websocket_connect(f"/sessions/{sid}/stream") as ws:
        ws.receive_json()
    assert ad.stopped.wait(5)


def test_queue_drops_oldest():
    from app.sessions import DropOldestQueue
    from app.schemas import EndEnvelope, FrameEnvelope, FrameResult

    def fe(i):
        return FrameEnvelope(frame_id=i, timestamp_ms=0, width=1, height=1, pipeline_fps=1, image="x",
                             result=FrameResult(emergency_active=False, vehicles=[]))

    q = DropOldestQueue(2)
    for i in range(5):
        q.put_frame(fe(i))
    q.put_final(EndEnvelope())
    got = [q.get(0.1) for _ in range(3)]
    assert [g.frame_id for g in got[:2]] == [3, 4] and got[2].type == "end" and q.dropped == 3


def test_passthrough_adapter_end_to_end(tmp_path, mp4_bytes):
    from fastapi.testclient import TestClient

    from app.adapters.passthrough import PassthroughAdapter
    from app.config import Settings
    from app.main import create_app
    from conftest import upload

    c = TestClient(create_app(Settings(upload_dir=tmp_path / "u"), PassthroughAdapter()))
    sid = new_session(c, mp4_bytes)
    with c.websocket_connect(f"/sessions/{sid}/stream") as ws:
        msgs = collect(ws)
    assert msgs[-1] == {"type": "end"} and len(msgs) == 7
    assert all(m["result"] == {"emergency_active": False, "vehicles": []} for m in msgs[:-1])
