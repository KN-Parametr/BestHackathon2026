import base64
import threading
import types

import pytest

from app.adapters.base import FrameOutput
from app.serialization import SerializationError, build_envelope
from app.sessions import RegistryFull, SessionRegistry
from conftest import H, W, JpegAdapter, FakeAdapter, make_jpeg, new_session
from test_stream import VEH, collect


def test_ready_jpeg_is_not_reencoded():
    jpg = make_jpeg()
    env = build_envelope(FrameOutput(3, 120.0, None, {"emergency_active": False, "vehicles": []}, None,
                                     jpeg=jpg, width=W, height=H), 12.5, 50)
    assert base64.b64decode(env.image) == jpg
    assert (env.width, env.height, env.frame_id, env.pipeline_fps) == (W, H, 3, 12.5)


def test_ndarray_path_still_encodes():
    import numpy as np
    env = build_envelope(FrameOutput(0, 0.0, np.zeros((H, W, 3), np.uint8), {"emergency_active": False, "vehicles": []}),
                         1.0, 80)
    assert base64.b64decode(env.image)[:2] == b"\xff\xd8"


@pytest.mark.parametrize("kw", [dict(width=None, height=None), dict(jpeg=b"notjpeg")])
def test_bad_jpeg_inputs(kw):
    args = dict(jpeg=make_jpeg(), width=W, height=H)
    args.update(kw)
    with pytest.raises(SerializationError):
        build_envelope(FrameOutput(0, 0.0, None, {"emergency_active": False, "vehicles": []}, None, **args), 1.0, 80)


def test_jpeg_bounds_use_declared_size():
    bad = {"emergency_active": True, "vehicles": [{"confidence": 0.9, "box_2d": [0, 0, W + 1, 10]}]}
    with pytest.raises(SerializationError):
        build_envelope(FrameOutput(0, 0.0, None, bad, None, jpeg=make_jpeg(), width=W, height=H), 1.0, 80)


def test_stream_with_jpeg_adapter_and_extra_fields(make_client, mp4_bytes):
    jpg = make_jpeg()
    extra = {"emergency_active": True, "vehicles": [
        {"confidence": 0.9, "box_2d": [5, 5, 40, 30], "lightbar_box_2d": [6, 5, 20, 12], "vehicle_type": "police", "flash_hz": 3.1}]}
    c = make_client(JpegAdapter(jpg, n=4, results={1: extra}), queue_size=16)
    sid = new_session(c, mp4_bytes)
    with c.websocket_connect(f"/sessions/{sid}/stream") as ws:
        msgs = collect(ws)
    assert msgs[-1] == {"type": "end"} and len(msgs) == 5
    assert base64.b64decode(msgs[0]["image"]) == jpg
    assert msgs[1]["result"]["vehicles"][0] == {"confidence": 0.9, "box_2d": [5, 5, 40, 30], "lightbar_box_2d": [6, 5, 20, 12]}
    assert all(m["pipeline_fps"] > 0 for m in msgs[:-1])


def test_dlstreamer_adapter_maps_tuples_and_errors(monkeypatch, tmp_path):
    import sys
    from app.adapters.base import AdapterError
    from app.adapters.dlstreamer import DlStreamerAdapter
    from app.schemas import VideoInfo

    class PipelineError(RuntimeError):
        pass

    seen = {}

    def iter_analysis(mp4, cfg, cancel):
        seen["args"] = (mp4, cfg)
        yield 0, b"\xff\xd8a", {"emergency_active": False, "vehicles": []}, None
        yield 50, b"\xff\xd8b", {"emergency_active": False, "vehicles": []}, 20.0
        raise PipelineError("model missing")

    api = types.SimpleNamespace(iter_analysis=iter_analysis)
    errors = types.SimpleNamespace(PipelineError=PipelineError)
    monkeypatch.setitem(sys.modules, "detection.api", api)
    monkeypatch.setitem(sys.modules, "detection.errors", errors)
    info = VideoInfo(video_id="x", width=640, height=480, fps=25.0, frame_count=100)
    ad = DlStreamerAdapter("/cfg.yaml")
    it = ad.iter_analysis(str(tmp_path / "v.mp4"), threading.Event(), info)
    a, b = next(it), next(it)
    assert (a.width, a.height, a.jpeg, a.timestamp_ms) == (640, 480, b"\xff\xd8a", 0.0)
    assert b.timestamp_ms == 2000.0 and b.pipeline_fps == 20.0
    with pytest.raises(AdapterError, match="model missing"):
        next(it)
    assert str(seen["args"][1]) == "/cfg.yaml"


def test_registry_never_evicts_streaming():
    r = SessionRegistry(max_sessions=2, queue_size=2)
    a, b = r.create("v", "p"), r.create("v", "p")
    a.started = True
    c = r.create("v", "p")  # evicts b (idle), not a (streaming)
    assert r.get(a.session_id) is a and r.get(b.session_id) is None and r.get(c.session_id) is c
    c.started = True
    with pytest.raises(RegistryFull):
        r.create("v", "p")
    a.finished = True
    r.create("v", "p")
    assert r.get(a.session_id) is None


def test_session_removed_after_stream(make_client, mp4_bytes):
    c = make_client(FakeAdapter(n=2), queue_size=8)
    sid = new_session(c, mp4_bytes)
    with c.websocket_connect(f"/sessions/{sid}/stream") as ws:
        collect(ws)
    assert c.app.state.registry.get(sid) is None
