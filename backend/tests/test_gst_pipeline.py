"""DL Streamer pipeline tests that run without GStreamer: description, conversions, selection and errors."""
from types import SimpleNamespace

import numpy as np
import pytest

from app.config import Settings
from app.pipeline import gst_pipeline
from app.pipeline.gst_pipeline import GstPipeline, bgrx_to_bgr, build_description, region_from_gva
from app.pipeline.opencv_pipeline import OpenCvPipeline
from app.pipeline.types import PipelineError
from app.pipeline.video_input import create_pipeline


@pytest.fixture
def model_dir(tmp_path):
    (tmp_path / "m.xml").write_text("<net/>")
    (tmp_path / "m.bin").write_bytes(b"w")
    (tmp_path / "labels.txt").write_text("ambulance\npolice\n")
    return tmp_path


def write_config(model_dir, extra=""):
    path = model_dir / "cfg.yaml"
    path.write_text(
        f'vehicle_model:\n  xml: "{model_dir / "m.xml"}"\n  labels: "{model_dir / "labels.txt"}"\n'
        f'  device: "CPU"\n  threshold: 0.35\n{extra}')
    return path


@pytest.fixture
def mp4(tmp_path):
    path = tmp_path / "v.mp4"
    path.write_bytes(b"not really a video")
    return str(path)


def code_of(fn, *args):
    with pytest.raises(PipelineError) as info:
        fn(*args)
    return info.value.code


def test_pipeline_selection(model_dir, mp4, monkeypatch):
    cfg = write_config(model_dir)
    monkeypatch.setattr(gst_pipeline, "load_gst", lambda: (object(), object()))
    pipeline = create_pipeline(mp4, Settings(pipeline="dlstreamer", detector_config=str(cfg)))
    assert isinstance(pipeline, GstPipeline)
    # default stays OpenCV; the file is not a real video, so it fails as unreadable (and proves OpenCV was chosen)
    assert Settings().pipeline == "opencv"
    assert code_of(create_pipeline, mp4, Settings()) == "unreadable"
    assert OpenCvPipeline  # imported for clarity


def test_description_has_expected_elements_and_defaults_to_opencv_preprocess(model_dir, mp4, monkeypatch):
    monkeypatch.setattr(gst_pipeline, "load_gst", lambda: (object(), object()))
    cfg = write_config(model_dir)
    desc = GstPipeline(mp4, Settings(detector_config=str(cfg))).description
    for part in ("filesrc", "decodebin3", "video/x-raw,format=BGRx", "gvadetect", "gvatrack",
                 "appsink name=out sync=true max-buffers=1 drop=true", "pre-process-backend=opencv",
                 "device=CPU", "threshold=0.35"):
        assert part in desc
    assert "gvawatermark" not in desc


def test_explicit_backend_and_overrides(model_dir, mp4, monkeypatch):
    monkeypatch.setattr(gst_pipeline, "load_gst", lambda: (object(), object()))
    cfg = write_config(model_dir, "  pre_process_backend: va-surface-sharing\n")
    settings = Settings(detector_config=str(cfg), device="GPU", detect_threshold=0.5)
    desc = build_description(mp4, gst_pipeline.load_detector_config(settings))
    assert "pre-process-backend=va-surface-sharing" in desc and "device=GPU" in desc and "threshold=0.5" in desc


def test_model_not_found(model_dir, mp4):
    (model_dir / "m.bin").unlink()
    cfg = write_config(model_dir)
    assert code_of(GstPipeline, mp4, Settings(detector_config=str(cfg))) == "model_not_found"
    assert code_of(GstPipeline, mp4, Settings(detector_config=str(model_dir / "nope.yaml"))) == "detector_config_invalid"


def test_dlstreamer_unavailable_without_gi(model_dir, mp4):
    pytest.importorskip("detection.config")
    try:
        import gi  # noqa: F401
        pytest.skip("gi is installed here")
    except ImportError:
        pass
    cfg = write_config(model_dir)
    assert code_of(GstPipeline, mp4, Settings(detector_config=str(cfg))) == "dlstreamer_unavailable"


def test_region_conversion():
    gva = SimpleNamespace(label=lambda: "ambulance", confidence=lambda: 0.8, object_id=lambda: 7,
                          rect=lambda: SimpleNamespace(x=10, y=20, w=30, h=40))
    region = region_from_gva(gva)
    assert (region.label, region.confidence, region.box, region.track_id) == ("ambulance", 0.8, (10.0, 20.0, 40.0, 60.0), 7)
    untracked = SimpleNamespace(label=lambda: None, confidence=lambda: 0.5, object_id=lambda: None,
                                rect=lambda: SimpleNamespace(x=0, y=0, w=1, h=1))
    assert region_from_gva(untracked).track_id is None


def test_bgrx_to_bgr_respects_stride():
    width, height, stride = 3, 2, 16  # 4 padding bytes per row
    raw = np.zeros((height, stride), np.uint8)
    for y in range(height):
        for x in range(width):
            raw[y, x * 4:x * 4 + 4] = (10 * y + x, 100, 200, 255)  # B, G, R, X
        raw[y, 12:] = 99
    image = bgrx_to_bgr(raw.tobytes(), width, height, stride)
    assert image.shape == (height, width, 3) and image.flags["C_CONTIGUOUS"]
    assert tuple(image[1, 2]) == (12, 100, 200)
    assert code_of(bgrx_to_bgr, raw.tobytes(), width, height, 8) == "pipeline_failed"


def test_raw_detection_overlay_changes_pixels_only_when_requested():
    from app.pipeline.annotate import annotate_jpeg
    from app.pipeline.types import Region
    from app.schemas import FrameResult
    import cv2

    image = np.zeros((48, 64, 3), np.uint8)
    result = FrameResult(emergency_active=False, vehicles=[])
    raw = [Region("car", 0.9, (10, 10, 40, 40), 1)]
    decode = lambda b: cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    plain = decode(annotate_jpeg(image, result, 10.0, 90))
    debug = decode(annotate_jpeg(image, result, 10.0, 90, raw))
    assert np.abs(plain.astype(int) - debug.astype(int)).sum() > 0
