"""Pure-Python tests: temporal confirmation, result building, config (no GStreamer needed)."""

from pathlib import Path

import numpy as np
import pytest

from detection.analyzer import Candidate, FrameAnalyzer
from detection.classifier import letterbox_rgb
from detection.config import SRC_DIR, load_pipeline_config
from detection.result import ConfirmedVehicle, build_result, clamp_box, combine_confidence
from detection.temporal import TemporalConfig, TemporalConfirmer


def cfg(**kw):
    base = dict(n=3, m=5, score_threshold=0.5, cooldown_frames=2, track_ttl_frames=10)
    base.update(kw)
    return TemporalConfig(**base)


def test_single_positive_never_activates():
    c = TemporalConfirmer(cfg())
    decisions = [c.update(i, 1, s).active for i, s in enumerate([0, 0, 0.99, 0, 0, 0])]
    assert not any(decisions)


def test_n_of_m_activates_and_cooldown_clears():
    c = TemporalConfirmer(cfg())
    states = [c.update(i, 1, s).active for i, s in enumerate([0.9, 0.9, 0.9])]
    assert states == [False, False, True]
    # window [.9,.9,.9,0,0] still holds 3 positives, then positives slide out
    after = [c.update(3 + i, 1, 0.0).active for i in range(6)]
    assert after[0] and after[1]          # still holds
    assert after[-1] is False             # cleared once cool-down expired
    assert after.index(False) > 2         # not cleared the instant the rule stopped holding


def test_tracks_are_independent():
    c = TemporalConfirmer(cfg())
    for i in range(3):
        c.update(i, 1, 0.9)
        c.update(i, 2, 0.1)
    assert c.update(3, 1, 0.9).active and not c.update(3, 2, 0.1).active


def test_none_score_does_not_advance_window():
    c = TemporalConfirmer(cfg(n=2, m=3))
    c.update(0, 1, 0.9)
    for i in range(1, 5):
        assert not c.update(i, 1, None).active
    assert c.update(5, 1, 0.9).active


def test_prune_forgets_stale_tracks():
    c = TemporalConfirmer(cfg(track_ttl_frames=3))
    c.update(0, 7, 0.9)
    c.prune(10)
    assert 7 not in c._tracks


def test_invalid_temporal_config():
    with pytest.raises(ValueError):
        cfg(n=6, m=5).validate()


def test_clamp_box_bounds_and_degenerate():
    assert clamp_box((-10.4, -5, 2000, 500.6), 640, 480) == [0, 0, 640, 480]
    assert clamp_box((100, 100, 100.2, 300), 640, 480) is None
    assert clamp_box((700, 10, 800, 20), 640, 480) is None
    box = clamp_box((10.6, 20.4, 30.5, 40.5), 640, 480)
    assert all(isinstance(v, int) for v in box)


def test_build_result_contract():
    empty = build_result([], 640, 480)
    assert empty == {"emergency_active": False, "vehicles": []}
    r = build_result([ConfirmedVehicle((-5, 10, 700, 90), 0.9, 0.8),
                      ConfirmedVehicle((5, 5, 5, 5), 1.0, 1.0)], 640, 480)
    assert r["emergency_active"] is True and len(r["vehicles"]) == 1
    v = r["vehicles"][0]
    assert set(v) == {"confidence", "box_2d"}              # no lightbar unless estimated
    assert v["box_2d"] == [0, 10, 640, 90] and 0 <= v["confidence"] <= 1
    assert abs(v["confidence"] - 0.72) < 1e-6


def test_combine_confidence_range():
    assert combine_confidence(2.0, 5.0) == 1.0
    assert combine_confidence(-1, 0.5) == 0.0


def test_analyzer_confirms_only_flashing_vehicle():
    a = FrameAnalyzer(cfg(), classify_interval=1)
    result = None
    for i in range(4):
        result = a.process(i, [Candidate(1, (10, 10, 100, 100), 0.9, 0.95),
                               Candidate(2, (200, 10, 300, 100), 0.8, 0.05)], 640, 480)
        assert result["emergency_active"] == (i >= 2)
    assert len(result["vehicles"]) == 1 and result["vehicles"][0]["box_2d"] == [10, 10, 100, 100]
    # untracked candidates are never confirmed
    assert a.process(9, [Candidate(None, (1, 1, 50, 50), 0.9, 0.99)], 640, 480)["vehicles"] == []


def test_classify_interval_policy():
    a = FrameAnalyzer(cfg(), classify_interval=3)
    assert a.needs_score(1, 0)
    a.process(0, [Candidate(1, (1, 1, 50, 50), 0.9, 0.9)], 640, 480)
    assert a.needs_score(1, 1)  # window not full yet: new tracks are classified every frame
    for i in range(1, 5):
        a.process(i, [Candidate(1, (1, 1, 50, 50), 0.9, 0.0)], 640, 480)
    # window full and not active -> throttled to every 3rd frame
    assert not a.needs_score(1, 5) and not a.needs_score(1, 6) and a.needs_score(1, 7)


def test_letterbox_matches_training_layout():
    crop = np.full((50, 100, 3), 200, np.uint8)             # wide crop
    out = letterbox_rgb(crop, 128)
    assert out.shape == (128, 128, 3)
    assert (out[0, 0] == 114).all()                         # padding colour
    assert (out[64, 64] == 200).all() and out[31, 64, 0] == 114 and out[32, 64, 0] == 200  # 64 rows centred


def test_default_configs_load():
    for name in ("pipeline.yaml", "pipeline_intel.yaml"):
        c = load_pipeline_config(SRC_DIR / "configs" / name)
        assert c.vehicle_model.xml.is_absolute() and c.classifier.mode in ("openvino", "gvaclassify")
        assert c.temporal.n <= c.temporal.m
    assert load_pipeline_config(None).vehicle_model.device == "CPU"


def test_bad_config_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("vehicle_model:\n  xml: a.xml\nclassifier:\n  xml: b.xml\ntemporal:\n  n: 9\n  m: 3\n")
    with pytest.raises(ValueError):
        load_pipeline_config(p)
    with pytest.raises(FileNotFoundError):
        load_pipeline_config(tmp_path / "nope.yaml")


def test_missing_models_raise_clear_error(tmp_path):
    from detection.dls_pipeline import build_pipeline_string, check_models
    from detection.errors import ModelNotFoundError

    p = tmp_path / "c.yaml"
    p.write_text(f"vehicle_model:\n  xml: {tmp_path}/y.xml\nclassifier:\n  xml: {tmp_path}/c.xml\n")
    cfg = load_pipeline_config(p)
    with pytest.raises(ModelNotFoundError, match="y.xml"):
        check_models(cfg)
    s = build_pipeline_string(cfg, Path("/v.mp4"), "CPU", "CPU")
    assert "gvadetect" in s and "gvatrack" in s and "appsink" in s and "gvaclassify" not in s
