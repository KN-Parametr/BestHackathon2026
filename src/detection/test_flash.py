"""Flash-signal tests on synthetic crops (no GStreamer / models needed)."""

import numpy as np
import pytest

from detection.analyzer import Candidate, FrameAnalyzer
from detection.config import SRC_DIR, load_pipeline_config
from detection.flash import FlashConfig, FlashTracker, color_energy, light_roi
from detection.temporal import TemporalConfig

RED, BLUE, ORANGE, GRAY = (0, 0, 255), (255, 0, 0), (0, 140, 255), (60, 60, 60)  # BGR
FPS = 30.0


def crop(color=None, size=48, patch=14, offset=(4, 4)):
    img = np.full((size, size, 3), GRAY, np.uint8)
    if color is not None:
        y, x = offset
        img[y:y + patch, x:x + patch] = color
    return img


def run(colors, cfg=None, jitter=0, track=1, fps=FPS):
    """Feed one crop per frame; colors[i] is the light colour at frame i (None = off)."""
    tr = FlashTracker(cfg or FlashConfig(mode="gate"))
    rng = np.random.default_rng(0)
    last = None
    for i, c in enumerate(colors):
        off = (4 + int(rng.integers(-jitter, jitter + 1)),) * 2 if jitter else (4, 4)
        last = tr.update(track, i * 1000.0 / fps, crop(c, offset=off), (0, 0, 48, 48))
    return last


def blink(colors, period_frames, n):
    """Square wave: colors cycle every ``period_frames`` frames, n frames in total."""
    half = period_frames // 2
    return [colors[(i // half) % len(colors)] for i in range(n)]


def test_light_roi_uses_top_of_tall_boxes_and_whole_small_boxes():
    assert light_roi((0, 100, 80, 300), 0.45) == (0, 100, 80, 190)
    assert light_roi((0, 100, 80, 120), 0.45) == (0, 100, 80, 120)


def test_color_energy_separates_red_blue_and_ignores_orange():
    r, b, _ = color_energy(crop(RED))
    assert r > 0.05 and b == 0
    r, b, _ = color_energy(crop(BLUE))
    assert b > 0.05 and r == 0
    r, b, _ = color_energy(crop(ORANGE))
    assert r == 0 and b == 0


def test_steady_light_scores_zero():
    assert run([RED] * 40).score == 0.0          # brake light
    assert run([None] * 40).score == 0.0         # lights off
    assert run([ORANGE, None] * 20).score == 0.0  # indicator


def test_red_blue_flashing_scores_high_and_estimates_lightbar():
    res = run(blink([RED, BLUE], 8, 40))          # ~3.75 Hz alternation
    assert res.score >= 0.8
    assert res.lightbar_box is not None
    x1, y1, x2, y2 = res.lightbar_box
    assert 0 <= x1 < x2 <= 48 and 0 <= y1 < y2 <= 48


def test_single_colour_strobe_scores_but_lower_than_alternating():
    strobe = run(blink([RED, None], 10, 40))
    alt = run(blink([RED, BLUE], 10, 40))
    assert strobe.score > 0.5 and alt.score >= strobe.score


def test_flashing_survives_box_jitter():
    assert run(blink([RED, BLUE], 8, 40), jitter=2).score >= 0.5


def test_too_few_observations_scores_zero():
    assert run(blink([RED, BLUE], 8, 4)).score == 0.0


def test_empty_crop_is_handled():
    tr = FlashTracker(FlashConfig(mode="gate"))
    res = tr.update(1, 0.0, None, (0, 0, 1, 1))
    assert res.score == 0.0 and res.peak_energy == 0.0


def test_prune_forgets_stale_tracks():
    tr = FlashTracker(FlashConfig(mode="gate"))
    tr.update(1, 0.0, crop(RED), (0, 0, 48, 48))
    tr.prune(10_000.0, 3000.0)
    assert 1 not in tr._tracks


def test_invalid_flash_config():
    with pytest.raises(ValueError):
        FlashConfig(mode="nope").validate()
    with pytest.raises(ValueError):
        FlashConfig(k=5, l=3).validate()


# --- fusion in the analyzer -------------------------------------------------------------------

def temporal():
    return TemporalConfig(n=3, m=5, score_threshold=0.5, cooldown_frames=2, track_ttl_frames=10)


def feed(a, scores, flash, label=None, start=0):
    out = None
    for i, (s, f) in enumerate(zip(scores, flash)):
        out = a.process(start + i, [Candidate(1, (10, 10, 100, 100), 0.9, s, flash_score=f, det_label=label)], 640, 480)
    return out


def test_gate_requires_flashing_not_just_cnn():
    gate = FrameAnalyzer(temporal(), flash=FlashConfig(mode="gate"))
    assert feed(gate, [0.95] * 8, [0.0] * 8)["emergency_active"] is False        # parked ambulance, lights off
    off = FrameAnalyzer(temporal(), flash=FlashConfig(mode="off"))
    assert feed(off, [0.95] * 8, [0.0] * 8)["emergency_active"] is True          # previous behaviour


def test_gate_confirms_when_cnn_and_flash_agree_and_confidence_includes_flash():
    a = FrameAnalyzer(temporal(), flash=FlashConfig(mode="gate"))
    res = feed(a, [0.9] * 6, [0.7] * 6)
    assert res["emergency_active"] is True
    assert abs(res["vehicles"][0]["confidence"] - round(0.9 * 0.9 * 0.7, 4)) < 1e-6


def test_flash_alone_without_cnn_never_confirms():
    a = FrameAnalyzer(temporal(), flash=FlashConfig(mode="gate"))
    assert feed(a, [0.1] * 8, [1.0] * 8)["emergency_active"] is False            # distracting lights, ordinary car


def test_fast_path_lowers_n_for_strong_flash():
    fl = FlashConfig(mode="gate", k=1, l=1)
    fast = FrameAnalyzer(temporal(), flash=fl)
    assert feed(fast, [0.95, 0.95], [0.9, 0.9])["emergency_active"] is True      # N=2 instead of 3
    slow = FrameAnalyzer(temporal(), flash=fl)
    assert feed(slow, [0.95, 0.95], [0.6, 0.6])["emergency_active"] is False


def test_yolo_prior_lowers_cnn_threshold():
    fl = FlashConfig(mode="gate", k=1, l=1)
    assert feed(FrameAnalyzer(temporal(), flash=fl), [0.45] * 5, [0.7] * 5)["emergency_active"] is False
    assert feed(FrameAnalyzer(temporal(), flash=fl), [0.45] * 5, [0.7] * 5, label="emergency_vehicle")["emergency_active"] is True


def test_lightbar_box_only_reported_in_gate_mode_with_estimate():
    a = FrameAnalyzer(temporal(), flash=FlashConfig(mode="gate", k=1, l=1))
    for i in range(4):
        res = a.process(i, [Candidate(1, (10, 10, 100, 100), 0.9, 0.9, flash_score=0.9,
                                      lightbar_box=(20, 12, 60, 30))], 640, 480)
    assert res["vehicles"][0]["lightbar_box_2d"] == [20, 12, 60, 30]


def test_stable_negative_tracks_are_throttled_but_new_and_active_are_not():
    a = FrameAnalyzer(temporal(), classify_interval=3)
    for i in range(5):                                                           # fill window with negatives
        a.process(i, [Candidate(1, (1, 1, 50, 50), 0.9, 0.0)], 640, 480)
    assert not a.needs_score(1, 5) and not a.needs_score(1, 6) and a.needs_score(1, 7)
    assert a.needs_score(2, 5)                                                   # new track: always


def test_shipped_configs_parse_flash_section():
    for name in ("pipeline.yaml", "pipeline_intel.yaml"):
        c = load_pipeline_config(SRC_DIR / "configs" / name)
        assert c.flash.mode in ("off", "gate") and c.flash.k <= c.flash.l
