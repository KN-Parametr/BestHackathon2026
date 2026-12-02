from yolo_polishing.class_memory import Detection
from yolo_polishing.light_context import EMERGENCY, ORDINARY, classify_with_lights


def test_hard_mode_protects_all_confirmed_tracks_and_downgrades_unconfirmed():
    detection = Detection((0, 0, 20, 20), EMERGENCY, 0.9)
    for key in (1, 2):
        result = classify_with_lights(key, detection, ORDINARY, {1, 2}, "hard", .2, .15)
        assert result.lights_confirmed and result.label == EMERGENCY
    result = classify_with_lights(3, detection, EMERGENCY, {1, 2}, "hard", .2, .15)
    assert result.label == ORDINARY and not result.lights_confirmed


def test_soft_mode_preserves_only_strong_adjusted_scores_and_releases_without_lights():
    high = Detection((0, 0, 20, 20), EMERGENCY, .9)
    low = Detection((0, 0, 20, 20), EMERGENCY, .6)
    assert classify_with_lights(2, high, EMERGENCY, {1}, "soft", .2, .15).label == EMERGENCY
    assert classify_with_lights(2, low, EMERGENCY, {1}, "soft", .2, .15).label == ORDINARY
    result = classify_with_lights(2, low, EMERGENCY, set(), "soft", .2, .15)
    assert result.label == EMERGENCY and result.emergency_score is None


def test_lightbar_cannot_pass_on_yolo_class_or_red_flashes_alone():
    from types import SimpleNamespace
    from yolo_polishing.light_context import is_verified_lightbar

    box = SimpleNamespace(x_min=4, y_min=1, x_max=14, y_max=5)
    metrics = SimpleNamespace(
        dominant_channel="red", num_samples=15, blue_transitions=0,
        full_blue_p2p=.25, band_rms=.12, band_ratio=.6, dominant_hz=4,
    )
    vehicle = SimpleNamespace(lightbar_box_2d=box, metrics=metrics)
    emergency = Detection((0, 0, 20, 20), EMERGENCY, .99)
    assert not is_verified_lightbar(vehicle, emergency)
    metrics.dominant_channel = "blue"
    assert not is_verified_lightbar(vehicle, emergency)
    metrics.blue_transitions = 4
    assert is_verified_lightbar(vehicle, emergency)
    box.y_min, box.y_max = 12, 16
    assert not is_verified_lightbar(vehicle, emergency)
