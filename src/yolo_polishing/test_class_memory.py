from yolo_polishing.class_memory import ClassMemory, Detection, MemoryConfig


def test_established_class_resists_short_changes_and_allows_strong_evidence():
    memory = ClassMemory(MemoryConfig())
    box = (10, 20, 100, 60)

    def update(time, label, confidence):
        [(key, track, held)] = memory.update([Detection(box, label, confidence)], time)
        assert not held
        return key, track.label

    assert update(0.0, "other_vehicle", 0.9) == (1, "other_vehicle")
    for step in (0.25, 0.5, 0.75, 1.0):
        assert update(step, "other_vehicle", 0.9) == (1, "other_vehicle")
    assert update(1.1, "emergency_vehicle", 0.60) == (1, "other_vehicle")
    assert update(1.4, "emergency_vehicle", 0.60) == (1, "other_vehicle")
    assert update(1.5, "emergency_vehicle", 0.91) == (1, "other_vehicle")
    assert update(1.7, "emergency_vehicle", 0.92) == (1, "emergency_vehicle")


def test_a_missed_frame_breaks_switch_evidence_and_can_hold_the_old_box():
    memory = ClassMemory(MemoryConfig(hold_box_seconds=0.2))
    box = (10, 20, 100, 60)
    memory.update([Detection(box, "emergency_vehicle", 0.9)], 0.0)
    memory.update([Detection(box, "other_vehicle", 0.9)], 0.1)
    [(key, track, held)] = memory.update([], 0.2)
    assert (key, track.label, held) == (1, "emergency_vehicle", True)
    [(key, track, held)] = memory.update([Detection(box, "other_vehicle", 0.9)], 0.3)
    assert (key, track.label, held) == (1, "emergency_vehicle", False)
    assert not memory.update([], 0.6)
    [(key, _, _)] = memory.update([Detection(box, "other_vehicle", 0.9)], 0.9)
    assert key == 2


def test_emergency_requires_full_release_duration_even_at_high_confidence():
    memory = ClassMemory(MemoryConfig(emergency_release_seconds=3.0))
    box = (10, 20, 100, 60)

    def update(time, label):
        [(key, track, _)] = memory.update([Detection(box, label, 0.99)], time)
        assert key == 1
        return track.label

    assert update(0.0, "emergency_vehicle") == "emergency_vehicle"
    for step in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0):
        assert update(step, "other_vehicle") == "emergency_vehicle"
    assert update(3.25, "other_vehicle") == "other_vehicle"
    assert update(3.5, "emergency_vehicle") == "other_vehicle"
    assert update(3.75, "emergency_vehicle") == "emergency_vehicle"
