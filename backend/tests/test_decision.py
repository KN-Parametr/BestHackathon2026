from app.config import Settings
from app.pipeline.decision import Decider, clamp_box
from app.pipeline.light_stage import LightScore, StubAdapter
from app.pipeline.types import Region
from tests.conftest import make_frame


class FakeAdapter:
    def __init__(self, confirm_tracks=()):
        self.confirm_tracks, self.calls, self.forgotten = set(confirm_tracks), [], []

    def update(self, track_id, crop, box, pts_ms):
        self.calls.append((track_id, crop.shape, box))
        if track_id in self.confirm_tracks:
            return LightScore(confirmed=True, confidence=0.77)
        return LightScore(confirmed=False, confidence=0.1)

    def forget(self, track_id):
        self.forgotten.append(track_id)


def test_stub_never_confirms(region):
    result = Decider(Settings(), StubAdapter()).process(make_frame(regions=[region]))
    assert result.model_dump() == {"emergency_active": False, "vehicles": []}


def test_only_confirmed_tracks_appear_with_adapter_confidence():
    regions = [Region("ambulance", 0.99, (10, 10, 30, 30), 1), Region("police", 0.95, (0, 0, 20, 20), 2)]
    adapter = FakeAdapter(confirm_tracks={1})
    result = Decider(Settings(), adapter).process(make_frame(regions=regions))
    assert result.emergency_active
    assert [(v.confidence, v.box_2d) for v in result.vehicles] == [(0.77, (10, 10, 30, 30))]


def test_non_candidate_classes_not_sent_to_adapter():
    adapter = FakeAdapter(confirm_tracks={1})
    result = Decider(Settings(), adapter).process(make_frame(regions=[Region("other_vehicle", 0.9, (1, 1, 9, 9), 1)]))
    assert adapter.calls == [] and not result.emergency_active


def test_box_is_clamped_and_degenerate_boxes_skipped():
    regions = [Region("ambulance", 0.9, (-5, -5, 100, 100), 1), Region("ambulance", 0.9, (70, 10, 90, 20), 2)]
    result = Decider(Settings(), FakeAdapter({1, 2})).process(make_frame(64, 48, regions))
    assert [v.box_2d for v in result.vehicles] == [(0, 0, 64, 48)]


def test_clamp_box_rounds_outward():
    assert clamp_box((1.2, 2.2, 10.1, 11.9), 64, 48) == (1, 2, 11, 12)
    assert clamp_box((5, 5, 5, 9), 64, 48) is None


def test_stale_tracks_are_forgotten():
    adapter = FakeAdapter()
    decider = Decider(Settings(track_ttl_frames=2), adapter)
    decider.process(make_frame(regions=[Region("ambulance", 0.9, (1, 1, 9, 9), 7)]))
    for _ in range(3):
        decider.process(make_frame())
    assert adapter.forgotten == [7]
