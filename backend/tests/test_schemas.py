import pytest
from pydantic import ValidationError

from app.schemas import FrameResult, Vehicle


def test_contract_shape_is_exact():
    result = FrameResult(emergency_active=True, vehicles=[Vehicle(confidence=0.92, box_2d=(120, 80, 260, 210))])
    assert result.model_dump() == {"emergency_active": True,
                                   "vehicles": [{"confidence": 0.92, "box_2d": (120, 80, 260, 210)}]}


def test_empty_result():
    assert FrameResult(emergency_active=False, vehicles=[]).model_dump() == {"emergency_active": False, "vehicles": []}


@pytest.mark.parametrize("active,vehicles", [(True, []), (False, [Vehicle(confidence=0.5, box_2d=(0, 0, 5, 5))])])
def test_active_must_match_vehicles(active, vehicles):
    with pytest.raises(ValidationError):
        FrameResult(emergency_active=active, vehicles=vehicles)


@pytest.mark.parametrize("box", [(-1, 0, 5, 5), (5, 0, 5, 5), (0, 5, 5, 5), (6, 0, 5, 5)])
def test_invalid_boxes_rejected(box):
    with pytest.raises(ValidationError):
        Vehicle(confidence=0.5, box_2d=box)


@pytest.mark.parametrize("confidence", [-0.1, 1.1])
def test_confidence_range(confidence):
    with pytest.raises(ValidationError):
        Vehicle(confidence=confidence, box_2d=(0, 0, 5, 5))


def test_upper_bounds_checked_against_frame():
    result = FrameResult(emergency_active=True, vehicles=[Vehicle(confidence=0.5, box_2d=(0, 0, 65, 5))])
    with pytest.raises(ValueError):
        result.check_bounds(64, 48)
    result.check_bounds(65, 48)
