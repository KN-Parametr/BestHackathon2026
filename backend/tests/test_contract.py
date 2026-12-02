import pytest
from pydantic import ValidationError

from app.schemas import validate_result

V = {"confidence": 0.9, "box_2d": [10, 10, 30, 30]}


def ok(r):
    return validate_result(r, 64, 48)


def test_valid_and_empty():
    assert ok({"emergency_active": False, "vehicles": []}).vehicles == []
    assert ok({"emergency_active": True, "vehicles": [V]}).vehicles[0].box_2d == (10, 10, 30, 30)
    assert ok({"emergency_active": True, "vehicles": [dict(V, box_2d=[10.0, 10.2, 30, 29.6])]}).vehicles[0].box_2d == (10, 10, 30, 30)


@pytest.mark.parametrize("bad", [
    {"emergency_active": True, "vehicles": []},
    {"emergency_active": False, "vehicles": [V]},
    {"emergency_active": True, "vehicles": [dict(V, confidence=1.5)]},
    {"emergency_active": True, "vehicles": [dict(V, confidence=-0.1)]},
    {"emergency_active": True, "vehicles": [dict(V, box_2d=[-1, 0, 10, 10])]},
    {"emergency_active": True, "vehicles": [dict(V, box_2d=[30, 10, 10, 30])]},
    {"emergency_active": True, "vehicles": [dict(V, box_2d=[10, 30, 30, 30])]},
    {"emergency_active": True, "vehicles": [dict(V, box_2d=[0, 0, 65, 10])]},
    {"emergency_active": True, "vehicles": [dict(V, box_2d=[0, 0, 10, 49])]},
    {"emergency_active": True, "vehicles": [dict(V, box_2d=[0, 0, 10])]},
    {"emergency_active": True, "vehicles": [dict(V, lightbar_box_2d=[0, 0, 100, 10])]},
])
def test_rejects(bad):
    with pytest.raises(ValidationError):
        ok(bad)
