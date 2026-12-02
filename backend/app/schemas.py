"""Pydantic models: HTTP bodies, the challenge result object and the WebSocket envelope.

The challenge object (FrameResult/Vehicle) must stay in sync with frontend/src/shared/contract.ts.
"""
from __future__ import annotations

from typing import Annotated, Literal, Union

from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator


class VideoInfo(BaseModel):
    video_id: str
    width: int
    height: int
    fps: float
    frame_count: int


class SessionCreate(BaseModel):
    video_id: str


class SessionCreated(BaseModel):
    session_id: str


class Health(BaseModel):
    status: Literal["ok"] = "ok"
    adapter: str


Box = tuple[int, int, int, int]


def _coerce_box(v: object) -> object:
    """Accept integer-ish numbers (e.g. 120.0 or 119.6) and round to int pixels."""
    if isinstance(v, (list, tuple)) and len(v) == 4:
        out = []
        for n in v:
            if isinstance(n, bool) or not isinstance(n, (int, float)) or n != n or abs(n) == float("inf"):
                raise ValueError("box coordinates must be finite numbers")
            out.append(int(round(n)))
        return tuple(out)
    raise ValueError("box must have exactly 4 numbers")


def _check_box(box: Box, w: int | None, h: int | None) -> None:
    x0, y0, x1, y1 = box
    if x0 < 0 or y0 < 0:
        raise ValueError("box coordinates must be >= 0")
    if x0 >= x1 or y0 >= y1:
        raise ValueError("box must satisfy x_min < x_max and y_min < y_max")
    if w is not None and x1 > w:
        raise ValueError(f"x_max {x1} exceeds frame width {w}")
    if h is not None and y1 > h:
        raise ValueError(f"y_max {y1} exceeds frame height {h}")


class Vehicle(BaseModel):
    confidence: float = Field(ge=0.0, le=1.0)
    box_2d: Box
    lightbar_box_2d: Box | None = None  # optional stretch goal; omitted when not estimated

    @field_validator("box_2d", "lightbar_box_2d", mode="before")
    @classmethod
    def _coerce(cls, v: object) -> object:
        return v if v is None else _coerce_box(v)

    @field_validator("box_2d", "lightbar_box_2d")
    @classmethod
    def _bounds(cls, v: Box | None, info: ValidationInfo) -> Box | None:
        """Frame bounds are checked when validated with context={'width': W, 'height': H}."""
        if v is not None:
            ctx = info.context or {}
            _check_box(v, ctx.get("width"), ctx.get("height"))
        return v


class FrameResult(BaseModel):
    """The challenge result object. Do not add or rename keys."""

    emergency_active: bool
    vehicles: list[Vehicle]

    @model_validator(mode="after")
    def _consistent(self) -> "FrameResult":
        if self.emergency_active != bool(self.vehicles):
            raise ValueError("emergency_active must be true if and only if vehicles is non-empty")
        return self


EMPTY_RESULT: dict = {"emergency_active": False, "vehicles": []}


def validate_result(result: object, width: int, height: int) -> FrameResult:
    """Validate an adapter result against the contract and the frame bounds."""
    return FrameResult.model_validate(result, context={"width": width, "height": height})


class FrameEnvelope(BaseModel):
    type: Literal["frame"] = "frame"
    frame_id: int = Field(ge=0)
    timestamp_ms: float = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    pipeline_fps: float = Field(ge=0)
    image: str  # base64 JPEG, no data: prefix
    result: FrameResult


class EndEnvelope(BaseModel):
    type: Literal["end"] = "end"


class ErrorEnvelope(BaseModel):
    type: Literal["error"] = "error"
    message: str


Envelope = Annotated[Union[FrameEnvelope, EndEnvelope, ErrorEnvelope], Field(discriminator="type")]
