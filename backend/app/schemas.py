"""Typed messages. FrameResult is the exact challenge object; everything else is envelope."""

from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator


class Vehicle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confidence: float = Field(ge=0, le=1)
    box_2d: tuple[int, int, int, int]  # [x_min, y_min, x_max, y_max], original-frame pixels

    @model_validator(mode="after")
    def _check_box(self):
        x_min, y_min, x_max, y_max = self.box_2d
        if x_min < 0 or y_min < 0 or x_min >= x_max or y_min >= y_max:
            raise ValueError("box_2d must satisfy 0 <= x_min < x_max and 0 <= y_min < y_max")
        return self


class FrameResult(BaseModel):
    """The challenge result object. Do not add keys here without team agreement."""

    model_config = ConfigDict(extra="forbid")

    emergency_active: bool
    vehicles: list[Vehicle]

    @model_validator(mode="after")
    def _check_consistency(self):
        if self.emergency_active != bool(self.vehicles):
            raise ValueError("emergency_active must be true exactly when vehicles is non-empty")
        return self

    def check_bounds(self, width: int, height: int) -> None:
        for vehicle in self.vehicles:
            _, _, x_max, y_max = vehicle.box_2d
            if x_max > width or y_max > height:
                raise ValueError(f"box_2d {vehicle.box_2d} exceeds frame {width}x{height}")


# Client -> server.
class StartMessage(BaseModel):
    """Exactly one of video_id (an uploaded video) or path (absolute path readable by the backend)."""

    type: Literal["start"]
    video_id: Optional[str] = Field(None, pattern=r"^[0-9a-f]{32}$")
    path: Optional[str] = None

    @model_validator(mode="after")
    def _exactly_one_source(self):
        if (self.video_id is None) == (self.path is None):
            raise ValueError("give exactly one of video_id or path")
        return self


class StopMessage(BaseModel):
    type: Literal["stop"]


ClientMessage = TypeAdapter(Annotated[StartMessage | StopMessage, Field(discriminator="type")])


# Server -> client.
class FrameMessage(BaseModel):
    """Text message sent right before the binary annotated JPEG of the same frame."""

    type: Literal["frame"] = "frame"
    frame_id: int  # 0-based, strictly increasing over frames that were processed and delivered
    pts_ms: float
    width: int
    height: int
    pipeline_fps: float
    dropped_frames: int  # cumulative: dropped by the pipeline plus dropped from the send queue
    result: FrameResult


class StatusMessage(BaseModel):
    type: Literal["status"] = "status"
    state: Literal["started", "ended", "stopped"]


class ErrorMessage(BaseModel):
    type: Literal["error"] = "error"
    code: str
    message: str
