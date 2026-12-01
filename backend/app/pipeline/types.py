"""Plain data types shared by pipeline stages. No inference-runtime imports here."""

from dataclasses import dataclass, field
from typing import Iterator, Optional, Protocol

import numpy as np


class PipelineError(Exception):
    """A failure that should reach the client as an `error` message."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class Region:
    """A YOLO detection in original-frame pixel coordinates (x1, y1, x2, y2)."""

    label: str
    confidence: float
    box: tuple[float, float, float, float]
    track_id: Optional[int] = None


@dataclass
class Frame:
    image: np.ndarray  # BGR, original frame size
    pts_ms: float
    regions: list[Region] = field(default_factory=list)
    dropped_before: int = 0  # frames the pipeline skipped just before this one (inferred from timestamps)

    @property
    def height(self) -> int:
        return self.image.shape[0]

    @property
    def width(self) -> int:
        return self.image.shape[1]


class FramePipeline(Protocol):
    """Source of detected frames. No real implementation is integrated yet; tests use a fake."""

    def frames(self) -> Iterator[Frame]:
        """Blocking iterator. Raises PipelineError on failure."""

    def stop(self) -> None:
        """Thread-safe. Makes frames() finish promptly."""
