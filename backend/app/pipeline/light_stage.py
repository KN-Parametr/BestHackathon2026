"""Flashing-light stage adapter.

PLACEHOLDER INTERFACE. The real model belongs to a teammate; its input shape, temporal window, crop
requirements, confidence meaning and runtime format are NOT decided. Agree on them with the model owner
before replacing StubAdapter. Nothing here should be read as the final contract.
"""

from dataclasses import dataclass
from typing import Optional, Protocol

import numpy as np


@dataclass(frozen=True)
class LightScore:
    confirmed: bool  # flashing confirmed over time for this track
    confidence: float  # end-to-end active-emergency confidence, 0..1 (semantics pending agreement)


class FlashingLightAdapter(Protocol):
    def update(
        self,
        track_id: Optional[int],
        crop: np.ndarray,
        box: tuple[int, int, int, int],
        pts_ms: float,
    ) -> Optional[LightScore]:
        """Called once per candidate per frame. None means no decision yet (not confirmed)."""

    def forget(self, track_id: int) -> None:
        """The track disappeared; drop any temporal state kept for it."""


class StubAdapter:
    """Never confirms anything, so emergency_active is always false until the real model is integrated."""

    def update(self, track_id, crop, box, pts_ms):
        return None

    def forget(self, track_id):
        return None
