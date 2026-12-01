"""Frame-level decision logic: candidates (+ scores) -> temporal confirmation -> challenge result.

No GStreamer, torch or OpenVINO imports: unit-testable anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from detection.result import ConfirmedVehicle, build_result
from detection.temporal import TemporalConfig, TemporalConfirmer


@dataclass(frozen=True)
class Candidate:
    track_id: int | None                      # None = untracked: never confirmed
    box: tuple[float, float, float, float]    # original-frame pixels (x1, y1, x2, y2)
    det_conf: float
    score: float | None = None                # FRESH emergency score this frame, None = not classified


class FrameAnalyzer:
    def __init__(self, temporal: TemporalConfig, classify_interval: int = 1) -> None:
        self.confirmer = TemporalConfirmer(temporal)
        self.classify_interval = max(1, classify_interval)
        self._last_classified: dict[int, int] = {}

    def needs_score(self, track_id: int | None, frame_index: int) -> bool:
        """Should this track be classified on this frame (classify_interval policy)?"""
        if track_id is None:
            return False
        last = self._last_classified.get(track_id)
        return last is None or frame_index - last >= self.classify_interval

    def process(
        self, frame_index: int, candidates: Sequence[Candidate], width: int, height: int
    ) -> dict:
        confirmed: list[ConfirmedVehicle] = []
        for c in candidates:
            if c.track_id is None:
                continue
            if c.score is not None:
                self._last_classified[c.track_id] = frame_index
            decision = self.confirmer.update(frame_index, c.track_id, c.score)
            if decision.active:
                confirmed.append(ConfirmedVehicle(c.box, c.det_conf, decision.mean_score))
        self.confirmer.prune(frame_index)
        alive = set(self.confirmer._tracks)  # drop interval bookkeeping of pruned tracks
        self._last_classified = {t: f for t, f in self._last_classified.items() if t in alive}
        return build_result(confirmed, width, height)  # annotate from result['vehicles'] (same clamped boxes)
