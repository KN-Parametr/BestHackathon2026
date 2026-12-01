"""Frame-level decision logic: candidates (+ scores) -> temporal confirmation -> challenge result.

No GStreamer, torch or OpenVINO imports: unit-testable anywhere.

With ``flash.mode == "gate"`` a track is only reported when BOTH hold:
  * the CNN rule: >= N of its last M classified frames score >= threshold (what the vehicle is), and
  * the flash rule: flash_score >= flash.threshold in >= K of its last L frames (lights are flashing).
YOLO saying "emergency_vehicle" lowers the CNN threshold (``yolo_prior_bonus``); a fresh CNN score
>= ``fast_cnn_score`` together with a strong flash score lowers N to ``fast_n`` (faster TTAL).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Sequence

from detection.flash import FlashConfig
from detection.result import ConfirmedVehicle, build_result
from detection.temporal import TemporalConfig, TemporalConfirmer


@dataclass(frozen=True)
class Candidate:
    track_id: int | None                      # None = untracked: never confirmed
    box: tuple[float, float, float, float]    # original-frame pixels (x1, y1, x2, y2)
    det_conf: float
    score: float | None = None                # FRESH emergency score this frame, None = not classified
    flash_score: float | None = None          # flashing evidence this frame (None = not computed)
    det_label: str | None = None              # YOLO class label of the box
    lightbar_box: tuple[float, float, float, float] | None = None


class FrameAnalyzer:
    def __init__(self, temporal: TemporalConfig, classify_interval: int = 1,
                 flash: FlashConfig | None = None) -> None:
        self.confirmer = TemporalConfirmer(temporal)
        self.classify_interval = max(1, classify_interval)
        self.flash = flash or FlashConfig()  # mode "off" -> behaviour identical to CNN + N-of-M only
        self.flash.validate()
        self._last_classified: dict[int, int] = {}
        self._flash_hist: dict[int, deque] = {}

    def needs_score(self, track_id: int | None, frame_index: int) -> bool:
        """Should this track be classified on this frame?

        New / active tracks are classified every frame (TTAL, cool-down counts classified frames);
        only tracks with a full, negative window are throttled to ``classify_interval``.
        """
        if track_id is None:
            return False
        last = self._last_classified.get(track_id)
        if last is None:
            return True
        interval = self.classify_interval if self.confirmer.is_stable(track_id) else 1
        return frame_index - last >= interval

    def process(
        self, frame_index: int, candidates: Sequence[Candidate], width: int, height: int
    ) -> dict:
        fl = self.flash
        gate = fl.mode == "gate"
        confirmed: list[ConfirmedVehicle] = []
        for c in candidates:
            if c.track_id is None:
                continue
            if c.score is not None:
                self._last_classified[c.track_id] = frame_index

            threshold = n = None
            if gate:
                base = self.confirmer.config.score_threshold
                if (c.det_label or "").lower() == fl.emergency_label:
                    threshold = max(0.0, base - fl.yolo_prior_bonus)
                if (c.score is not None and c.score >= fl.fast_cnn_score
                        and c.flash_score is not None and c.flash_score >= fl.strong_threshold):
                    n = fl.fast_n
            decision = self.confirmer.update(frame_index, c.track_id, c.score, threshold=threshold, n=n)

            active, flash_mean = decision.active, 1.0
            if gate:
                hist = self._flash_hist.setdefault(c.track_id, deque(maxlen=fl.l))
                hist.append(0.0 if c.flash_score is None else float(c.flash_score))
                flashing = sum(1 for s in hist if s >= fl.threshold)
                active = active and flashing >= fl.k
                flash_mean = sum(hist) / len(hist)
            if active:
                confirmed.append(ConfirmedVehicle(
                    c.box, c.det_conf, decision.mean_score * flash_mean, c.lightbar_box if gate else None))
        self.confirmer.prune(frame_index)
        alive = set(self.confirmer._tracks)  # drop interval bookkeeping of pruned tracks
        self._last_classified = {t: f for t, f in self._last_classified.items() if t in alive}
        self._flash_hist = {t: h for t, h in self._flash_hist.items() if t in alive}
        return build_result(confirmed, width, height)  # annotate from result['vehicles'] (same clamped boxes)
