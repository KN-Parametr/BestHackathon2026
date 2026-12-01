"""Per-track temporal confirmation of flashing emergency lights.

Pure Python (no GStreamer / torch), so it is unit-testable anywhere.

Rule: a track becomes *active* when at least ``n`` of its last ``m`` observations have an
emergency score >= ``score_threshold``. A single positive frame never activates a track when
``n >= 2``. Once active, the track stays active while the rule holds; when the rule stops
holding it is kept active for ``cooldown_frames`` more observed frames, then cleared.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class TemporalConfig:
    n: int = 3                     # positives required ...
    m: int = 5                     # ... within the last m observations
    score_threshold: float = 0.5   # per-frame emergency score counted as positive
    cooldown_frames: int = 15      # frames an active track stays active after the rule stops holding
    track_ttl_frames: int = 30     # drop state of tracks not seen for this many frames

    def validate(self) -> None:
        if self.n < 1 or self.m < 1:
            raise ValueError("temporal.n and temporal.m must be >= 1")
        if self.n > self.m:
            raise ValueError(f"temporal.n ({self.n}) must be <= temporal.m ({self.m})")
        if not 0.0 <= self.score_threshold <= 1.0:
            raise ValueError("temporal.score_threshold must be in [0, 1]")
        if self.cooldown_frames < 0 or self.track_ttl_frames < 1:
            raise ValueError("temporal.cooldown_frames must be >= 0 and track_ttl_frames >= 1")


@dataclass
class TrackState:
    scores: deque
    active: bool = False
    hold_left: int = 0
    last_seen: int = 0


@dataclass(frozen=True)
class TrackDecision:
    active: bool
    positives: int
    window_len: int
    mean_score: float  # mean emergency score over the current window, in [0, 1]


@dataclass
class TemporalConfirmer:
    config: TemporalConfig = field(default_factory=TemporalConfig)
    _tracks: dict[int, TrackState] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self.config.validate()

    def is_stable(self, track_id: int) -> bool:
        """Track has a full window of scores and is not (yet) active: it may be classified less often."""
        state = self._tracks.get(track_id)
        return state is not None and not state.active and len(state.scores) >= self.config.m

    def update(self, frame_index: int, track_id: int, score: float | None, *,
               threshold: float | None = None, n: int | None = None) -> TrackDecision:
        """Register one fresh observation (emergency score in [0, 1]) of a track and decide.

        ``score=None`` means "no new classification this frame": the track is marked as seen and
        its current decision is returned unchanged (window and cool-down only advance on fresh
        scores, so N/M/cool-down count classified observations).

        ``threshold`` / ``n`` optionally override the configured per-frame threshold and N for this
        call only (used for the YOLO prior and the strong-flash fast path); N never exceeds M.
        """
        cfg = self.config
        thr = cfg.score_threshold if threshold is None else threshold
        need = cfg.n if n is None else max(1, min(n, cfg.m))
        state = self._tracks.get(track_id)
        if state is None:
            state = self._tracks[track_id] = TrackState(scores=deque(maxlen=cfg.m))
        state.last_seen = frame_index
        if score is None:
            n_scores = len(state.scores)
            return TrackDecision(
                state.active, sum(1 for s in state.scores if s >= thr), n_scores,
                sum(state.scores) / n_scores if n_scores else 0.0,
            )
        state.scores.append(min(1.0, max(0.0, float(score))))

        positives = sum(1 for s in state.scores if s >= thr)
        holds = positives >= need
        if holds:
            state.active = True
            state.hold_left = cfg.cooldown_frames
        elif state.active:
            if state.hold_left > 0:
                state.hold_left -= 1
            else:
                state.active = False
        mean = sum(state.scores) / len(state.scores)
        return TrackDecision(state.active, positives, len(state.scores), mean)

    def prune(self, frame_index: int) -> None:
        """Forget tracks not observed for ``track_ttl_frames`` frames."""
        ttl = self.config.track_ttl_frames
        for tid in [t for t, s in self._tracks.items() if frame_index - s.last_seen > ttl]:
            del self._tracks[tid]

    def reset(self) -> None:
        self._tracks.clear()
