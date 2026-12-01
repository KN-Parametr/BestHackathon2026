"""Per-track flashing-light signal from colour energy over time (no training, no GStreamer).

The CNN (classifier.py) was trained on still crops, so it recognises *what* a vehicle is, not whether
its beacons are *on*. This module adds the missing temporal evidence:

1. ``light_roi``      upper part of the vehicle box (where roof beacons are);
2. ``color_energy``   fraction of bright, saturated red / blue pixels in a 32x32 downscale of that ROI
                      (fractions, not pixel differences, so box jitter and camera motion matter little);
3. ``FlashTracker``   ring buffer of that signal per track over ``window_ms`` of *video time*;
                      the score is high only when the red+blue energy is strongly modulated and
                      crosses its mid level at least twice (>= ~1 flash cycle), i.e. steady brake
                      lights, orange indicators and street lamps score ~0.

Only numpy is imported at module level (cv2 lazily) so the config dataclass can be imported anywhere.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

FLASH_MODES = ("off", "gate")
SMALL = 32  # side of the downscaled ROI used for colour statistics

# HSV (OpenCV: H 0..179). Orange indicators (H ~10-25) are deliberately excluded.
V_MIN, S_MIN = 200, 100
RED_H_LOW, RED_H_HIGH = 10, 170
BLUE_H_LOW, BLUE_H_HIGH = 95, 130
EPS = 1e-6


@dataclass
class FlashConfig:
    mode: str = "off"                 # off = CNN + N-of-M only (previous behaviour) | gate = also require flashing
    window_ms: float = 1000.0         # video-time window of the colour signal
    min_obs: int = 6                  # observations needed in the window before a score is produced
    min_area: float = 0.02            # min fraction of red+blue pixels in the ROI at the signal peak
    min_modulation: float = 0.5       # (peak - trough) / peak needed for a full-strength score
    roi_top_fraction: float = 0.45    # upper share of the vehicle box that is searched for beacons
    threshold: float = 0.5            # flash_score counted as "flashing" for the K-of-L gate
    k: int = 3                        # flashing in at least k ...
    l: int = 6                        # ... of the last l frames of a track
    strong_threshold: float = 0.8     # flash_score that allows the fast path (see yolo_prior / fast_n)
    fast_n: int = 2                   # N used on the fast path (CNN >= fast_cnn_score and strong flash)
    fast_cnn_score: float = 0.9
    yolo_prior_bonus: float = 0.1     # classifier threshold is lowered by this when YOLO itself says "emergency"
    emergency_label: str = "emergency_vehicle"

    def validate(self) -> None:
        if self.mode not in FLASH_MODES:
            raise ValueError(f"flash.mode must be one of {FLASH_MODES}, got {self.mode!r}")
        if self.window_ms <= 0 or self.min_obs < 3:
            raise ValueError("flash.window_ms must be > 0 and min_obs >= 3")
        if not 0.0 < self.min_area < 1.0 or not 0.0 < self.min_modulation <= 1.0:
            raise ValueError("flash.min_area must be in (0, 1) and min_modulation in (0, 1]")
        if not 0.0 < self.roi_top_fraction <= 1.0:
            raise ValueError("flash.roi_top_fraction must be in (0, 1]")
        if self.k < 1 or self.l < self.k:
            raise ValueError("flash.k must be >= 1 and flash.l >= flash.k")
        if not 0.0 <= self.threshold <= 1.0 or not 0.0 <= self.strong_threshold <= 1.0:
            raise ValueError("flash.threshold and flash.strong_threshold must be in [0, 1]")
        if self.fast_n < 1 or self.yolo_prior_bonus < 0:
            raise ValueError("flash.fast_n must be >= 1 and yolo_prior_bonus >= 0")


def light_roi(box: Sequence[float], top_fraction: float = 0.45, min_height: float = 40.0) -> tuple[float, float, float, float]:
    """Upper part of a vehicle box; boxes shorter than ``min_height`` px are used whole."""
    x1, y1, x2, y2 = (float(v) for v in box)
    h = y2 - y1
    if h >= min_height:
        y2 = y1 + h * top_fraction
    return x1, y1, x2, y2


def color_energy(crop_bgr: np.ndarray) -> tuple[float, float, np.ndarray]:
    """(red fraction, blue fraction, label map SMALLxSMALL: 0 none / 1 red / 2 blue) of an ROI crop."""
    import cv2

    small = cv2.resize(crop_bgr, (SMALL, SMALL), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lit = (v >= V_MIN) & (s >= S_MIN)
    red = lit & ((h <= RED_H_LOW) | (h >= RED_H_HIGH))
    blue = lit & (h >= BLUE_H_LOW) & (h <= BLUE_H_HIGH)
    return float(red.mean()), float(blue.mean()), red.astype(np.int8) + 2 * blue.astype(np.int8)


@dataclass(frozen=True)
class FlashResult:
    score: float                                              # 0..1, 0 when there is no evidence of flashing
    peak_energy: float                                        # max red+blue fraction in the window (cheap colour gate)
    lightbar_box: tuple[float, float, float, float] | None = None  # only when score >= the lightbar threshold


@dataclass
class _Track:
    t: deque = field(default_factory=deque)
    red: deque = field(default_factory=deque)
    blue: deque = field(default_factory=deque)
    masks: deque = field(default_factory=deque)
    roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    last_seen_ms: float = 0.0


def _transitions(sig: np.ndarray, lo: float, hi: float) -> int:
    """Mid-level crossings with hysteresis (a quarter of the swing on each side)."""
    mid, band = (hi + lo) / 2.0, (hi - lo) / 4.0
    state, count = None, 0
    for x in sig:
        if x > mid + band:
            new = True
        elif x < mid - band:
            new = False
        else:
            continue
        if state is not None and new != state:
            count += 1
        state = new
    return count


def flash_score_from_signal(red: np.ndarray, blue: np.ndarray, cfg: FlashConfig) -> tuple[float, float]:
    """(score, peak_energy) from red/blue fraction series (oldest first)."""
    total = red + blue
    peak = float(total.max()) if len(total) else 0.0
    if len(red) < cfg.min_obs:
        return 0.0, peak

    def channel(sig: np.ndarray, min_peak: float) -> float:
        hi, lo = float(np.percentile(sig, 90)), float(np.percentile(sig, 10))
        if hi < min_peak:
            return 0.0
        modulation = (hi - lo) / (hi + EPS)
        trans = _transitions(sig, lo, hi)
        if trans < 2 or modulation <= 0.0:
            return 0.0
        return min(1.0, trans / 3.0) * min(1.0, modulation / cfg.min_modulation)

    # An alternating red/blue bar keeps red+blue ~constant, so each colour is checked on its own too.
    best = max(channel(total, cfg.min_area), channel(red, cfg.min_area / 2), channel(blue, cfg.min_area / 2))
    if best == 0.0:
        return 0.0, peak
    alt = 0.0
    if red.std() > EPS and blue.std() > EPS and red.max() >= cfg.min_area / 2 and blue.max() >= cfg.min_area / 2:
        alt = max(0.0, -float(np.corrcoef(red, blue)[0, 1]))  # red/blue alternate -> anti-correlated
    return float(best * (0.8 + 0.2 * alt)), peak


class FlashTracker:
    """Feeds ROI crops per track and returns a flash score. Time is video time (``timestamp_ms``)."""

    def __init__(self, cfg: FlashConfig, lightbar_threshold: float | None = None) -> None:
        cfg.validate()
        self.cfg = cfg
        self.lightbar_threshold = cfg.strong_threshold if lightbar_threshold is None else lightbar_threshold
        self._tracks: dict[int, _Track] = {}

    def update(self, track_id: int, timestamp_ms: float, crop_bgr: np.ndarray | None,
               roi: Sequence[float]) -> FlashResult:
        """Register one observation. ``crop_bgr`` None/empty counts as "nothing visible"."""
        cfg = self.cfg
        st = self._tracks.get(track_id)
        if st is None:
            st = self._tracks[track_id] = _Track()
        st.last_seen_ms = timestamp_ms
        st.roi = (float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3]))
        if crop_bgr is None or crop_bgr.shape[0] < 2 or crop_bgr.shape[1] < 2:
            r, b, mask = 0.0, 0.0, np.zeros((SMALL, SMALL), np.int8)
        else:
            r, b, mask = color_energy(crop_bgr)
        for dq, val in ((st.t, timestamp_ms), (st.red, r), (st.blue, b), (st.masks, mask)):
            dq.append(val)
        while st.t and st.t[0] < timestamp_ms - cfg.window_ms:
            for dq in (st.t, st.red, st.blue, st.masks):
                dq.popleft()
        score, peak = flash_score_from_signal(np.asarray(st.red), np.asarray(st.blue), cfg)
        lightbar = self._lightbar(st) if score >= self.lightbar_threshold else None
        return FlashResult(score, peak, lightbar)

    @staticmethod
    def _lightbar(st: _Track) -> tuple[float, float, float, float] | None:
        """Bounding box (frame pixels) of the pixels whose colour label changes inside the window."""
        stack = np.stack(list(st.masks))
        toggling = stack.max(axis=0) != stack.min(axis=0)  # on/off or red<->blue
        ys, xs = np.nonzero(toggling)
        if len(xs) < 2:
            return None
        x1, y1, x2, y2 = st.roi
        sx, sy = (x2 - x1) / SMALL, (y2 - y1) / SMALL
        return (x1 + xs.min() * sx, y1 + ys.min() * sy, x1 + (xs.max() + 1) * sx, y1 + (ys.max() + 1) * sy)

    def prune(self, now_ms: float, ttl_ms: float) -> None:
        for tid in [t for t, s in self._tracks.items() if now_ms - s.last_seen_ms > ttl_ms]:
            del self._tracks[tid]

    def reset(self) -> None:
        self._tracks.clear()
