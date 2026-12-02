"""Maszyna stanów migających świateł per track_id + automatyczna lokalizacja lightbar_box_2d."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import cv2
import numpy as np

from tracking.frequency import (
    FrequencyConfig,
    FrequencyMetrics,
    analyze_signal,
    analyze_spatial_temporal,
)
from tracking.photometry import (
    PhotometryConfig,
    analyze_roi_photometry,
    extract_canonical_roi,
    extract_delta_power_maps,
    padded_roi_bounds,
)


@dataclass(frozen=True)
class Box2D:
    """Prostokąt ograniczający w pikselach pełnej klatki [x_min, y_min, x_max, y_max]."""

    x_min: int
    y_min: int
    x_max: int
    y_max: int

    def to_tuple(self) -> tuple[int, int, int, int]:
        return (self.x_min, self.y_min, self.x_max, self.y_max)

    def to_list(self) -> list[int]:
        return [self.x_min, self.y_min, self.x_max, self.y_max]


@dataclass(frozen=True)
class VehicleObservation:
    """Pojedyncza detekcja pojazdu z Modelu 1 + trackera / ClassMemory (+ opcjonalnie gvaclassify)."""

    track_id: int
    label: str
    confidence: float
    box: Box2D
    classifier_score: float | None = None  # p(emergency) w [0, 1] z gvaclassify (ResNet-18 / CNN)
    is_held: bool = False                  # True gdy ClassMemory podtrzymuje ostatni box po chwilowym zaniku detekcji
    raw_label: str | None = None           # surowa klasa z YOLO przed pamięcią ClassMemory (chroni przed other_vehicle -> grace)


@dataclass(frozen=True)
class ActiveVehicle:
    """Wynik dla wykrytego pojazdu uprzywilejowanego (potwierdzonego miganiem lub w oknie weryfikacji)."""

    track_id: int
    vehicle_type: str
    confidence: float
    box_2d: Box2D
    lightbar_box_2d: Box2D | None
    flash_hz: float
    metrics: FrequencyMetrics
    classifier_score: float | None = None
    strobe_confirmed: bool = True


@dataclass(frozen=True)
class StrobeConfig:
    """Konfiguracja logiki decyzyjnej Fast-Attack / Slow-Release i lokalizacji belki."""

    photometry: PhotometryConfig = field(default_factory=PhotometryConfig)
    frequency: FrequencyConfig = field(default_factory=lambda: FrequencyConfig(min_strobe_hz=2.2))

    # Klasy traktowane jako służby (mają szybszy próg Fast-Attack)
    emergency_classes: tuple[str, ...] = ("emergency_vehicle", "ambulance", "police", "fire_truck")
    # Domyślnie analizujemy wyłącznie klasy pojazdów uprzywilejowanych wykryte przez Model 1
    analyze_classes: tuple[str, ...] = ("emergency_vehicle", "ambulance", "police", "fire_truck")
    min_box_px: int = 18

    # Progi Fast-Attack (niski TTAL) i potwierdzenia widmowego FFT (skalibrowane na 5 nagraniach)
    fast_p2p_thresh: float = 0.30
    min_peak_energy: float = 0.28
    fast_min_transitions: int = 3          # dla znanych służb (ambulance/police/fire_truck)
    other_vehicle_min_transitions: int = 4  # ostrzejsza bariera dla other_vehicle
    rb_alt_thresh: float = 0.45
    rb_min_channel_p2p: float = 0.20
    fft_band_rms_thresh: float = 0.10
    fft_band_ratio_thresh: float = 0.50

    # Ostrzejszy filtr dla wyłącznie czerwonych błysków na klasie other_vehicle (ochrona przed światłami stopu)
    other_vehicle_red_only_band_rms: float = 0.19
    other_vehicle_red_only_band_ratio: float = 0.72
    other_vehicle_red_only_transitions: int = 6
    other_vehicle_red_only_p2p: float = 0.42

    # Ochrona przed deformacją ROI pojazdów wjeżdżających/wyjeżdżających przy krawędzi klatki
    edge_margin_px: int = 4
    edge_min_box_width: int = 110
    edge_max_width_delta: float = 0.05

    # Podtrzymanie przez ciemne klatki między błyskami + wygaszanie starych tracków
    hold_seconds: float = 0.75
    # Okno weryfikacji bez migania (grace period): nowy emergency_vehicle (>= grace_min_confidence)
    # jest od razu wykryty, a jeśli przez unconfirmed_grace_seconds nie pojawi się miganie -> znika.
    # Domyślnie 0.0 w klasie bazowej (wsteczna kompatybilność); w stage_strobe.yaml ustawiane na 2.0 s.
    unconfirmed_grace_seconds: float = 0.0
    grace_min_confidence: float = 0.55
    grace_min_frames: int = 3
    stale_track_seconds: float = 2.0
    map_window_frames: int = 14
    lightbar_ema_alpha: float = 0.35
    max_lightbar_area_ratio: float = 0.55

    # Tryb analizy świateł: 'delta' (2D stały punkt Δ-power Blue/Red, bez aureoli) lub 'classic' (4 strefy HSV)
    mode: str = "delta"
    enable_white_flash: bool = False

    # Asymetryczne progi trybu 'delta' (wymóg >=5 przejść ON<->OFF = 2.5 pełnego cyklu + czyste 2D FFT)
    delta_min_transitions: int = 5
    delta_min_band_ratio: float = 0.58
    blue_fast_p2p_thresh: float = 0.28
    blue_fft_band_rms_thresh: float = 0.09
    blue_fft_band_ratio_thresh: float = 0.58
    white_fft_band_rms_thresh: float = 0.14
    white_fft_band_ratio_thresh: float = 0.62
    white_min_p2p: float = 0.35
    white_min_transitions: int = 4
    white_min_hz: float = 2.5

    # Końcowa deduplikacja NMS aktywnych boxów i wspólnych lightbar_box_2d
    nms_iou_thresh: float = 0.45
    nms_containment_thresh: float = 0.78
    nms_lightbar_iou_thresh: float = 0.50
    nms_lightbar_containment_thresh: float = 0.75

    # Mostek ciągłości track_id przy krótkich (1–4 kl.) zanikach z zero-term-imageless
    track_bridge_max_gap_frames: int = 4
    track_bridge_iou_thresh: float = 0.45

    # Bramka opcjonalnego klasyfikatora ROI (gvaclassify: ResNet-18 / VehicleCNN)
    require_classifier: bool = False
    classifier_threshold: float = 0.50
    classifier_ema_alpha: float = 0.45
    classifier_hold_min_score: float = 0.42
    classifier_reclassify_interval: int = 3
    classify_only: bool = False


@dataclass
class _TrackState:
    # 4 strefy (tryb classic) + stosy 2D [24, 32] (tryb delta)
    zones: list[tuple[deque[float], deque[float], deque[float]]]
    maps: deque[np.ndarray]
    blue_maps: deque[np.ndarray]
    red_maps: deque[np.ndarray]
    white_maps: deque[np.ndarray]
    hold_remaining: int = 0
    vehicle_timeout_remaining: int = 0
    grace_granted: bool = False
    grace_conf_streak: int = 0
    raw_other_streak: int = 0
    last_seen_frame: int = 0
    prev_box_w: int = 0
    last_box: Box2D | None = None
    last_label: str = ""
    last_rel_lightbar: tuple[float, float, float, float] | None = None
    last_strobe_map: np.ndarray | None = None
    last_hz: float = 0.0
    last_metrics: FrequencyMetrics | None = None
    cls_ema: float | None = None
    cls_confirmed_frames: int = 0
    last_raw_cls_score: float | None = None
    frames_since_cls_update: int = 0


def _localize_lightbar_from_score_map(
    score_map: np.ndarray,
    max_area_ratio: float = 0.28,
    min_peak: float = 0.06,
) -> tuple[float, float, float, float] | None:
    """Wyznacza względny prostokąt migającej belki z 2D mapy pulsowania lub widmowej mapy 2D FFT."""
    peak = float(score_map.max())
    if peak < min_peak:
        return None

    thr = max(min_peak, 0.50 * peak)
    binary = (score_map >= thr).astype(np.uint8)
    kernel = np.ones((2, 3), dtype=np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels <= 1:
        return None

    h, w = score_map.shape
    max_box_area = max_area_ratio * (h * w)
    best_idx = -1
    best_energy = 0.0
    for idx in range(1, num_labels):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        if area < 1 or (bw * bh) > max_box_area:
            continue
        energy = float(score_map[labels == idx].sum())
        if energy > best_energy:
            best_energy = energy
            best_idx = idx

    if best_idx < 0:
        py, px = np.unravel_index(int(np.argmax(score_map)), score_map.shape)
        x1 = max(0, int(px) - 2)
        y1 = max(0, int(py) - 1)
        x2 = min(w, int(px) + 3)
        y2 = min(h, int(py) + 2)
        return (x1 / w, y1 / h, x2 / w, y2 / h)

    x = int(stats[best_idx, cv2.CC_STAT_LEFT])
    y = int(stats[best_idx, cv2.CC_STAT_TOP])
    bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
    bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])

    x1 = max(0, x - 1)
    y1 = max(0, y - 1)
    x2 = min(w, x + bw + 1)
    y2 = min(h, y + bh + 1)
    return (x1 / w, y1 / h, x2 / w, y2 / h)


def _localize_lightbar_relative(
    maps: deque[np.ndarray],
    max_area_ratio: float = 0.28,
) -> tuple[float, float, float, float] | None:
    """Wyznacza zwarty względny prostokąt migającej belki (rx1, ry1, rx2, ry2) w [0, 1]^4."""
    if len(maps) < 2:
        return None

    stack = np.stack(list(maps), axis=0)  # [T, 24, 32]
    pulse_map = stack.max(axis=0) - stack.min(axis=0)
    return _localize_lightbar_from_score_map(pulse_map, max_area_ratio=max_area_ratio, min_peak=0.12)


def _project_relative_box(
    rel: tuple[float, float, float, float],
    padded_bounds: tuple[int, int, int, int],
    frame_w: int,
    frame_h: int,
) -> Box2D:
    px1, py1, px2, py2 = padded_bounds
    pw = max(1, px2 - px1)
    ph = max(1, py2 - py1)

    lx1 = max(0, min(frame_w - 2, int(round(px1 + rel[0] * pw))))
    ly1 = max(0, min(frame_h - 2, int(round(py1 + rel[1] * ph))))
    lx2 = max(lx1 + 1, min(frame_w - 1, int(round(px1 + rel[2] * pw))))
    ly2 = max(ly1 + 1, min(frame_h - 1, int(round(py1 + rel[3] * ph))))
    return Box2D(lx1, ly1, lx2, ly2)


def _box_area(b: Box2D) -> int:
    return max(0, b.x_max - b.x_min) * max(0, b.y_max - b.y_min)


def _overlap_metrics(a: Box2D, b: Box2D) -> tuple[float, float]:
    """Zwraca (IoU, containment = inter / min(area_a, area_b)) dla pary prostokątów."""
    ix1 = max(a.x_min, b.x_min)
    iy1 = max(a.y_min, b.y_min)
    ix2 = min(a.x_max, b.x_max)
    iy2 = min(a.y_max, b.y_max)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0, 0.0
    area_a = max(1, _box_area(a))
    area_b = max(1, _box_area(b))
    union = max(1, area_a + area_b - inter)
    return inter / float(union), inter / float(min(area_a, area_b))


def _deduplicate_active(
    active: list[ActiveVehicle],
    iou_thresh: float = 0.45,
    containment_thresh: float = 0.78,
    lightbar_iou_thresh: float = 0.50,
    lightbar_containment_thresh: float = 0.75,
) -> list[ActiveVehicle]:
    """Usuwa nakładające się duplikaty na tym samym pojeździe (po box_2d lub wspólnym lightbar_box_2d)."""
    if len(active) <= 1:
        return active

    ordered = sorted(
        active,
        key=lambda v: (v.strobe_confirmed, v.confidence, -_box_area(v.box_2d)),
        reverse=True,
    )
    kept: list[ActiveVehicle] = []
    for cand in ordered:
        is_dup = False
        for prev in kept:
            iou, contain = _overlap_metrics(cand.box_2d, prev.box_2d)
            if iou >= iou_thresh or contain >= containment_thresh:
                is_dup = True
                break
            if cand.lightbar_box_2d is not None and prev.lightbar_box_2d is not None:
                lb_iou, lb_contain = _overlap_metrics(cand.lightbar_box_2d, prev.lightbar_box_2d)
                if lb_iou >= lightbar_iou_thresh or lb_contain >= lightbar_containment_thresh:
                    is_dup = True
                    break
        if not is_dup:
            kept.append(cand)
    return kept


class StrobeDetector:
    """Wieloobiektowy detektor migających świateł uprzywilejowanych (per track_id)."""

    def __init__(self, fps: float = 30.0, cfg: StrobeConfig = StrobeConfig()) -> None:
        self.fps = max(1.0, float(fps))
        self.cfg = cfg
        self._window_len = max(
            cfg.frequency.min_samples_fft,
            int(round(cfg.frequency.window_seconds * self.fps)),
        )
        self._hold_frames = max(3, int(round(cfg.hold_seconds * self.fps)))
        self._grace_frames = (
            max(1, int(round(cfg.unconfirmed_grace_seconds * self.fps)))
            if cfg.unconfirmed_grace_seconds > 0.0
            else 0
        )
        self._stale_frames = max(15, int(round(cfg.stale_track_seconds * self.fps)))
        self._tracks: dict[int, _TrackState] = {}
        self._frame_idx = 0

    def reset(self) -> None:
        self._tracks.clear()
        self._frame_idx = 0

    def _should_analyze(self, obs: VehicleObservation) -> bool:
        bw = obs.box.x_max - obs.box.x_min
        bh = obs.box.y_max - obs.box.y_min
        if bw < self.cfg.min_box_px or bh < self.cfg.min_box_px:
            return False
        if self.cfg.analyze_classes and obs.label not in self.cfg.analyze_classes:
            return False
        return True

    def _is_edge_distorted(self, box: Box2D, prev_w: int, frame_w: int) -> bool:
        """Wykrywa szybko kurczący/rosnący box ucięty przez lewą/prawą krawędź kadru."""
        c = self.cfg
        touches_edge = box.x_min <= c.edge_margin_px or box.x_max >= (frame_w - 1 - c.edge_margin_px)
        if not touches_edge:
            return False
        bw = max(1, box.x_max - box.x_min)
        if bw < c.edge_min_box_width:
            return True
        if prev_w > 0:
            delta_ratio = abs(bw - prev_w) / float(max(bw, prev_w))
            if delta_ratio > c.edge_max_width_delta:
                return True
        return False

    def _evaluate_trigger(self, label: str, metrics: FrequencyMetrics) -> bool:
        c = self.cfg
        is_known_emergency = label in c.emergency_classes
        min_tr = c.fast_min_transitions if is_known_emergency else c.other_vehicle_min_transitions

        has_blue_strobe = metrics.full_blue_p2p >= 0.25 and metrics.blue_transitions >= min_tr
        has_rb_alternation = (
            metrics.rb_alternation >= c.rb_alt_thresh
            and min(metrics.full_blue_p2p, metrics.full_red_p2p) >= c.rb_min_channel_p2p
            and min(metrics.blue_transitions, metrics.red_transitions) >= 2
        )

        # Dla klasy other_vehicle z sygnałem wyłącznie czerwonym (bez niebieskiego):
        # wymagamy wyraźnego okresowego widma FFT (odrzuca światła stopu i mijane szyldy,
        # a wykrywa naprzemienne czerwone lampy wozów strażackich!).
        if not is_known_emergency and not has_blue_strobe and not has_rb_alternation:
            return (
                metrics.num_samples >= c.frequency.min_samples_fft
                and metrics.band_rms >= c.other_vehicle_red_only_band_rms
                and metrics.band_ratio >= c.other_vehicle_red_only_band_ratio
                and metrics.red_transitions >= c.other_vehicle_red_only_transitions
                and metrics.full_red_p2p >= c.other_vehicle_red_only_p2p
                and c.frequency.min_strobe_hz <= metrics.dominant_hz <= c.frequency.max_strobe_hz
            )

        # Ścieżka 1: Naprzemienność Red<->Blue (obydwa kanały potwierdzone >= 2 przejściami)
        if has_rb_alternation:
            return True

        # Ścieżka 2: Fast-Attack (minimalny TTAL ~200 ms)
        fast_hit = (
            metrics.num_samples >= c.frequency.min_samples_fast
            and metrics.peak_to_peak >= c.fast_p2p_thresh
            and metrics.max_energy >= c.min_peak_energy
            and metrics.transitions >= min_tr
        )
        if fast_hit:
            return True

        # Ścieżka 3: Potwierdzenie widmowe FFT w paśmie [min_strobe_hz, max_strobe_hz]
        full_p2p = max(metrics.full_blue_p2p, metrics.full_red_p2p)
        fft_hit = (
            metrics.num_samples >= c.frequency.min_samples_fft
            and metrics.band_rms >= c.fft_band_rms_thresh
            and metrics.band_ratio >= c.fft_band_ratio_thresh
            and full_p2p >= 0.26
            and metrics.transitions >= min_tr
            and c.frequency.min_strobe_hz <= metrics.dominant_hz <= c.frequency.max_strobe_hz
        )
        return fft_hit

    def _evaluate_delta_trigger(self, label: str, metrics: FrequencyMetrics) -> bool:
        """Asymetryczny wyzwalacz dla trybu 2D Δ-power (wymaga >=5 przejść ON<->OFF = 2.5 cyklu + 2D FFT)."""
        c = self.cfg
        is_known_emergency = label in c.emergency_classes
        min_tr = c.delta_min_transitions if is_known_emergency else max(c.delta_min_transitions + 1, c.other_vehicle_min_transitions)
        min_ratio = max(c.delta_min_band_ratio, c.fft_band_ratio_thresh)
        blue_min_hz = min(2.0, c.frequency.min_strobe_hz)

        # Ścieżka 1: Naprzemienność Red<->Blue w stałych punktach pojazdu
        if (
            metrics.rb_alternation >= c.rb_alt_thresh
            and min(metrics.full_blue_p2p, metrics.full_red_p2p) >= 0.18
            and min(metrics.blue_transitions, metrics.red_transitions) >= 2
        ):
            return True

        # Ścieżka 2: Niebieskie światła (wymagane pełne 2D FFT >= 12 kl. + >=5 przejść ON<->OFF = 2.5 cyklu)
        blue_fft_ok = (
            metrics.num_samples >= c.frequency.min_samples_fft
            and metrics.full_blue_p2p >= 0.24
            and metrics.blue_transitions >= min_tr
            and metrics.band_rms >= c.blue_fft_band_rms_thresh
            and metrics.band_ratio >= max(min_ratio, c.blue_fft_band_ratio_thresh)
            and blue_min_hz <= metrics.dominant_hz <= c.frequency.max_strobe_hz
        )
        if blue_fft_ok:
            return True

        # Ścieżka 3: Czerwone światła (pomarańcz wykluczony; dla other_vehicle ostrzejsze FFT)
        if not is_known_emergency:
            red_other_ok = (
                metrics.num_samples >= c.frequency.min_samples_fft
                and metrics.band_rms >= c.other_vehicle_red_only_band_rms
                and metrics.band_ratio >= c.other_vehicle_red_only_band_ratio
                and metrics.red_transitions >= c.other_vehicle_red_only_transitions
                and metrics.full_red_p2p >= c.other_vehicle_red_only_p2p
                and c.frequency.min_strobe_hz <= metrics.dominant_hz <= c.frequency.max_strobe_hz
            )
            return red_other_ok

        # Czysty kanał czerwony wymaga pełnego 2D FFT (>=12 kl.) oraz >=5 przejść ON<->OFF
        red_fft_ok = (
            metrics.num_samples >= c.frequency.min_samples_fft
            and metrics.full_red_p2p >= 0.28
            and metrics.red_transitions >= min_tr
            and metrics.band_rms >= c.fft_band_rms_thresh
            and metrics.band_ratio >= min_ratio
            and c.frequency.min_strobe_hz <= metrics.dominant_hz <= c.frequency.max_strobe_hz
        )
        if red_fft_ok:
            return True

        # Ścieżka 4: Czysto biały stroboskop na dachu/grillu (bez aureoli, wyłącznie ścisłe 2D FFT)
        if c.enable_white_flash and metrics.num_samples >= c.frequency.min_samples_fft:
            w_min_hz = max(c.white_min_hz, c.frequency.min_strobe_hz)
            white_fft_ok = (
                metrics.full_white_p2p >= c.white_min_p2p
                and metrics.white_transitions >= c.white_min_transitions
                and metrics.white_band_rms >= c.white_fft_band_rms_thresh
                and metrics.white_band_ratio >= c.white_fft_band_ratio_thresh
                and w_min_hz <= metrics.white_dominant_hz <= c.frequency.max_strobe_hz
            )
            if white_fft_ok:
                return True

        return False

    def _update_classifier_gate(
        self, state: _TrackState, score: float | None
    ) -> tuple[bool, bool]:
        """Aktualizuje wygładzone p(emergency) per track_id (odporne na powtórzenia z reclassify-interval).

        Zwraca (cls_ok_now, cls_can_hold):
          - cls_ok_now: klasyfikator potwierdza pojazd w bieżącej klatce (EMA >= próg),
          - cls_can_hold: track miał >=2 niezależne potwierdzenia i może utrzymać alert podczas zakrętu.
        """
        c = self.cfg
        is_new_eval = False
        if score is not None:
            clamped = max(0.0, min(1.0, float(score)))
            interval = max(1, int(c.classifier_reclassify_interval))
            if (
                state.last_raw_cls_score is None
                or abs(clamped - state.last_raw_cls_score) > 1e-4
                or state.frames_since_cls_update >= interval
            ):
                is_new_eval = True
                state.last_raw_cls_score = clamped
                state.frames_since_cls_update = 1
                if state.cls_ema is None or c.classifier_ema_alpha >= 1.0:
                    state.cls_ema = clamped
                else:
                    a = max(0.05, min(1.0, c.classifier_ema_alpha))
                    state.cls_ema = a * clamped + (1.0 - a) * state.cls_ema
            else:
                state.frames_since_cls_update += 1

        if not c.require_classifier:
            return True, True

        if state.cls_ema is None:
            return False, False

        cls_ok_now = state.cls_ema >= c.classifier_threshold
        if cls_ok_now and is_new_eval:
            state.cls_confirmed_frames += 1

        # Histereza na zakrętach: wymaga min. 2 NIEZALEŻNYCH potwierdzeń i EMA >= 0.42
        # (eliminuje fałszywy alarm z 1 szumnej klatki powielonej przez reclassify-interval=3).
        cls_can_hold = cls_ok_now or (
            state.cls_confirmed_frames >= 2 and state.cls_ema >= c.classifier_hold_min_score
        )
        return cls_ok_now, cls_can_hold

    def _bridge_lost_track(
        self, obs: VehicleObservation, current_obs_ids: set[int]
    ) -> _TrackState | None:
        """Przejmuje historię niedawno zaginionego tracka (1-4 kl. przerwy) o wysokim IoU."""
        max_gap = self.cfg.track_bridge_max_gap_frames
        if max_gap <= 0:
            return None

        best_tid: int | None = None
        best_iou = self.cfg.track_bridge_iou_thresh
        for tid, st in self._tracks.items():
            if tid in current_obs_ids or st.last_box is None:
                continue
            gap = self._frame_idx - st.last_seen_frame
            if gap < 1 or gap > max_gap:
                continue
            iou, _ = _overlap_metrics(obs.box, st.last_box)
            if iou >= best_iou:
                best_iou = iou
                best_tid = tid

        if best_tid is None:
            return None

        bridged = self._tracks.pop(best_tid)
        self._tracks[obs.track_id] = bridged
        return bridged

    def update(
        self,
        frame_bgr: np.ndarray,
        observations: list[VehicleObservation],
    ) -> list[ActiveVehicle]:
        """Przetwarza pojazdy w bieżącej klatce (weryfikacja klasyfikatora + miganie świateł + NMS)."""
        self._frame_idx += 1
        frame_h, frame_w = frame_bgr.shape[:2]
        active: list[ActiveVehicle] = []
        empty_metrics = FrequencyMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0.0)
        current_obs_ids = {obs.track_id for obs in observations}
        use_delta = self.cfg.mode.lower() == "delta"

        for obs in observations:
            if not self._should_analyze(obs):
                continue

            state = self._tracks.get(obs.track_id)
            if state is None:
                state = self._bridge_lost_track(obs, current_obs_ids)
            if state is None:
                state = _TrackState(
                    zones=[
                        (
                            deque(maxlen=self._window_len),
                            deque(maxlen=self._window_len),
                            deque(maxlen=self._window_len),
                        )
                        for _ in range(3)
                    ],
                    maps=deque(maxlen=self.cfg.map_window_frames),
                    blue_maps=deque(maxlen=self._window_len),
                    red_maps=deque(maxlen=self._window_len),
                    white_maps=deque(maxlen=self._window_len),
                )
                self._tracks[obs.track_id] = state

            box_w = max(1, obs.box.x_max - obs.box.x_min)
            edge_distorted = self._is_edge_distorted(obs.box, state.prev_box_w, frame_w)
            state.prev_box_w = box_w
            state.last_seen_frame = self._frame_idx
            state.last_box = obs.box
            state.last_label = obs.label

            cls_ok_now, cls_can_hold = self._update_classifier_gate(state, obs.classifier_score)

            # Tryb --stage classify (samo YOLO + ResNet-18/CNN + NMS, bez analizatora świateł)
            if self.cfg.classify_only:
                if cls_ok_now:
                    active.append(
                        ActiveVehicle(
                            track_id=obs.track_id,
                            vehicle_type=obs.label,
                            confidence=obs.confidence,
                            box_2d=obs.box,
                            lightbar_box_2d=None,
                            flash_hz=0.0,
                            metrics=empty_metrics,
                            classifier_score=round(state.cls_ema, 4)
                            if state.cls_ema is not None
                            else None,
                        )
                    )
                continue

            padded_bounds = padded_roi_bounds(
                obs.box.to_tuple(),
                frame_w,
                frame_h,
                self.cfg.photometry.pad_top_ratio,
                self.cfg.photometry.roof_height_ratio,
            )

            # Jeśli klasyfikator stanowczo odrzucił obiekt (nigdy nie potwierdził tracka),
            # pomijamy kosztowną analizę HSV/FFT i nie uruchamiamy alarmu.
            if self.cfg.require_classifier and not cls_can_hold:
                if state.hold_remaining > 0:
                    state.hold_remaining -= 1
                if state.vehicle_timeout_remaining > 0:
                    state.vehicle_timeout_remaining -= 1
                continue

            # Okno weryfikacji (grace period): pewny emergency_vehicle (surowe YOLO >= grace_min_confidence
            # przez min. grace_min_frames klatek, bez ucięcia przy krawędzi kadru) jest od razu
            # wykryty, a StrobeDetector ma unconfirmed_grace_seconds na potwierdzenie migania.
            just_granted_grace = False
            raw_is_emergency = (
                obs.raw_label is None or obs.raw_label in self.cfg.emergency_classes
            )
            if (
                self._grace_frames > 0
                and not state.grace_granted
                and not obs.is_held
                and not edge_distorted
                and obs.label in self.cfg.emergency_classes
                and raw_is_emergency
                and obs.confidence >= self.cfg.grace_min_confidence
                and cls_ok_now
            ):
                state.grace_conf_streak += 1
                if state.grace_conf_streak >= max(1, int(self.cfg.grace_min_frames)):
                    state.grace_granted = True
                    state.vehicle_timeout_remaining = self._grace_frames
                    just_granted_grace = True
            elif not state.grace_granted and not obs.is_held:
                state.grace_conf_streak = 0

            # Wcześniejsze anulowanie niepotwierdzonego grace: jeśli nie wykryto migania,
            # a surowe YOLO przez >= 5 kolejnych klatek pewnie (>= 0.70) mówi other_vehicle -> zgaś grace.
            if not obs.is_held:
                if not raw_is_emergency and obs.confidence >= 0.70:
                    state.raw_other_streak += 1
                    if state.hold_remaining == 0 and state.raw_other_streak >= 5:
                        state.vehicle_timeout_remaining = 0
                else:
                    state.raw_other_streak = 0

            triggered_confirmed = False
            if not edge_distorted and not obs.is_held:
                if use_delta:
                    px1, py1, px2, py2 = padded_bounds
                    crop = frame_bgr[py1:py2, px1:px2]
                    d_sample = extract_delta_power_maps(crop, self.cfg.photometry)
                    state.blue_maps.append(d_sample.blue_map_small)
                    state.red_maps.append(d_sample.red_map_small)
                    if self.cfg.enable_white_flash:
                        state.white_maps.append(d_sample.white_map_small)
                    state.maps.append(np.maximum(d_sample.blue_map_small, d_sample.red_map_small))

                    blue_stack = np.stack(list(state.blue_maps), axis=0)
                    red_stack = np.stack(list(state.red_maps), axis=0)
                    white_stack = (
                        np.stack(list(state.white_maps), axis=0)
                        if (self.cfg.enable_white_flash and state.white_maps)
                        else None
                    )
                    metrics, strobe_map = analyze_spatial_temporal(
                        blue_stack,
                        red_stack,
                        self.fps,
                        self.cfg.frequency,
                        white_stack=white_stack,
                        white_min_hz=self.cfg.white_min_hz,
                    )
                    state.last_strobe_map = strobe_map
                    triggered = self._evaluate_delta_trigger(obs.label, metrics)
                else:
                    roi_bgr, padded_bounds = extract_canonical_roi(
                        frame_bgr, obs.box.to_tuple(), self.cfg.photometry
                    )
                    sample = analyze_roi_photometry(roi_bgr, self.cfg.photometry)
                    state.maps.append(sample.combined_map_small)

                    best_metrics: FrequencyMetrics | None = None
                    triggered = False
                    for zi, (b_val, r_val, t_val) in enumerate(sample.zone_energies):
                        zb, zr, zt = state.zones[zi]
                        zb.append(b_val)
                        zr.append(r_val)
                        zt.append(t_val)
                        m = analyze_signal(
                            np.asarray(zb, dtype=np.float32),
                            np.asarray(zr, dtype=np.float32),
                            np.asarray(zt, dtype=np.float32),
                            self.fps,
                            self.cfg.frequency,
                        )
                        if best_metrics is None or (m.band_rms, m.peak_to_peak) > (
                            best_metrics.band_rms,
                            best_metrics.peak_to_peak,
                        ):
                            best_metrics = m
                        if not triggered and self._evaluate_trigger(obs.label, m):
                            triggered = True
                            best_metrics = m

                    assert best_metrics is not None
                    metrics = best_metrics

                state.last_metrics = metrics
                if metrics.dominant_hz > 0.0:
                    state.last_hz = metrics.dominant_hz

                if triggered and (
                    cls_ok_now
                    or ((state.hold_remaining > 0 or state.vehicle_timeout_remaining > 0) and cls_can_hold)
                ):
                    state.hold_remaining = self._hold_frames
                    state.grace_granted = True
                    if self._grace_frames > 0:
                        state.vehicle_timeout_remaining = max(self._hold_frames, self._grace_frames)
                    triggered_confirmed = True
                elif state.hold_remaining > 0:
                    state.hold_remaining -= 1
            else:
                metrics = state.last_metrics or empty_metrics
                if state.hold_remaining > 0:
                    state.hold_remaining -= 1

            if not triggered_confirmed and not just_granted_grace and state.vehicle_timeout_remaining > 0:
                state.vehicle_timeout_remaining -= 1

            strobe_active = state.hold_remaining > 0 and cls_can_hold
            grace_active = state.vehicle_timeout_remaining > 0 and cls_can_hold
            if strobe_active or grace_active:
                if strobe_active:
                    if use_delta and state.last_strobe_map is not None:
                        rel = _localize_lightbar_from_score_map(
                            state.last_strobe_map,
                            max_area_ratio=self.cfg.max_lightbar_area_ratio,
                            min_peak=0.06,
                        )
                        if rel is None:
                            rel = _localize_lightbar_relative(state.maps, self.cfg.max_lightbar_area_ratio)
                    else:
                        rel = _localize_lightbar_relative(state.maps, self.cfg.max_lightbar_area_ratio)

                    if rel is not None:
                        if state.last_rel_lightbar is None:
                            state.last_rel_lightbar = rel
                        else:
                            a = self.cfg.lightbar_ema_alpha
                            prev = state.last_rel_lightbar
                            state.last_rel_lightbar = (
                                a * rel[0] + (1.0 - a) * prev[0],
                                a * rel[1] + (1.0 - a) * prev[1],
                                a * rel[2] + (1.0 - a) * prev[2],
                                a * rel[3] + (1.0 - a) * prev[3],
                            )

                    lightbar_box = (
                        _project_relative_box(
                            state.last_rel_lightbar,
                            padded_bounds,
                            frame_w,
                            frame_h,
                        )
                        if state.last_rel_lightbar is not None
                        else None
                    )

                    active.append(
                        ActiveVehicle(
                            track_id=obs.track_id,
                            vehicle_type=obs.label,
                            confidence=obs.confidence,
                            box_2d=obs.box,
                            lightbar_box_2d=lightbar_box,
                            flash_hz=round(state.last_hz, 2),
                            metrics=metrics,
                            classifier_score=round(state.cls_ema, 4)
                            if state.cls_ema is not None
                            else None,
                            strobe_confirmed=True,
                        )
                    )
                else:
                    active.append(
                        ActiveVehicle(
                            track_id=obs.track_id,
                            vehicle_type=obs.label,
                            confidence=obs.confidence,
                            box_2d=obs.box,
                            lightbar_box_2d=None,
                            flash_hz=0.0,
                            metrics=metrics,
                            classifier_score=round(state.cls_ema, 4)
                            if state.cls_ema is not None
                            else None,
                            strobe_confirmed=False,
                        )
                    )

        # Usuwanie dawno niewidzianych tracków (brak wycieku pamięci na długich nagraniach)
        stale_ids = [
            tid
            for tid, st in self._tracks.items()
            if (self._frame_idx - st.last_seen_frame) > self._stale_frames
        ]
        for tid in stale_ids:
            del self._tracks[tid]

        return _deduplicate_active(
            active,
            iou_thresh=self.cfg.nms_iou_thresh,
            containment_thresh=self.cfg.nms_containment_thresh,
            lightbar_iou_thresh=self.cfg.nms_lightbar_iou_thresh,
            lightbar_containment_thresh=self.cfg.nms_lightbar_containment_thresh,
        )
