"""Wtyczka gvapython łącząca Intel DL Streamer (gvadetect + gvatrack) z detektorem migających świateł.

Odpowiada za:
  1. Odczyt śledzonych pojazdów (frame.regions() + object_id) i klatki BGRx bez kopiowania.
  2. Wywołanie StrobeDetector (fotometria HSV + częstotliwość FFT + lightbar_box_2d).
  3. Zapis per-frame JSON zgodnego ze specyfikacją (emergency_active, box_2d, lightbar_box_2d).
  4. Rysowanie kontrastowego HUD-u (aktywne boxy, belka świetlna, Hz, baner i FPS całego potoku).
"""

from __future__ import annotations

import atexit
from collections import deque
from pathlib import Path
import time

import cv2
import numpy as np

from detection.config import (
    ClassMemoryRuntimeConfig,
    ClassifierModelConfig,
    StrobeRuntimeConfig,
    load_config,
)
from tracking.frequency import FrequencyConfig
from tracking.json_contract import JsonFrameWriter
from tracking.strobe_detector import (
    ActiveVehicle,
    Box2D,
    StrobeConfig,
    StrobeDetector,
    VehicleObservation,
)
from yolo_polishing.class_memory import ClassMemory, Detection, MemoryConfig


def _build_strobe_config(
    rt: StrobeRuntimeConfig,
    clf: ClassifierModelConfig,
    *,
    classify_only: bool = False,
) -> StrobeConfig:
    return StrobeConfig(
        frequency=FrequencyConfig(
            window_seconds=rt.window_seconds,
            min_strobe_hz=rt.min_strobe_hz,
            max_strobe_hz=rt.max_strobe_hz,
        ),
        mode=str(rt.mode),
        enable_white_flash=bool(rt.enable_white_flash),
        analyze_classes=tuple(rt.analyze_classes),
        emergency_classes=tuple(rt.emergency_classes),
        min_box_px=rt.min_box_px,
        fast_p2p_thresh=rt.fast_p2p_thresh,
        fft_band_rms_thresh=rt.fft_band_rms_thresh,
        fft_band_ratio_thresh=rt.fft_band_ratio_thresh,
        hold_seconds=rt.hold_seconds,
        unconfirmed_grace_seconds=float(rt.unconfirmed_grace_seconds),
        grace_min_confidence=float(rt.grace_min_confidence),
        require_classifier=bool(clf.enabled),
        classifier_threshold=float(clf.threshold),
        classifier_ema_alpha=float(clf.track_ema_alpha),
        classifier_reclassify_interval=int(clf.reclassify_interval),
        classify_only=bool(classify_only),
    )


def _extract_classifier_score(roi, positive_label: str = "emergency") -> float | None:
    """Odczytuje wynik klasyfikacji (p(emergency) w [0, 1]) dopisany przez gvaclassify do ROI."""
    try:
        for tensor in roi.tensors():
            if tensor.is_detection():
                continue
            lbl = str(tensor.label() or "")
            if not lbl:
                continue
            conf = max(0.0, min(1.0, float(tensor.confidence())))
            if lbl == positive_label:
                return conf
            return max(0.0, min(1.0, 1.0 - conf))
    except Exception:
        return None
    return None


def _color_for(img: np.ndarray, bgr: tuple[int, int, int]) -> tuple[int, ...]:
    if img.ndim == 3 and img.shape[2] == 4:
        return (bgr[0], bgr[1], bgr[2], 255)
    return bgr


def _draw_label_pill(
    img: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_bgr: tuple[int, int, int],
    fg_bgr: tuple[int, int, int] = (255, 255, 255),
    font_scale: float = 0.55,
    thickness: int = 1,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 4
    h, w = img.shape[:2]
    x1 = max(0, min(w - tw - 2 * pad, x))
    y1 = max(th + 2 * pad, min(h - baseline - 2, y))
    cv2.rectangle(
        img, (x1, y1 - th - 2 * pad), (x1 + tw + 2 * pad, y1 + baseline), _color_for(img, bg_bgr), -1
    )
    cv2.putText(
        img, text, (x1 + pad, y1 - pad), font, font_scale, _color_for(img, fg_bgr), thickness, cv2.LINE_AA
    )


def _draw_hud(
    mat: np.ndarray,
    active_vehicles: list[ActiveVehicle],
    all_observations: list[VehicleObservation],
    pipeline_fps: float,
    show_passive: bool = False,
    classifier_threshold: float = 0.50,
    classify_only: bool = False,
) -> None:
    """Rysuje kontrastowy HUD bezpośrednio (zero-copy) na ciągłym buforze BGR/BGRx klatki."""
    view = mat
    h, w = view.shape[:2]
    active_ids = {v.track_id for v in active_vehicles}

    if show_passive:
        for obs in all_observations:
            if obs.track_id in active_ids:
                continue
            b = obs.box
            cv2.rectangle(
                view, (b.x_min, b.y_min), (b.x_max, b.y_max), _color_for(view, (160, 160, 160)), 1
            )
            if obs.classifier_score is not None and obs.classifier_score < classifier_threshold:
                passive_txt = f"REJECTED #{obs.track_id} (CLS {int(obs.classifier_score * 100)}%)"
            elif obs.classifier_score is not None:
                passive_txt = f"{obs.label} #{obs.track_id} (CLS {int(obs.classifier_score * 100)}%)"
            else:
                passive_txt = f"{obs.label} #{obs.track_id}"
            _draw_label_pill(
                view,
                passive_txt,
                b.x_min,
                b.y_min - 2,
                bg_bgr=(60, 60, 60),
                font_scale=0.42,
            )

    confirmed_vehicles = [v for v in active_vehicles if (classify_only or v.strobe_confirmed)]
    analyzing_vehicles = [v for v in active_vehicles if (not classify_only and not v.strobe_confirmed)]

    for v in active_vehicles:
        b = v.box_2d
        cls_part = f" | CLS {int(v.classifier_score * 100)}%" if v.classifier_score is not None else ""
        hz_part = f" | {v.flash_hz:.1f} Hz" if v.flash_hz > 0.0 else ""
        if classify_only:
            box_bgr = (0, 210, 0)
            pill_bgr = (0, 150, 0)
            thickness = 3
            label_txt = f"VERIFIED {v.vehicle_type.upper()} {int(v.confidence * 100)}%{cls_part}"
        elif v.strobe_confirmed:
            box_bgr = (0, 0, 255)
            pill_bgr = (0, 0, 210)
            thickness = 3
            label_txt = f"ACTIVE {v.vehicle_type.upper()} {int(v.confidence * 100)}%{cls_part}{hz_part}"
        else:
            # Faza weryfikacji dachu przed potwierdzeniem migania: bursztynowa ramka ANALYZE (bez EMERGENCY ACTIVE)
            box_bgr = (0, 195, 255)
            pill_bgr = (0, 140, 215)
            thickness = 2
            label_txt = f"ANALYZE {int(v.confidence * 100)}%{cls_part}"

        cv2.rectangle(view, (b.x_min, b.y_min), (b.x_max, b.y_max), _color_for(view, box_bgr), thickness)
        _draw_label_pill(
            view,
            label_txt,
            b.x_min,
            b.y_min - 4,
            bg_bgr=pill_bgr,
            fg_bgr=(255, 255, 255),
            font_scale=0.52,
            thickness=2,
        )

        # Cyjanowo-żółta ramka lightbar_box_2d (Stretch Goal) — etykieta pod belką jeśli blisko górnej krawędzi
        if v.lightbar_box_2d is not None:
            lb = v.lightbar_box_2d
            cv2.rectangle(
                view, (lb.x_min, lb.y_min), (lb.x_max, lb.y_max), _color_for(view, (255, 230, 0)), 2
            )
            lb_label_y = lb.y_max + 16 if (lb.y_min - b.y_min) < 26 else lb.y_min - 2
            _draw_label_pill(
                view,
                "LIGHTBAR",
                lb.x_min,
                lb_label_y,
                bg_bgr=(160, 120, 0),
                fg_bgr=(255, 255, 255),
                font_scale=0.40,
                thickness=1,
            )

    # Górny lewy baner statusu: EMERGENCY ACTIVE dopiero po potwierdzeniu migania!
    if confirmed_vehicles:
        banner = f"EMERGENCY ACTIVE ({len(confirmed_vehicles)})"
        _draw_label_pill(
            view,
            banner,
            10,
            34,
            bg_bgr=(0, 0, 220),
            fg_bgr=(255, 255, 255),
            font_scale=0.72,
            thickness=2,
        )
    elif analyzing_vehicles:
        _draw_label_pill(
            view,
            f"STATUS: ANALYZING ({len(analyzing_vehicles)})",
            10,
            32,
            bg_bgr=(0, 140, 215),
            fg_bgr=(255, 255, 255),
            font_scale=0.62,
            thickness=2,
        )
    else:
        _draw_label_pill(
            view,
            "STATUS: CLEAR",
            10,
            30,
            bg_bgr=(35, 90, 35),
            fg_bgr=(255, 255, 255),
            font_scale=0.58,
            thickness=1,
        )

    # Górny prawy licznik FPS całego potoku (wymóg obowiązkowy ze specyfikacji)
    fps_text = f"Pipeline FPS: {pipeline_fps:5.1f}"
    _draw_label_pill(
        view,
        fps_text,
        max(10, w - 195),
        30,
        bg_bgr=(25, 25, 25),
        fg_bgr=(0, 255, 180),
        font_scale=0.58,
        thickness=2,
    )


class StrobePipelineNode:
    """Instancja wtyczki gvapython obsługująca ClassMemory, klasyfikator, detekcję świateł, JSON i HUD."""

    def __init__(
        self,
        config_path: str = "",
        json_out: str = "",
        fps: float = 30.0,
        strict_spec: bool = False,
        show_passive: bool = False,
        classifier_enabled: bool | None = None,
        classifier_threshold: float | None = None,
        classifier_ema_alpha: float | None = None,
        classifier_positive_label: str | None = None,
        classifier_reclassify_interval: int | None = None,
        classify_only: bool = False,
        strobe_mode: str | None = None,
        enable_white_flash: bool | None = None,
        class_memory_enabled: bool | None = None,
        unconfirmed_grace_seconds: float | None = None,
        grace_min_confidence: float | None = None,
    ) -> None:
        rt_cfg = StrobeRuntimeConfig()
        clf_cfg = ClassifierModelConfig()
        cm_cfg = ClassMemoryRuntimeConfig()
        if config_path and Path(config_path).is_file():
            loaded = load_config(Path(config_path))
            rt_cfg = loaded.strobe
            clf_cfg = loaded.classifier
            cm_cfg = loaded.class_memory

        if strict_spec:
            rt_cfg.strict_spec = True
        if show_passive:
            rt_cfg.show_passive = True
        if strobe_mode is not None:
            rt_cfg.mode = str(strobe_mode).lower()
        if enable_white_flash is not None:
            rt_cfg.enable_white_flash = bool(enable_white_flash)
        if unconfirmed_grace_seconds is not None:
            rt_cfg.unconfirmed_grace_seconds = float(unconfirmed_grace_seconds)
        if grace_min_confidence is not None:
            rt_cfg.grace_min_confidence = float(grace_min_confidence)
        if class_memory_enabled is not None:
            cm_cfg.enabled = bool(class_memory_enabled)
        if classifier_enabled is not None:
            clf_cfg.enabled = bool(classifier_enabled)
        if classifier_threshold is not None:
            clf_cfg.threshold = float(classifier_threshold)
        if classifier_ema_alpha is not None:
            clf_cfg.track_ema_alpha = float(classifier_ema_alpha)
        if classifier_positive_label is not None:
            clf_cfg.positive_label = str(classifier_positive_label)
        if classifier_reclassify_interval is not None:
            clf_cfg.reclassify_interval = int(classifier_reclassify_interval)

        self._rt_cfg = rt_cfg
        self._clf_cfg = clf_cfg
        self._cm_cfg = cm_cfg
        self._classify_only = bool(classify_only)
        self._strobe_cfg = _build_strobe_config(rt_cfg, clf_cfg, classify_only=self._classify_only)
        self._class_memory: ClassMemory | None = (
            ClassMemory(
                MemoryConfig(
                    class_memory_seconds=cm_cfg.class_memory_seconds,
                    switch_seconds=cm_cfg.switch_seconds,
                    locked_switch_seconds=cm_cfg.locked_switch_seconds,
                    override_seconds=cm_cfg.override_seconds,
                    emergency_release_seconds=cm_cfg.emergency_release_seconds,
                    switch_confidence=cm_cfg.switch_confidence,
                    track_timeout=cm_cfg.track_timeout,
                    match_iou=cm_cfg.match_iou,
                    hold_box_seconds=cm_cfg.hold_box_seconds,
                )
            )
            if cm_cfg.enabled
            else None
        )
        self._detector: StrobeDetector | None = None
        self._default_fps = float(fps)
        self._frame_count = 0
        self._writer = JsonFrameWriter(
            Path(json_out) if json_out else None,
            strict_spec=rt_cfg.strict_spec,
        )
        self._frame_times: deque[float] = deque(maxlen=30)
        self._fallback_track_counter = 100_000
        self._closed = False
        atexit.register(self.close)

    def _ensure_detector(self, frame) -> StrobeDetector:
        if self._detector is not None:
            return self._detector

        fps = self._default_fps
        try:
            vinfo = frame.video_info()
            if vinfo is not None and getattr(vinfo, "fps_d", 0) > 0 and getattr(vinfo, "fps_n", 0) > 0:
                fps = float(vinfo.fps_n) / float(vinfo.fps_d)
        except Exception:
            pass

        self._detector = StrobeDetector(fps=fps, cfg=self._strobe_cfg)
        return self._detector

    def _update_fps(self) -> float:
        now = time.perf_counter()
        self._frame_times.append(now)
        if len(self._frame_times) < 2:
            return 0.0
        dt = self._frame_times[-1] - self._frame_times[0]
        if dt <= 0.0:
            return 0.0
        return (len(self._frame_times) - 1) / dt

    def process_frame(self, frame) -> bool:
        detector = self._ensure_detector(frame)
        self._frame_count += 1

        observations: list[VehicleObservation] = []
        raw_regions = list(frame.regions())

        with frame.data() as mat:
            frame_h, frame_w = mat.shape[:2]

            if self._class_memory is not None:
                raw_detections: list[Detection] = []
                cls_by_box: dict[tuple[int, int, int, int], float | None] = {}
                for roi in raw_regions:
                    rect = roi.rect()
                    x1 = max(0, min(frame_w - 2, int(rect.x)))
                    y1 = max(0, min(frame_h - 2, int(rect.y)))
                    x2 = max(x1 + 1, min(frame_w - 1, int(rect.x + rect.w)))
                    y2 = max(y1 + 1, min(frame_h - 1, int(rect.y + rect.h)))
                    bw = x2 - x1
                    bh = y2 - y1
                    if bw <= 0 or bh <= 0:
                        continue
                    box_xywh = (x1, y1, bw, bh)
                    raw_detections.append(
                        Detection(box_xywh, str(roi.label() or "vehicle"), float(roi.confidence()))
                    )
                    if self._clf_cfg.enabled:
                        cls_by_box[box_xywh] = _extract_classifier_score(
                            roi, positive_label=self._clf_cfg.positive_label
                        )

                now_sec = self._frame_count / max(1.0, detector.fps)
                for stable_id, track, held in self._class_memory.update(raw_detections, now_sec):
                    bx, by, bw, bh = track.detection.box
                    x1 = max(0, min(frame_w - 2, int(bx)))
                    y1 = max(0, min(frame_h - 2, int(by)))
                    x2 = max(x1 + 1, min(frame_w - 1, int(bx + bw)))
                    y2 = max(y1 + 1, min(frame_h - 1, int(by + bh)))
                    observations.append(
                        VehicleObservation(
                            track_id=int(stable_id),
                            label=str(track.label),
                            confidence=float(track.detection.confidence),
                            box=Box2D(x1, y1, x2, y2),
                            classifier_score=cls_by_box.get(track.detection.box) if not held else None,
                            is_held=bool(held),
                            raw_label=str(track.detection.label),
                        )
                    )
            else:
                for roi in raw_regions:
                    rect = roi.rect()
                    x1 = max(0, min(frame_w - 2, int(rect.x)))
                    y1 = max(0, min(frame_h - 2, int(rect.y)))
                    x2 = max(x1 + 1, min(frame_w - 1, int(rect.x + rect.w)))
                    y2 = max(y1 + 1, min(frame_h - 1, int(rect.y + rect.h)))

                    track_id = roi.object_id()
                    if track_id is None or track_id < 0:
                        self._fallback_track_counter += 1
                        track_id = self._fallback_track_counter

                    cls_score = (
                        _extract_classifier_score(roi, positive_label=self._clf_cfg.positive_label)
                        if self._clf_cfg.enabled
                        else None
                    )

                    observations.append(
                        VehicleObservation(
                            track_id=int(track_id),
                            label=str(roi.label() or "vehicle"),
                            confidence=float(roi.confidence()),
                            box=Box2D(x1, y1, x2, y2),
                            classifier_score=cls_score,
                        )
                    )

            active_vehicles = detector.update(mat, observations)
            self._writer.write(active_vehicles)

            pipeline_fps = self._update_fps()
            _draw_hud(
                mat,
                active_vehicles=active_vehicles,
                all_observations=observations,
                pipeline_fps=pipeline_fps,
                show_passive=self._rt_cfg.show_passive,
                classifier_threshold=self._clf_cfg.threshold,
                classify_only=self._classify_only,
            )

        return True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._writer.close()
        if self._writer.output_path is not None:
            print(
                f"[JSON] Zapisano {self._writer.frames_written} klatek "
                f"(emergency_active=True: {self._writer.emergency_frames}) -> {self._writer.output_path}",
                flush=True,
            )

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
