"""Testy jednostkowe detektora migających świateł (nasycenie HSV, częstotliwość FFT, lightbar_box_2d, JSON)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from detection.builder import build_pipeline
from detection.config import load_config
from tracking.json_contract import JsonFrameWriter, format_frame_result, validate_frame_result
from tracking.strobe_detector import Box2D, StrobeConfig, StrobeDetector, VehicleObservation


def _make_vehicle_frame(
    light_color_bgr: tuple[int, int, int] | None = None,
    *,
    white_core: bool = False,
    light_pos: str = "roof",
    frame_size: tuple[int, int] = (320, 240),
    box: Box2D = Box2D(80, 60, 240, 200),
) -> np.ndarray:
    """Tworzy syntetyczną klatkę BGR z pojazdem w `box` i opcjonalnym źródłem światła."""
    w, h = frame_size
    frame = np.full((h, w, 3), (70, 70, 70), dtype=np.uint8)
    # Neutralna karoseria pojazdu
    cv2.rectangle(frame, (box.x_min, box.y_min), (box.x_max, box.y_max), (190, 190, 190), -1)

    if light_color_bgr is not None:
        cx = (box.x_min + box.x_max) // 2
        if light_pos == "roof":
            ly1, ly2 = box.y_min + 6, box.y_min + 22
            lx1, lx2 = cx - 28, cx + 28
        else:
            ly1, ly2 = box.y_max - 36, box.y_max - 20
            lx1, lx2 = box.x_min + 12, box.x_min + 40

        cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), light_color_bgr, -1)
        if white_core:
            cv2.rectangle(frame, (lx1 + 6, ly1 + 3), (lx2 - 6, ly2 - 3), (255, 255, 255), -1)

    return frame


class TestStrobeDetector(unittest.TestCase):
    def test_blue_4hz_strobe_triggers_fast_and_localizes_lightbar(self) -> None:
        fps = 30.0
        detector = StrobeDetector(fps=fps, cfg=StrobeConfig())
        box = Box2D(80, 60, 240, 200)
        obs = [VehicleObservation(track_id=1, label="ambulance", confidence=0.91, box=box)]

        first_active_frame: int | None = None
        last_active = []

        # 45 klatek = 1.5 s przy 30 FPS; stroboskop 4 Hz (okres ~7.5 klatki)
        for i in range(45):
            is_on = np.sin(2.0 * np.pi * 4.0 * (i / fps)) > 0.0
            color = (255, 40, 10) if is_on else None  # intensywny niebieski BGR
            frame = _make_vehicle_frame(color, box=box)
            active = detector.update(frame, obs)
            if active and first_active_frame is None:
                first_active_frame = i
            if active:
                last_active = active

        self.assertIsNotNone(first_active_frame, "Niebieski stroboskop 4 Hz nie uruchomił alarmu!")
        self.assertLessEqual(first_active_frame, 22, f"Zbyt duży TTAL: klatka {first_active_frame}")
        self.assertEqual(len(last_active), 1)
        v = last_active[0]
        self.assertGreaterEqual(v.flash_hz, 2.5)
        self.assertLessEqual(v.flash_hz, 6.0)
        self.assertIsNotNone(v.lightbar_box_2d)
        assert v.lightbar_box_2d is not None
        # Wykryta belka powinna leżeć w górnej połowie pojazdu
        self.assertLess(v.lightbar_box_2d.y_max, (box.y_min + box.y_max) // 2 + 15)

    def test_red_blue_daylight_whiteout_strobe_triggers(self) -> None:
        fps = 30.0
        detector = StrobeDetector(fps=fps, cfg=StrobeConfig())
        box = Box2D(80, 60, 240, 200)
        obs = [VehicleObservation(track_id=2, label="police", confidence=0.88, box=box)]

        hits = 0
        for i in range(36):
            # Naprzemiennie niebieski <-> czerwony z prześwietlonym białym jądrem (dzień)
            color = (255, 25, 10) if (i // 3) % 2 == 0 else (10, 20, 255)
            frame = _make_vehicle_frame(color, white_core=True, box=box)
            active = detector.update(frame, obs)
            if active:
                hits += 1

        self.assertGreater(hits, 20, "Naprzemienny stroboskop Red/Blue z białym jądrem nie zadziałał!")

    def test_steady_red_brake_light_has_zero_false_positives(self) -> None:
        fps = 30.0
        detector = StrobeDetector(fps=fps, cfg=StrobeConfig())
        box = Box2D(80, 60, 240, 200)
        obs = [VehicleObservation(track_id=3, label="emergency_vehicle", confidence=0.95, box=box)]

        for _ in range(45):
            # Stałe czerwone światło stopu (0 Hz — świeci nieprzerwanie nawet na pojeździe służb)
            frame = _make_vehicle_frame((10, 15, 245), light_pos="rear", box=box)
            active = detector.update(frame, obs)
            self.assertEqual(active, [], "Stałe światło hamowania wywołało fałszywy alarm!")

    def test_amber_turn_signal_1_2hz_rejected(self) -> None:
        fps = 30.0
        detector = StrobeDetector(fps=fps, cfg=StrobeConfig())
        box = Box2D(80, 60, 240, 200)
        obs = [VehicleObservation(track_id=4, label="emergency_vehicle", confidence=0.92, box=box)]

        for i in range(60):
            is_on = np.sin(2.0 * np.pi * 1.2 * (i / fps)) > 0.0
            # Pomarańczowy kierunkowskaz (BGR -> H ~ 20 w HSV)
            color = (0, 165, 255) if is_on else None
            frame = _make_vehicle_frame(color, light_pos="rear", box=box)
            active = detector.update(frame, obs)
            self.assertEqual(active, [], "Pomarańczowy kierunkowskaz 1.2 Hz wywołał fałszywy alarm!")

    def test_blue_painted_civilian_car_rejected(self) -> None:
        fps = 30.0
        detector = StrobeDetector(fps=fps, cfg=StrobeConfig())
        box = Box2D(80, 60, 240, 200)
        obs = [VehicleObservation(track_id=6, label="emergency_vehicle", confidence=0.93, box=box)]

        for i in range(45):
            # Niebieski lakier karoserii (moderate brightness V ~ 170, duże pole > 40% boxa) z lekką zmianą światła
            frame = np.full((240, 320, 3), (70, 70, 70), dtype=np.uint8)
            blue_val = 175 if (i // 4) % 2 == 0 else 145
            cv2.rectangle(frame, (box.x_min, box.y_min), (box.x_max, box.y_max), (blue_val, 80, 30), -1)
            active = detector.update(frame, obs)
            self.assertEqual(active, [], "Zwykły niebieski lakier karoserii wywołał fałszywy alarm!")

    def test_sliding_background_red_sign_rejected(self) -> None:
        fps = 30.0
        detector = StrobeDetector(fps=fps, cfg=StrobeConfig())
        box = Box2D(80, 60, 240, 200)
        obs = [VehicleObservation(track_id=7, label="other_vehicle", confidence=0.94, box=box)]

        # Czerwony szyld w tle przesuwający się za oknem srebrnego auta cywilnego (klasa other_vehicle pomijana)
        for i in range(45):
            frame = np.full((240, 320, 3), (70, 70, 70), dtype=np.uint8)
            cv2.rectangle(frame, (box.x_min, box.y_min), (box.x_max, box.y_max), (225, 225, 225), -1)
            sign_x = box.x_min + i * 5
            if sign_x + 12 < box.x_max:
                cv2.rectangle(frame, (sign_x, box.y_min + 10), (sign_x + 12, box.y_min + 26), (10, 15, 240), -1)
            active = detector.update(frame, obs)
            self.assertEqual(active, [], "Przesuwający się w tle czerwony szyld wywołał fałszywy alarm!")

    def test_other_vehicle_ignored_strictly_with_binary_model_config(self) -> None:
        fps = 30.0
        cfg = StrobeConfig(
            analyze_classes=("emergency_vehicle",),
            emergency_classes=("emergency_vehicle",),
        )
        detector = StrobeDetector(fps=fps, cfg=cfg)
        box = Box2D(80, 60, 240, 200)
        obs = [VehicleObservation(track_id=11, label="other_vehicle", confidence=0.95, box=box)]

        # Nawet gdyby w obrębie other_vehicle pojawił się niebieski błysk 4 Hz, klasa ta jest pomijana
        for i in range(30):
            is_on = np.sin(2.0 * np.pi * 4.0 * (i / fps)) > 0.0
            color = (255, 40, 10) if is_on else None
            active = detector.update(_make_vehicle_frame(color, box=box), obs)
            self.assertEqual(active, [], "Klasa other_vehicle powinna być całkowicie ignorowana!")

    def test_passive_white_ambulance_with_blue_decal_occluded_rejected(self) -> None:
        fps = 30.0
        detector = StrobeDetector(fps=fps, cfg=StrobeConfig())
        box = Box2D(80, 60, 240, 200)
        obs = [VehicleObservation(track_id=8, label="emergency_vehicle", confidence=0.88, box=box)]

        # Biała karetka z wyłączonymi światłami i niebieskim emblematem zasłoniętym raz przez inne auto
        for i in range(40):
            frame = np.full((240, 320, 3), (70, 70, 70), dtype=np.uint8)
            # Duża biała karoseria (V=252) + niebieska naklejka (V=200) zasłonięta na klatkach 12..20
            cv2.rectangle(frame, (box.x_min, box.y_min), (box.x_max, box.y_max), (252, 252, 252), -1)
            if not (12 <= i <= 20):
                cv2.rectangle(frame, (box.x_min + 60, box.y_min + 40), (box.x_min + 95, box.y_min + 75), (200, 95, 25), -1)
            active = detector.update(frame, obs)
            self.assertEqual(active, [], "Pasywna biała karetka bez kogutów wywołała fałszywy alarm!")

    def test_alternating_left_right_red_firetruck_detected(self) -> None:
        fps = 30.0
        detector = StrobeDetector(fps=fps, cfg=StrobeConfig())
        box = Box2D(60, 40, 260, 210)
        obs = [VehicleObservation(track_id=9, label="emergency_vehicle", confidence=0.90, box=box)]

        hits = 0
        for i in range(45):
            frame = np.full((240, 320, 3), (70, 70, 70), dtype=np.uint8)
            cv2.rectangle(frame, (box.x_min, box.y_min), (box.x_max, box.y_max), (40, 40, 150), -1)
            # Naprzemienne lewe <-> prawe czerwone koguty dachowe 4 Hz na pojeździe emergency_vehicle
            left_on = np.sin(2.0 * np.pi * 4.0 * (i / fps)) > 0.0
            if left_on:
                cv2.rectangle(frame, (box.x_min + 18, box.y_min + 8), (box.x_min + 52, box.y_min + 24), (10, 15, 255), -1)
            else:
                cv2.rectangle(frame, (box.x_max - 52, box.y_min + 8), (box.x_max - 18, box.y_min + 24), (10, 15, 255), -1)
            active = detector.update(frame, obs)
            if active:
                hits += 1

        self.assertGreater(hits, 20, "Naprzemienne lewo<->prawo czerwone LED-y wozu strażackiego nie zostały wykryte!")

    def test_dark_phase_hold_keeps_alert_stable(self) -> None:
        fps = 30.0
        detector = StrobeDetector(fps=fps, cfg=StrobeConfig(hold_seconds=0.5))
        box = Box2D(80, 60, 240, 200)
        obs = [VehicleObservation(track_id=5, label="ambulance", confidence=0.9, box=box)]

        # 20 klatek aktywnego stroboskopu 4 Hz
        for i in range(20):
            color = (255, 30, 10) if (i // 3) % 2 == 0 else None
            detector.update(_make_vehicle_frame(color, box=box), obs)

        # Teraz 8 kolejnych ciemnych klatek (0.27 s < 0.5 s hold) -> alarm musi być nadal aktywny!
        for _ in range(8):
            active = detector.update(_make_vehicle_frame(None, box=box), obs)
            self.assertEqual(len(active), 1, "Alarm zgasł podczas krótkiej ciemnej fazy stroboskopu!")
            self.assertIsNotNone(active[0].lightbar_box_2d)

    def test_json_contract_and_writer(self) -> None:
        empty = format_frame_result([])
        self.assertEqual(empty, {"emergency_active": False, "vehicles": []})
        self.assertTrue(validate_frame_result(empty))

        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = Path(tmp) / "out.jsonl"
            writer = JsonFrameWriter(jsonl_path)
            writer.write([])
            writer.close()

            lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            parsed = json.loads(lines[0])
            self.assertTrue(validate_frame_result(parsed))

    def test_stage_strobe_pipeline_builder(self) -> None:
        cfg = load_config(SRC_DIR / "configs" / "stage_strobe.yaml")
        self.assertEqual(cfg.stage, "strobe")
        self.assertEqual(cfg.strobe.analyze_classes, ["emergency_vehicle"])
        self.assertEqual(cfg.strobe.emergency_classes, ["emergency_vehicle"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            xml_path = tmp_dir / "model.xml"
            bin_path = tmp_dir / "model.bin"
            labels_path = tmp_dir / "labels.txt"
            video_in = tmp_dir / "in.mp4"
            xml_path.write_text("<net/>", encoding="utf-8")
            bin_path.write_bytes(b"\x00\x01")
            labels_path.write_text("other_vehicle\nemergency_vehicle\n", encoding="utf-8")
            video_in.write_bytes(b"mp4")

            cfg.vehicle_model.xml = xml_path
            cfg.vehicle_model.labels = labels_path
            self.assertFalse(cfg.classifier.enabled)
            pipe = build_pipeline(
                cfg=cfg,
                input_mp4=video_in,
                output_mp4=tmp_dir / "out.mp4",
                json_out=tmp_dir / "out.jsonl",
                encoder_override=("openh264enc", "h264parse"),
            )
            self.assertIn("gvatrack tracking-type=zero-term-imageless", pipe)
            self.assertNotIn("gvaclassify", pipe)
            self.assertIn("gvapython", pipe)
            self.assertIn("StrobePipelineNode", pipe)
            self.assertIn("gvafpscounter", pipe)

    def test_cascade_pipeline_builder_includes_gvaclassify(self) -> None:
        cfg = load_config(SRC_DIR / "configs" / "stage_strobe.yaml")
        cfg.classifier.enabled = True
        self.assertEqual(cfg.classifier.reclassify_interval, 3)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            det_xml = tmp_dir / "det.xml"
            det_bin = tmp_dir / "det.bin"
            labels_path = tmp_dir / "labels.txt"
            clf_xml = tmp_dir / "clf.xml"
            clf_bin = tmp_dir / "clf.bin"
            clf_proc = tmp_dir / "model-proc.json"
            video_in = tmp_dir / "in.mp4"

            det_xml.write_text("<net/>", encoding="utf-8")
            det_bin.write_bytes(b"\x00\x01")
            labels_path.write_text("other_vehicle\nemergency_vehicle\n", encoding="utf-8")
            clf_xml.write_text("<net/>", encoding="utf-8")
            clf_bin.write_bytes(b"\x00\x01")
            clf_proc.write_text('{"json_schema_version":"2.2.0"}', encoding="utf-8")
            video_in.write_bytes(b"mp4")

            cfg.vehicle_model.xml = det_xml
            cfg.vehicle_model.labels = labels_path
            cfg.classifier.xml = clf_xml
            cfg.classifier.model_proc = clf_proc

            pipe = build_pipeline(
                cfg=cfg,
                input_mp4=video_in,
                output_mp4=tmp_dir / "out.mp4",
                json_out=tmp_dir / "out.jsonl",
                encoder_override=("openh264enc", "h264parse"),
            )
            self.assertIn("gvatrack tracking-type=zero-term-imageless", pipe)
            self.assertIn("gvaclassify", pipe)
            self.assertIn("object-class=emergency_vehicle", pipe)
            self.assertIn("reclassify-interval=3", pipe)
            self.assertIn("model-proc=", pipe)
            self.assertIn("StrobePipelineNode", pipe)

    def test_classifier_gate_rejects_low_score_even_with_flashing_light(self) -> None:
        fps = 30.0
        cfg = StrobeConfig(require_classifier=True, classifier_threshold=0.50)
        detector = StrobeDetector(fps=fps, cfg=cfg)
        box = Box2D(80, 60, 240, 200)
        # Nocna laweta oświetlona odbitym niebieskim kogutem (4 Hz), ale ResNet-18 daje p=0.08
        obs = [
            VehicleObservation(
                track_id=31, label="emergency_vehicle", confidence=0.82, box=box, classifier_score=0.08
            )
        ]

        for i in range(36):
            is_on = np.sin(2.0 * np.pi * 4.0 * (i / fps)) > 0.0
            color = (255, 40, 10) if is_on else None
            active = detector.update(_make_vehicle_frame(color, box=box), obs)
            self.assertEqual(active, [], "Odrzucona przez ResNet-18 laweta nie może uruchomić alarmu!")

    def test_classifier_gate_confirms_active_emergency_and_rejects_passive(self) -> None:
        fps = 30.0
        cfg = StrobeConfig(require_classifier=True, classifier_threshold=0.50)
        detector = StrobeDetector(fps=fps, cfg=cfg)
        box = Box2D(80, 60, 240, 200)

        # 1. Pasywna karetka (ResNet-18 potwierdza 0.95, ale koguty WYŁĄCZONE -> musi być CLEAR!)
        obs_passive = [
            VehicleObservation(
                track_id=32, label="emergency_vehicle", confidence=0.90, box=box, classifier_score=0.95
            )
        ]
        for _ in range(30):
            active = detector.update(_make_vehicle_frame(None, box=box), obs_passive)
            self.assertEqual(active, [], "Pasywna karetka bez świateł wywołała alarm!")

        # 2. Aktywna karetka (ResNet-18 potwierdza 0.95 + stroboskop 4 Hz -> musi być ACTIVE!)
        obs_active = [
            VehicleObservation(
                track_id=33, label="emergency_vehicle", confidence=0.90, box=box, classifier_score=0.95
            )
        ]
        hits = 0
        for i in range(36):
            is_on = np.sin(2.0 * np.pi * 4.0 * (i / fps)) > 0.0
            color = (255, 40, 10) if is_on else None
            active = detector.update(_make_vehicle_frame(color, box=box), obs_active)
            if active:
                hits += 1
        self.assertGreaterEqual(hits, 18, "Potwierdzona przez ResNet-18 karetka na sygnale nie uruchomiła alarmu!")

    def test_classifier_ema_survives_brief_side_angle_dip(self) -> None:
        fps = 30.0
        cfg = StrobeConfig(
            require_classifier=True,
            classifier_threshold=0.50,
            classifier_ema_alpha=0.45,
            hold_seconds=0.6,
        )
        detector = StrobeDetector(fps=fps, cfg=cfg)
        box = Box2D(80, 60, 240, 200)

        # 20 klatek potwierdzonej karetki (0.95) na sygnale 4 Hz
        for i in range(20):
            is_on = np.sin(2.0 * np.pi * 4.0 * (i / fps)) > 0.0
            color = (255, 40, 10) if is_on else None
            obs = [
                VehicleObservation(
                    track_id=34, label="emergency_vehicle", confidence=0.91, box=box, classifier_score=0.95
                )
            ]
            detector.update(_make_vehicle_frame(color, box=box), obs)

        # Chwilowy spadek na 5 klatek w zakręcie (0.32) -> dzięki EMA + histerezie alarm nie miga!
        for i in range(20, 25):
            is_on = np.sin(2.0 * np.pi * 4.0 * (i / fps)) > 0.0
            color = (255, 40, 10) if is_on else None
            obs = [
                VehicleObservation(
                    track_id=34, label="emergency_vehicle", confidence=0.88, box=box, classifier_score=0.32
                )
            ]
            active = detector.update(_make_vehicle_frame(color, box=box), obs)
            self.assertEqual(len(active), 1, "Alarm zgasł podczas krótkiego zakrętu karetki!")

    def test_overlapping_duplicate_boxes_deduplicated_by_nms(self) -> None:
        fps = 30.0
        detector = StrobeDetector(fps=fps, cfg=StrobeConfig())
        # Dwa mocno nakładające się boxy na tym samym pojeździe + jeden osobny pojazd obok
        box_main = Box2D(40, 40, 180, 180)
        box_dup = Box2D(45, 35, 195, 185)
        box_other = Box2D(210, 40, 310, 180)

        obs = [
            VehicleObservation(track_id=1, label="emergency_vehicle", confidence=0.89, box=box_main),
            VehicleObservation(track_id=2, label="emergency_vehicle", confidence=0.52, box=box_dup),
            VehicleObservation(track_id=3, label="emergency_vehicle", confidence=0.81, box=box_other),
        ]

        last_active = []
        for i in range(25):
            is_on = np.sin(2.0 * np.pi * 4.0 * (i / fps)) > 0.0
            frame = np.full((240, 340, 3), (70, 70, 70), dtype=np.uint8)
            cv2.rectangle(frame, (box_main.x_min, box_main.y_min), (box_main.x_max, box_main.y_max), (190, 190, 190), -1)
            cv2.rectangle(frame, (box_other.x_min, box_other.y_min), (box_other.x_max, box_other.y_max), (190, 190, 190), -1)
            if is_on:
                cv2.rectangle(frame, (85, 48), (135, 64), (255, 30, 10), -1)
                cv2.rectangle(frame, (240, 48), (280, 64), (255, 30, 10), -1)
            active = detector.update(frame, obs)
            if active:
                last_active = active

        self.assertEqual(len(last_active), 2, f"Duplikat nie został usunięty przez NMS: {last_active}")
        kept_ids = {v.track_id for v in last_active}
        self.assertEqual(kept_ids, {1, 3})

    def test_delta_mode_detects_dim_daytime_blue_without_halo(self) -> None:
        """Słabszy niebieski kogut w dzień (V=224 < 232, bez aureoli) -> wykryty przez Δ-power."""
        fps = 30.0
        detector = StrobeDetector(fps=fps, cfg=StrobeConfig(mode="delta"))
        box = Box2D(80, 60, 240, 200)
        obs = [VehicleObservation(track_id=41, label="emergency_vehicle", confidence=0.88, box=box)]

        hits = 0
        for i in range(36):
            is_on = np.sin(2.0 * np.pi * 4.0 * (i / fps)) > 0.0
            # Niebieski LED poniżej starego progu classic V=232, bez aureoli
            color = (224, 65, 30) if is_on else None
            active = detector.update(_make_vehicle_frame(color, box=box), obs)
            if active:
                hits += 1
        self.assertGreaterEqual(hits, 18, "Tryb delta nie wykrył słabszego dziennego niebieskiego koguta!")

    def test_delta_mode_detects_pure_white_roof_strobe_without_halo(self) -> None:
        """Czysto biały stroboskop na dachu (jak wczesne klatki straz1.mp4, brak aureoli) -> wykryty przez 2D FFT."""
        fps = 30.0
        detector = StrobeDetector(fps=fps, cfg=StrobeConfig(mode="delta", enable_white_flash=True))
        box = Box2D(80, 60, 240, 200)
        obs = [VehicleObservation(track_id=42, label="emergency_vehicle", confidence=0.86, box=box)]

        hits = 0
        for i in range(42):
            is_on = np.sin(2.0 * np.pi * 5.0 * (i / fps)) > 0.0
            frame = np.full((240, 320, 3), (70, 70, 70), dtype=np.uint8)
            cv2.rectangle(frame, (box.x_min, box.y_min), (box.x_max, box.y_max), (45, 35, 95), -1)
            if is_on:
                # Czysta biała dioda na dachu (ZERO niebieskiej/czerwonej aureoli!)
                cv2.rectangle(frame, (148, 66), (172, 80), (255, 255, 255), -1)
            active = detector.update(frame, obs)
            if active:
                hits += 1
        self.assertGreater(hits, 15, "Tryb delta nie wykrył czysto białego stroboskopu dachowego!")

    def test_delta_mode_rejects_repeated_single_noisy_classifier_score(self) -> None:
        """Regresja żółtej taksówki (test_traffic.mp4): 1 szumny strzał powielony x3 nie otwiera histerezy."""
        fps = 30.0
        cfg = StrobeConfig(
            mode="delta",
            require_classifier=True,
            classifier_threshold=0.50,
            classifier_reclassify_interval=3,
            classifier_ema_alpha=0.45,
        )
        detector = StrobeDetector(fps=fps, cfg=cfg)
        box = Box2D(80, 60, 240, 200)

        # 3 klatki powielonej 1 szumnej oceny 0.52 (reclassify-interval=3), potem spadek do 0.35
        scores = [0.52, 0.52, 0.52] + [0.35] * 27
        for i, sc in enumerate(scores):
            is_on = np.sin(2.0 * np.pi * 4.5 * (i / fps)) > 0.0
            color = (15, 20, 255) if is_on else None
            obs = [
                VehicleObservation(
                    track_id=43, label="emergency_vehicle", confidence=0.43, box=box, classifier_score=sc
                )
            ]
            active = detector.update(_make_vehicle_frame(color, box=box), obs)
            if i >= 3:
                self.assertEqual(
                    active,
                    [],
                    f"Jedna szumna klatka (0.52 x3) nie może utrzymywać alarmu przy CLS={sc} (klatka {i})!",
                )

    def test_track_bridge_survives_short_id_change_gap(self) -> None:
        """1-2 klatki zaniku z zero-term-imageless i nowe track_id nie resetują bufora stroboskopu."""
        fps = 30.0
        detector = StrobeDetector(fps=fps, cfg=StrobeConfig(mode="delta", track_bridge_max_gap_frames=4))
        box = Box2D(80, 60, 240, 200)

        # 22 klatki na track_id=50 -> aktywacja (>=5 przejść ON<->OFF przy 4 Hz)
        for i in range(22):
            is_on = np.sin(2.0 * np.pi * 4.0 * (i / fps)) > 0.0
            color = (255, 40, 10) if is_on else None
            obs = [VehicleObservation(track_id=50, label="emergency_vehicle", confidence=0.90, box=box)]
            detector.update(_make_vehicle_frame(color, box=box), obs)

        # 2 klatki przerwy (brak detekcji z YOLO)
        detector.update(_make_vehicle_frame(None, box=box), [])
        detector.update(_make_vehicle_frame(None, box=box), [])

        # Powrót pod NOWYM track_id=99 w lekko przesuniętej ramce -> musi natychmiast przejąć stan ACTIVE!
        shifted = Box2D(84, 60, 244, 200)
        obs_new = [VehicleObservation(track_id=99, label="emergency_vehicle", confidence=0.88, box=shifted)]
        active = detector.update(_make_vehicle_frame((255, 40, 10), box=shifted), obs_new)
        self.assertEqual(len(active), 1, "Mostek track_id nie przejął historii po 2-klatkowej przerwie!")
        self.assertEqual(active[0].track_id, 99)

    def test_shared_lightbar_nms_deduplicates_two_mega_boxes(self) -> None:
        """Dwie mega-ramki o IoU < 0.45 wskazujące TEN SAM kogut (policja1.mp4) -> NMS zostawia 1 ramkę."""
        fps = 30.0
        detector = StrobeDetector(fps=fps, cfg=StrobeConfig(mode="delta"))
        # Dwie szerokie ramki nachodzące na siebie w ~30% (IoU < 0.45), ale obie obejmują ten sam kogut w [135..175, 58..76]
        box_left = Box2D(20, 50, 190, 190)
        box_right = Box2D(120, 50, 290, 190)
        obs = [
            VehicleObservation(track_id=61, label="emergency_vehicle", confidence=0.90, box=box_left),
            VehicleObservation(track_id=62, label="emergency_vehicle", confidence=0.60, box=box_right),
        ]

        last_active = []
        for i in range(24):
            is_on = np.sin(2.0 * np.pi * 4.0 * (i / fps)) > 0.0
            frame = np.full((240, 320, 3), (40, 40, 40), dtype=np.uint8)
            cv2.rectangle(frame, (125, 55), (185, 185), (180, 180, 180), -1)
            if is_on:
                cv2.rectangle(frame, (140, 58), (172, 74), (255, 40, 10), -1)
            active = detector.update(frame, obs)
            if active:
                last_active = active

        self.assertEqual(
            len(last_active),
            1,
            f"Dwie mega-ramki dzielące ten sam lightbar nie zostały scalone: {last_active}",
        )
        self.assertEqual(last_active[0].track_id, 61)

    def test_roof_only_ignores_middle_and_bottom_flashing_lights(self) -> None:
        """Migające światła w środku (grill/drzwi) i na dole (lampy tylne/zderzak) muszą być ignorowane."""
        fps = 30.0
        box = Box2D(80, 60, 240, 200)  # wysokość=140 -> dach to y<=119, środek/dół to y>=125
        for mode in ("delta", "classic"):
            detector = StrobeDetector(fps=fps, cfg=StrobeConfig(mode=mode))
            obs = [VehicleObservation(track_id=70, label="emergency_vehicle", confidence=0.92, box=box)]
            for i in range(36):
                is_on = np.sin(2.0 * np.pi * 4.0 * (i / fps)) > 0.0
                frame = np.full((240, 320, 3), (70, 70, 70), dtype=np.uint8)
                cv2.rectangle(frame, (box.x_min, box.y_min), (box.x_max, box.y_max), (190, 190, 190), -1)
                if is_on:
                    # Silny niebieski błysk w dolnej połowie (środek/dół pojazdu — poza strefą dachu!)
                    cv2.rectangle(frame, (125, 132), (195, 182), (255, 40, 10), -1)
                active = detector.update(frame, obs)
                self.assertEqual(
                    active,
                    [],
                    f"Tryb {mode} wykrył błysk w dolnej/środkowej części pojazdu zamiast tylko na dachu!",
                )

    def test_class_memory_keeps_emergency_active_during_label_flicker_and_held_frames(self) -> None:
        """Integracja yolo_polishing.ClassMemory + Roof-Only StrobeDetector:
        chwilowy przeskok YOLO na other_vehicle oraz zamrożone klatki held=True nie przerywają alarmu.
        """
        from yolo_polishing.class_memory import ClassMemory, Detection, MemoryConfig

        fps = 30.0
        memory = ClassMemory(MemoryConfig(emergency_release_seconds=3.0, hold_box_seconds=0.20))
        detector = StrobeDetector(fps=fps, cfg=StrobeConfig(mode="delta"))
        box = Box2D(80, 60, 240, 200)
        box_xywh = (box.x_min, box.y_min, box.x_max - box.x_min, box.y_max - box.y_min)

        active_after_flicker = 0
        held_active_count = 0
        for i in range(52):
            now = i / fps
            is_on = np.sin(2.0 * np.pi * 4.0 * now) > 0.0
            color = (255, 40, 10) if is_on else None
            frame = _make_vehicle_frame(color, box=box)

            if i < 22:
                dets = [Detection(box_xywh, "emergency_vehicle", 0.85)]
            elif i < 27:
                # 5 klatek zaniku detekcji -> ClassMemory podtrzymuje box (held=True)
                dets = []
            else:
                # 25 klatek błędnej etykiety other_vehicle z YOLO -> ClassMemory trzyma emergency_vehicle!
                dets = [Detection(box_xywh, "other_vehicle", 0.80)]

            obs = [
                VehicleObservation(
                    track_id=tid,
                    label=trk.label,
                    confidence=trk.detection.confidence,
                    box=box,
                    is_held=held,
                )
                for tid, trk, held in memory.update(dets, now)
            ]
            active = detector.update(frame, obs)
            if 22 <= i < 27 and active:
                held_active_count += 1
            if i >= 27 and active:
                active_after_flicker += 1

        self.assertEqual(held_active_count, 5, "Zamrożone klatki held=True przerwały aktywny alarm!")
        self.assertGreater(
            active_after_flicker,
            20,
            "ClassMemory + StrobeDetector nie utrzymały alarmu przy przeskoku etykiety na other_vehicle!",
        )

    def test_jittering_static_blue_object_rejected_by_3x3_extinction(self) -> None:
        """Regresja niebieskich statycznych obiektów (słupek auta, znak drogowy, niebieski kosz):
        nawet jasny (V=235) statyczny niebieski obiekt przy drgającej o ±4 px ramce YOLO daje 0 alarmów!
        """
        fps = 30.0
        detector = StrobeDetector(fps=fps, cfg=StrobeConfig(mode="delta"))
        base_box = Box2D(80, 60, 240, 200)

        for i in range(45):
            # Statyczna klatka z jasnym niebieskim znakiem/słupkiem przy górnej krawędzi (NIE miga!)
            frame = np.full((240, 320, 3), (70, 70, 70), dtype=np.uint8)
            cv2.rectangle(frame, (80, 60), (240, 200), (160, 160, 160), -1)
            cv2.rectangle(frame, (130, 62), (165, 86), (235, 70, 20), -1)  # stały jasnoniebieski obiekt

            # Ramka YOLO drga co 4 klatki (~3.75 Hz) o ±4 px w poziomie
            dx = 4 if (i // 4) % 2 == 0 else -4
            jittered = Box2D(base_box.x_min + dx, base_box.y_min, base_box.x_max + dx, base_box.y_max)
            obs = [VehicleObservation(track_id=88, label="emergency_vehicle", confidence=0.89, box=jittered)]
            active = detector.update(frame, obs)
            self.assertEqual(
                active,
                [],
                f"Statyczny niebieski obiekt przy drganiu ramki YOLO wywołał fałszywy alarm (klatka {i})!",
            )

    def test_two_passing_blue_road_signs_rejected(self) -> None:
        """Dwa kolejne niebieskie znaki drogowe mijane w rogu/nad dachem (tylko 3 przejścia) -> 0 alarmów!"""
        fps = 30.0
        detector = StrobeDetector(fps=fps, cfg=StrobeConfig(mode="delta"))
        box = Box2D(80, 60, 240, 200)
        obs = [VehicleObservation(track_id=89, label="emergency_vehicle", confidence=0.91, box=box)]

        # Sekwencja: 0 -> znak1 (kl. 4..8) -> przerwa (kl. 9..13) -> znak2 (kl. 14..18) -> 0 (3 przejścia < 5!)
        for i in range(32):
            has_sign = (4 <= i <= 8) or (14 <= i <= 18)
            color = (235, 70, 20) if has_sign else None
            active = detector.update(_make_vehicle_frame(color, box=box), obs)
            self.assertEqual(active, [], f"Dwa minięte niebieskie znaki wywołały fałszywy alarm (klatka {i})!")

    def test_grace_period_detects_non_flashing_ambulance_then_drops_after_timeout(self) -> None:
        """Pewny emergency_vehicle (>=0.55 przez 3 kl.) bez migania jest wykryty, a po 2.0 s bez błysków znika."""
        fps = 30.0
        cfg = StrobeConfig(
            mode="delta", unconfirmed_grace_seconds=2.0, grace_min_confidence=0.55, grace_min_frames=3
        )
        detector = StrobeDetector(fps=fps, cfg=cfg)
        box = Box2D(80, 60, 240, 200)
        obs = [VehicleObservation(track_id=91, label="emergency_vehicle", confidence=0.85, box=box)]
        dark = _make_vehicle_frame(None, box=box)

        # Klatki 0..1: rozgrzewka grace_min_frames=3 (ochrona przed 1-klatkowymi szumami krawędzi)
        for i in range(2):
            self.assertEqual(detector.update(dark, obs), [])

        # Kolejne 60 klatek (2..61 = 2.0 s): wykryty w oknie weryfikacji, bez LIGHTBAR
        for i in range(2, 62):
            active = detector.update(dark, obs)
            self.assertEqual(len(active), 1, f"Ambulans zniknął za wcześnie w klatce {i}!")
            self.assertFalse(active[0].strobe_confirmed)
            self.assertIsNone(active[0].lightbar_box_2d)
            self.assertEqual(active[0].flash_hz, 0.0)

        # Klatki 62..91 (po upływie 2.0 s bez migania): wyrzucony i nie wraca samoczynnie
        for i in range(62, 92):
            active = detector.update(dark, obs)
            self.assertEqual(active, [], f"Nieaktywny ambulans powinien zniknąć po 2.0 s (klatka {i})!")

    def test_grace_period_ignores_low_confidence_without_flashing(self) -> None:
        """Słaba detekcja YOLO (< 0.55) bez migania NIE wchodzi w okno weryfikacji."""
        fps = 30.0
        cfg = StrobeConfig(mode="delta", unconfirmed_grace_seconds=2.0, grace_min_confidence=0.55)
        detector = StrobeDetector(fps=fps, cfg=cfg)
        box = Box2D(80, 60, 240, 200)
        obs = [VehicleObservation(track_id=92, label="emergency_vehicle", confidence=0.40, box=box)]
        dark = _make_vehicle_frame(None, box=box)

        for i in range(40):
            active = detector.update(dark, obs)
            self.assertEqual(active, [], f"Niska pewność (0.40 < 0.55) nie może wejść w grace (klatka {i})!")

    def test_grace_period_upgrades_to_confirmed_on_flashing_and_reactivates_after_drop(self) -> None:
        """Przejście grace -> strobe_confirmed + lightbar, potem wygaszenie po 2s bez błysków i ponowna aktywacja."""
        fps = 30.0
        cfg = StrobeConfig(
            mode="delta",
            hold_seconds=0.5,
            unconfirmed_grace_seconds=1.0,
            grace_min_confidence=0.55,
            grace_min_frames=3,
        )
        detector = StrobeDetector(fps=fps, cfg=cfg)
        box = Box2D(80, 60, 240, 200)
        obs = [VehicleObservation(track_id=93, label="emergency_vehicle", confidence=0.88, box=box)]

        # 1) 37 klatek ciemnych -> 2 kl. rozgrzewki + 30 kl. (1.0 s) grace -> potem pojazd wyrzucony
        dark = _make_vehicle_frame(None, box=box)
        for i in range(37):
            active = detector.update(dark, obs)
            if i < 2:
                self.assertEqual(active, [])
            elif i < 32:
                self.assertEqual(len(active), 1)
                self.assertFalse(active[0].strobe_confirmed)
            else:
                self.assertEqual(active, [])

        # 2) Nagle zaparkowany ambulans włącza koguty -> wraca jako strobe_confirmed z LIGHTBAR!
        confirmed_hits = 0
        for i in range(30):
            is_on = np.sin(2.0 * np.pi * 4.0 * (i / fps)) > 0.0
            color = (255, 40, 10) if is_on else None
            active = detector.update(_make_vehicle_frame(color, box=box), obs)
            if active and active[0].strobe_confirmed:
                confirmed_hits += 1
                self.assertIsNotNone(active[0].lightbar_box_2d)
        self.assertGreater(confirmed_hits, 5, "Ambulans nie wrócił jako aktywny po włączeniu kogutów!")

        # 3) Koguty gasną -> po opróżnieniu okna FFT (1.0 s) + timeoutcie (1.0 s) pojazd ponownie znika
        last_active = None
        for _ in range(60):
            last_active = detector.update(dark, obs)
        self.assertEqual(last_active, [], "Po wyłączeniu świateł na > 2.0 s ambulans powinien zniknąć!")

    def test_analyze_state_does_not_trigger_emergency_active_json_until_strobe_confirmed(self) -> None:
        """W fazie ANALYZE (strobe_confirmed=False) JSON zwraca emergency_active=False,
        a dopiero po potwierdzeniu migania na dachu przełącza się na emergency_active=True.
        """
        fps = 30.0
        cfg = StrobeConfig(
            mode="delta",
            unconfirmed_grace_seconds=1.5,
            grace_min_confidence=0.55,
            grace_min_frames=3,
        )
        detector = StrobeDetector(fps=fps, cfg=cfg)
        box = Box2D(80, 60, 240, 200)
        obs = [VehicleObservation(track_id=96, label="emergency_vehicle", confidence=0.86, box=box)]
        dark = _make_vehicle_frame(None, box=box)

        # Faza ANALYZE (pojazd wykryty, brak migania): HUD widzi ANALYZE, ale JSON ma emergency_active=False!
        for _ in range(5):
            active = detector.update(dark, obs)
        self.assertEqual(len(active), 1)
        self.assertFalse(active[0].strobe_confirmed)
        payload_analyze = format_frame_result(active)
        self.assertEqual(payload_analyze, {"emergency_active": False, "vehicles": []})
        self.assertTrue(validate_frame_result(payload_analyze))

        # Teraz dach zaczyna migać w 4 Hz -> po potwierdzeniu JSON przechodzi na emergency_active=True + lightbar!
        confirmed_payload = None
        for i in range(30):
            is_on = np.sin(2.0 * np.pi * 4.0 * (i / fps)) > 0.0
            color = (255, 40, 10) if is_on else None
            active = detector.update(_make_vehicle_frame(color, box=box), obs)
            payload = format_frame_result(active)
            self.assertTrue(validate_frame_result(payload))
            if payload["emergency_active"]:
                confirmed_payload = payload
                break

        self.assertIsNotNone(confirmed_payload, "Po wykryciu migania JSON powinien ustawić emergency_active=True!")
        assert confirmed_payload is not None
        self.assertEqual(len(confirmed_payload["vehicles"]), 1)
        self.assertIn("lightbar_box_2d", confirmed_payload["vehicles"][0])

    def test_analyze_cancels_early_on_confident_raw_other_vehicle(self) -> None:
        """Zwykłe auto z 1-klatkowego błędu YOLO nie wchodzi w ANALYZE, a 5 kl. other_vehicle >= 0.70 anuluje ANALYZE."""
        fps = 30.0
        cfg = StrobeConfig(
            mode="delta", unconfirmed_grace_seconds=1.5, grace_min_confidence=0.55, grace_min_frames=3
        )
        detector = StrobeDetector(fps=fps, cfg=cfg)
        box = Box2D(80, 60, 240, 200)
        dark = _make_vehicle_frame(None, box=box)

        # Wejście w ANALYZE po 3 klatkach surowego emergency_vehicle
        obs_em = [
            VehicleObservation(
                track_id=97, label="emergency_vehicle", confidence=0.80, box=box, raw_label="emergency_vehicle"
            )
        ]
        for _ in range(3):
            active = detector.update(dark, obs_em)
        self.assertEqual(len(active), 1)
        self.assertFalse(active[0].strobe_confirmed)

        # 5 klatek pewnego other_vehicle -> anuluje fazę ANALYZE
        obs_other = [
            VehicleObservation(
                track_id=97, label="emergency_vehicle", confidence=0.90, box=box, raw_label="other_vehicle"
            )
        ]
        for _ in range(5):
            active = detector.update(dark, obs_other)
        self.assertEqual(active, [])


if __name__ == "__main__":
    unittest.main()
