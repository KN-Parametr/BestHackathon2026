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
        self.assertLessEqual(first_active_frame, 12, f"Zbyt duży TTAL: klatka {first_active_frame}")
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
            cfg.classifier.enabled = False
            pipe = build_pipeline(
                cfg=cfg,
                input_mp4=video_in,
                output_mp4=tmp_dir / "out.mp4",
                json_out=tmp_dir / "out.jsonl",
                encoder_override=("openh264enc", "h264parse"),
            )
            self.assertIn("gvatrack tracking-type=zero-term-imageless", pipe)
            self.assertIn("gvapython", pipe)
            self.assertIn("StrobePipelineNode", pipe)
            self.assertIn("gvafpscounter", pipe)

    def test_cascade_pipeline_builder_includes_gvaclassify(self) -> None:
        cfg = load_config(SRC_DIR / "configs" / "stage_strobe.yaml")
        self.assertTrue(cfg.classifier.enabled)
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
        self.assertGreater(hits, 20, "Potwierdzona przez ResNet-18 karetka na sygnale nie uruchomiła alarmu!")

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


if __name__ == "__main__":
    unittest.main()
