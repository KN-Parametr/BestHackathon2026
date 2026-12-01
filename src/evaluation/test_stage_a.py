"""Testy jednostkowe dla Etapu A (konfiguracja, walidacja lokalnego modelu, builder potoku)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from detection.builder import build_stage_a_pipeline
from detection.config import StageAConfig, VehicleModelConfig, load_config


def _make_fake_local_model(tmp_dir: Path) -> Path:
    xml_path = tmp_dir / "vehicles_fp16.xml"
    bin_path = tmp_dir / "vehicles_fp16.bin"
    xml_path.write_text("<net/>", encoding="utf-8")
    bin_path.write_bytes(b"\x00\x01")
    return xml_path


class TestStageAPipeline(unittest.TestCase):
    def test_load_placeholder_yaml(self) -> None:
        cfg_path = SRC_DIR / "configs" / "stage_a_placeholder.yaml"
        cfg = load_config(cfg_path)
        self.assertEqual(cfg.vehicle_model.device, "CPU")
        self.assertAlmostEqual(cfg.vehicle_model.threshold, 0.35)
        self.assertEqual(cfg.vehicle_model.nireq, 4)
        self.assertEqual(cfg.vehicle_model.xml.name, "yolo11s.xml")

    def test_load_trained_and_prod_yaml(self) -> None:
        trained_cfg = load_config(SRC_DIR / "configs" / "stage_a_trained.yaml")
        self.assertEqual(trained_cfg.vehicle_model.device, "CPU")
        self.assertEqual(trained_cfg.vehicle_model.xml.name, "yolo11s-binary-best.xml")
        self.assertIsNotNone(trained_cfg.vehicle_model.labels)

        prod_cfg = load_config(SRC_DIR / "configs" / "prod_intel.yaml")
        self.assertEqual(prod_cfg.vehicle_model.device, "GPU")
        self.assertEqual(prod_cfg.vehicle_model.xml.name, "yolo11s-binary-best.xml")

    def test_validate_local_rejects_missing_bin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            xml_only = Path(tmp) / "only_xml.xml"
            xml_only.write_text("<net/>", encoding="utf-8")

            cfg = VehicleModelConfig(xml=xml_only)
            with self.assertRaisesRegex(FileNotFoundError, r"\.bin"):
                cfg.validate_local()

    def test_build_stage_a_pipeline_file_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            xml_path = _make_fake_local_model(tmp_dir)
            video_in = tmp_dir / "input.mp4"
            video_in.write_bytes(b"fake-mp4")
            video_out = tmp_dir / "out" / "annotated.mp4"

            cfg = StageAConfig(
                vehicle_model=VehicleModelConfig(
                    xml=xml_path,
                    device="CPU",
                    threshold=0.4,
                    nireq=2,
                )
            )

            pipeline_str = build_stage_a_pipeline(
                cfg=cfg,
                input_mp4=video_in,
                output_mp4=video_out,
                encoder_override=("openh264enc", "h264parse"),
            )

            self.assertIn(f'filesrc location="{video_in.resolve()}"', pipeline_str)
            self.assertIn(f'gvadetect model="{xml_path.resolve()}"', pipeline_str)
            self.assertIn("pre-process-backend=opencv", pipeline_str)
            self.assertIn("gvawatermark", pipeline_str)
            self.assertIn("gvafpscounter", pipeline_str)
            self.assertIn(f'filesink location="{video_out.resolve()}"', pipeline_str)
            self.assertTrue(video_out.parent.is_dir())

    def test_build_stage_a_pipeline_benchmark_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            xml_path = _make_fake_local_model(tmp_dir)
            video_in = tmp_dir / "input.mp4"
            video_in.write_bytes(b"fake-mp4")

            cfg = StageAConfig(vehicle_model=VehicleModelConfig(xml=xml_path, device="GPU"))
            pipeline_str = build_stage_a_pipeline(cfg=cfg, input_mp4=video_in, benchmark=True)

            self.assertIn("pre-process-backend=va-surface-sharing", pipeline_str)
            self.assertIn("fakesink sync=false", pipeline_str)


if __name__ == "__main__":
    unittest.main()
