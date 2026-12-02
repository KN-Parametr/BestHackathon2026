"""Główny punkt wejścia aplikacji (Intel DL Streamer: Etap A + detektor migających świateł)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from detection.builder import build_pipeline
from detection.config import PipelineConfig, VehicleModelConfig, load_config
from detection.runner import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-Time Emergency Vehicle Detection (Intel DL Streamer + OpenVINO)"
    )
    parser.add_argument("--input", type=Path, required=True, help="Ścieżka do pliku wideo MP4")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("/app/configs/stage_strobe.yaml"),
        help="Ścieżka do pliku konfiguracyjnego YAML",
    )
    parser.add_argument(
        "--stage",
        choices=["a", "classify", "strobe"],
        default=None,
        help="Etap potoku: 'a' (samo YOLO), 'classify' (YOLO+ResNet/CNN+NMS) lub 'strobe' (pełna kaskada + światła)",
    )
    parser.add_argument("--model", type=Path, default=None, help="Nadpisz ścieżkę do lokalnego .xml")
    parser.add_argument("--labels", type=Path, default=None, help="Nadpisz ścieżkę do pliku etykiet .txt")
    parser.add_argument("--device", type=str, default=None, help="Urządzenie OpenVINO dla YOLO: CPU, GPU, NPU, AUTO")
    parser.add_argument("--threshold", type=float, default=None, help="Próg pewności detekcji YOLO (0-1)")
    parser.add_argument("--nireq", type=int, default=None, help="Liczba równoległych żądań OpenVINO")
    parser.add_argument(
        "--vehicle-interval",
        type=int,
        default=None,
        help="Interwał inferencji Modelu 1 (1=każda klatka, 2=co druga klatka z gvatrack)",
    )
    parser.add_argument(
        "--tracking-type",
        type=str,
        default=None,
        help="Algorytm gvatrack (np. zero-term-imageless, short-term-imageless)",
    )
    parser.add_argument(
        "--classifier",
        choices=["resnet18", "cnn", "none"],
        default=None,
        help="Szybki wybór lokalnego klasyfikatora ROI: resnet18 (FP16), cnn (50 KB) lub none (wyłączony)",
    )
    parser.add_argument(
        "--classifier-device",
        type=str,
        default=None,
        help="Urządzenie OpenVINO dla klasyfikatora (gvaclassify): CPU, GPU, NPU, AUTO",
    )
    parser.add_argument(
        "--classifier-threshold",
        type=float,
        default=None,
        help="Próg p(emergency) klasyfikatora ROI (0-1, domyślnie 0.50)",
    )
    parser.add_argument(
        "--reclassify-interval",
        type=int,
        default=None,
        help="Co ile klatek gvaclassify ponownie klasyfikuje ten sam track_id (domyślnie 3)",
    )
    parser.add_argument("--output", type=Path, default=None, help="Ścieżka do wyjściowego pliku MP4")
    parser.add_argument(
        "--json",
        type=Path,
        default=None,
        help="Ścieżka do pliku metadanych JSON per klatka (.jsonl zalecane lub .json)",
    )
    parser.add_argument(
        "--strobe-mode",
        choices=["delta", "classic"],
        default=None,
        help="Algorytm detekcji świateł: 'delta' (2D Δ-power Blue/Red/White) lub 'classic' (4 strefy HSV)",
    )
    parser.add_argument(
        "--white-flash",
        action="store_true",
        help="Włącza eksperymentalny 3. kanał czysto białych błysków w trybie strobe 'delta'",
    )
    parser.add_argument(
        "--no-white-flash",
        action="store_true",
        help="Wyłącza 3. kanał czysto białych błysków w trybie strobe 'delta' (domyślnie wyłączony)",
    )
    parser.add_argument(
        "--no-class-memory",
        action="store_true",
        help="Wyłącza stabilizację klas yolo_polishing.ClassMemory przed StrobeDetector",
    )
    parser.add_argument(
        "--grace-seconds",
        type=float,
        default=None,
        help="Okno weryfikacji (s) dla emergency_vehicle zanim zostanie odrzucony bez migania (0=wył., dom. 1.0)",
    )
    parser.add_argument(
        "--grace-min-conf",
        type=float,
        default=None,
        help="Minimalna pewność YOLO (0-1) do wejścia w okno weryfikacji bez migania (dom. 0.55)",
    )
    parser.add_argument(
        "--strict-json",
        action="store_true",
        help="Zapisuj w JSON wyłącznie ścisłe pola specyfikacji (confidence, box_2d, lightbar_box_2d)",
    )
    parser.add_argument(
        "--show-passive",
        action="store_true",
        help="Rysuj dodatkowo dyskretne szare ramki dla nieaktywnych śledzonych pojazdów",
    )
    parser.add_argument("--display", action="store_true", help="Otwórz okno podglądu na żywo")
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Tryb benchmarkowy (fakesink — mierzy czysty FPS potoku bez zapisu MP4)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Waliduje lokalny model i wypisuje łańcuch potoku bez uruchamiania GStreamera",
    )
    return parser.parse_args()


def resolve_config(args: argparse.Namespace) -> PipelineConfig:
    if args.config.is_file():
        cfg = load_config(args.config)
    elif args.model is not None:
        cfg = PipelineConfig(vehicle_model=VehicleModelConfig(xml=args.model))
    else:
        raise FileNotFoundError(
            f"Nie znaleziono pliku konfiguracyjnego {args.config} ani nie podano --model."
        )

    vm = cfg.vehicle_model
    if args.stage is not None:
        cfg.stage = args.stage
    if args.model is not None:
        vm.xml = args.model
    if args.labels is not None:
        vm.labels = args.labels
    if args.device is not None:
        vm.device = args.device
    if args.threshold is not None:
        vm.threshold = args.threshold
    if args.nireq is not None:
        vm.nireq = args.nireq
    if args.vehicle_interval is not None:
        vm.inference_interval = args.vehicle_interval
    if args.tracking_type is not None:
        cfg.tracker.tracking_type = args.tracking_type
    if args.classifier is not None:
        if args.classifier == "none":
            cfg.classifier.enabled = False
        else:
            preset_dir = Path(f"/app/models/openvino/{args.classifier}-verifier/FP16")
            cfg.classifier.enabled = True
            cfg.classifier.xml = preset_dir / "model.xml"
            cfg.classifier.model_proc = preset_dir / "model-proc.json"
    if args.classifier_device is not None:
        cfg.classifier.device = args.classifier_device
    if args.classifier_threshold is not None:
        cfg.classifier.threshold = args.classifier_threshold
    if args.reclassify_interval is not None:
        cfg.classifier.reclassify_interval = args.reclassify_interval
    if args.strobe_mode is not None:
        cfg.strobe.mode = args.strobe_mode
    if args.white_flash:
        cfg.strobe.enable_white_flash = True
    if args.no_white_flash:
        cfg.strobe.enable_white_flash = False
    if args.no_class_memory:
        cfg.class_memory.enabled = False
    if args.grace_seconds is not None:
        cfg.strobe.unconfirmed_grace_seconds = args.grace_seconds
    if args.grace_min_conf is not None:
        cfg.strobe.grace_min_confidence = args.grace_min_conf
    if args.strict_json:
        cfg.strobe.strict_spec = True
    if args.show_passive:
        cfg.strobe.show_passive = True

    return cfg


def main() -> int:
    args = parse_args()
    cfg = resolve_config(args)
    if cfg.stage == "a":
        stage_label = "Etap A (samo YOLO)"
    elif cfg.stage == "classify":
        stage_label = "Classify (YOLO + gvatrack + gvaclassify + NMS + JSON)"
    elif cfg.classifier.enabled:
        stage_label = "Kaskada 3-etapowa (YOLO + gvatrack + gvaclassify + HSV/FFT + NMS + JSON)"
    else:
        stage_label = "Strobe (YOLO + gvatrack + HSV/FFT + NMS + JSON)"
    cfg_path = args.config if args.config.is_file() else None

    if args.dry_run:
        pipeline_str = build_pipeline(
            cfg=cfg,
            input_mp4=args.input,
            output_mp4=args.output,
            json_out=args.json,
            config_path=cfg_path,
            display=args.display,
            benchmark=args.benchmark,
            encoder_override=("openh264enc", "h264parse"),
        )
        print(f"[DRY-RUN OK] ({stage_label}) Wygenerowany potok:")
        print(pipeline_str)
        return 0

    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)

    pipeline_str = build_pipeline(
        cfg=cfg,
        input_mp4=args.input,
        output_mp4=args.output,
        json_out=args.json,
        config_path=cfg_path,
        display=args.display,
        benchmark=args.benchmark,
    )
    return run_pipeline(pipeline_str, stage_label=stage_label)


if __name__ == "__main__":
    sys.exit(main())
