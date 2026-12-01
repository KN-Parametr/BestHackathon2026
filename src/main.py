"""Główny punkt wejścia aplikacji — Etap A (Intel DL Streamer + lokalny model OpenVINO IR)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from detection.builder import build_stage_a_pipeline
from detection.config import StageAConfig, VehicleModelConfig, load_config
from detection.runner import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-Time Emergency Vehicle Detection — Etap A (Intel DL Streamer)"
    )
    parser.add_argument("--input", type=Path, required=True, help="Ścieżka do pliku wideo MP4")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("/app/configs/stage_a_placeholder.yaml"),
        help="Ścieżka do pliku konfiguracyjnego YAML",
    )
    parser.add_argument("--model", type=Path, default=None, help="Nadpisz ścieżkę do lokalnego .xml")
    parser.add_argument("--labels", type=Path, default=None, help="Nadpisz ścieżkę do pliku etykiet .txt")
    parser.add_argument("--device", type=str, default=None, help="Urządzenie OpenVINO: CPU, GPU, NPU, AUTO")
    parser.add_argument("--threshold", type=float, default=None, help="Próg pewności detekcji (0-1)")
    parser.add_argument("--nireq", type=int, default=None, help="Liczba równoległych żądań OpenVINO")
    parser.add_argument("--output", type=Path, default=None, help="Ścieżka do wyjściowego pliku MP4")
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


def resolve_config(args: argparse.Namespace) -> StageAConfig:
    if args.config.is_file():
        cfg = load_config(args.config)
    elif args.model is not None:
        cfg = StageAConfig(vehicle_model=VehicleModelConfig(xml=args.model))
    else:
        raise FileNotFoundError(
            f"Nie znaleziono pliku konfiguracyjnego {args.config} ani nie podano --model."
        )

    vm = cfg.vehicle_model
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

    return cfg


def main() -> int:
    args = parse_args()
    cfg = resolve_config(args)

    if args.dry_run:
        pipeline_str = build_stage_a_pipeline(
            cfg=cfg,
            input_mp4=args.input,
            output_mp4=args.output,
            display=args.display,
            benchmark=args.benchmark,
            encoder_override=("x264enc speed-preset=ultrafast tune=zerolatency", "h264parse"),
        )
        print("[DRY-RUN OK] Lokalny model zweryfikowany. Wygenerowany potok:")
        print(pipeline_str)
        return 0

    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)

    pipeline_str = build_stage_a_pipeline(
        cfg=cfg,
        input_mp4=args.input,
        output_mp4=args.output,
        display=args.display,
        benchmark=args.benchmark,
    )
    return run_pipeline(pipeline_str)


if __name__ == "__main__":
    sys.exit(main())
