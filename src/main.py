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
        default=Path("/app/configs/stage_a_trained.yaml"),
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
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Dwustopniowy potok (YOLO -> gvatrack -> ResNet -> N z M): zapisuje --output (MP4) i --jsonl",
    )
    parser.add_argument(
        "--pipeline-config", type=Path, default=None, help="YAML dwustopniowego potoku (domyślnie configs/pipeline.yaml)"
    )
    parser.add_argument("--jsonl", type=Path, default=None, help="Plik JSONL z wynikiem dla każdej klatki (--analyze)")
    return parser.parse_args()


def run_analysis(args: argparse.Namespace) -> int:
    """CLI nad detection.api.iter_analysis (ten sam kod, który wywołuje backend)."""
    import json
    import threading

    import cv2

    from detection.api import iter_analysis
    from detection.config import load_pipeline_config
    from detection.dls_pipeline import build_pipeline_string, check_models

    if args.dry_run:
        cfg = load_pipeline_config(args.pipeline_config)
        check_models(cfg)
        print("[DRY-RUN OK] Modele zweryfikowane. Potok:")
        print(build_pipeline_string(cfg, args.input.expanduser().resolve()))
        return 0

    writer = None
    jsonl = args.jsonl.open("w", encoding="utf-8") if args.jsonl else None
    frames = 0
    try:
        for out in iter_analysis(str(args.input), str(args.pipeline_config) if args.pipeline_config else None, threading.Event()):
            if args.output is not None and writer is None:
                h, w = out.annotated_frame.shape[:2]
                args.output.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (w, h))
            if writer is not None:
                writer.write(out.annotated_frame)
            if jsonl is not None:
                jsonl.write(json.dumps({"frame_id": out.frame_id, "timestamp_ms": round(out.timestamp_ms, 3),
                                        "pipeline_fps": round(out.pipeline_fps, 2), "result": out.result}) + "\n")
            frames += 1
    finally:
        if writer is not None:
            writer.release()
        if jsonl is not None:
            jsonl.close()
    print(f"[OK] Przetworzono klatek: {frames}")
    return 0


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
    if args.analyze:
        return run_analysis(args)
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
