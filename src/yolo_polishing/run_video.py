"""Run YOLO by itself or with class memory in Intel DL Streamer."""

import argparse
from dataclasses import asdict, fields
from pathlib import Path
import sys

from detection.builder import build_pipeline
from detection.config import PipelineConfig, VehicleModelConfig
from detection.runner import run_pipeline
from yolo_polishing.class_memory import MemoryConfig


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="Local YOLO OpenVINO XML")
    parser.add_argument("--output", type=Path, help="Save an annotated MP4 to this new path")
    parser.add_argument("--display", action="store_true", help="Open a local GStreamer display")
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--threshold", type=float, default=0.25, help="YOLO inference threshold")
    parser.add_argument("--display-threshold", type=float, default=0.50, help="Minimum detection score to draw a box")
    parser.add_argument("--class-memory", action="store_true", help="Enable temporal class stabilization")
    options = {
        "class_memory_seconds": "Seconds in a class before it becomes harder to switch",
        "switch_seconds": "Consecutive seconds of a competing class before an early switch",
        "locked_switch_seconds": "Consecutive seconds of a competing class after the current class is established",
        "override_seconds": "Consecutive seconds of high-confidence competing evidence before a fast switch",
        "emergency_release_seconds": "Consecutive ordinary seconds required to clear emergency (0 uses the regular rules)",
        "switch_confidence": "Minimum competing detection score for the fast switch",
        "track_timeout": "Seconds to remember a disappeared track",
        "match_iou": "Minimum box overlap to associate with a track",
        "hold_box_seconds": "Show the last box for up to this many seconds when detections disappear",
    }
    for option in fields(MemoryConfig):
        parser.add_argument("--" + option.name.replace("_", "-"), type=float,
                            default=option.default, help=options[option.name])
    args = parser.parse_args()
    if args.output is None and not args.display:
        parser.error("Pass --output or --display.")
    if args.output and (args.output.exists() or args.output.is_symlink() or args.output.suffix.lower() != ".mp4"):
        parser.error("--output must be a new .mp4 path.")
    if not 0 < args.threshold <= args.display_threshold <= 1:
        parser.error("Use 0 < --threshold <= --display-threshold <= 1.")
    try:
        memory = MemoryConfig(**{option.name: getattr(args, option.name) for option in fields(MemoryConfig)})
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init(None)
        config = PipelineConfig(
            stage="a", vehicle_model=VehicleModelConfig(xml=args.model, device=args.device,
                                                       threshold=args.threshold)
        )
        pipeline = build_pipeline(
            config, args.input, output_mp4=args.output, display=args.display,
            stage_a_overlay={"display_threshold": args.display_threshold,
                             "memory_config": asdict(memory) if args.class_memory else None},
        )
        return run_pipeline(pipeline, stage_label="YOLO + class memory" if args.class_memory else "YOLO")
    except (OSError, ValueError, RuntimeError) as error:
        print(f"YOLO video failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
