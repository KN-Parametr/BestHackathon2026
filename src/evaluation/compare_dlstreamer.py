"""Run three Intel DL Streamer pipelines on the same input video."""

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from tempfile import mkdtemp

if __package__:
    from .dlstreamer_overlay import EMERGENCY, OTHER, VEHICLES, detection_label, final_label
else:
    from dlstreamer_overlay import EMERGENCY, OTHER, VEHICLES, detection_label, final_label



def gst_has(element: str) -> bool:
    return subprocess.run(
        ["gst-inspect-1.0", element], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    ).returncode == 0


def summarize(path: Path, classify: bool) -> dict:
    counts = Counter()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            frame = json.loads(line)
            counts["frames"] += 1
            for obj in frame.get("objects", []):
                original = detection_label(obj)
                if original not in VEHICLES:
                    continue
                counts[original] += 1
                label = final_label(obj, classify)
                counts["final", label] += 1
                if classify and original == OTHER and label == "emergency":
                    counts["promoted"] += 1
                if classify and original == EMERGENCY and label == OTHER:
                    counts["demoted"] += 1
    return {
        "frames": counts["frames"],
        "yolo_vehicle_boxes": counts[EMERGENCY] + counts[OTHER],
        "yolo_emergency_boxes": counts[EMERGENCY],
        "accepted_emergency_boxes": counts["final", "emergency"],
        "final_other_vehicle_boxes": counts["final", OTHER],
        "promoted_to_emergency": counts["promoted"],
        "rejected_by_classifier": counts["demoted"],
        "unclassified_boxes": counts["final", None],
    }


def run_variant(args: argparse.Namespace, run: Path, variant: str, encoder: str) -> dict:
    video = run / f"{variant}.mp4"
    metadata = run / f"{variant}.jsonl"
    yolo = args.models / "yolo11s" / "yolo11s.xml"
    command = [
        "gst-launch-1.0", "-e", "-q", "filesrc", f"location={args.input}", "!", "decodebin",
        "!", "videoconvert", "!", "video/x-raw,format=BGR",
        "!", "gvadetect", f"model={yolo}", f"device={args.device}", f"threshold={args.threshold}",
        "pre-process-backend=opencv",
    ]
    classify = variant != "yolo"
    if classify:
        classifier = args.models / variant.removeprefix("yolo_")
        command.extend([
            "!", "queue", "!", "gvaclassify", f"model={classifier / 'model.xml'}",
            f"model-proc={classifier / 'model-proc.json'}", f"device={args.device}",
            "inference-region=roi-list", "pre-process-backend=opencv",
        ])
    overlay_function = {"yolo": "show_yolo", "yolo_cnn": "show_cnn", "yolo_resnet18": "show_resnet18"}[variant]
    command.extend([
        "!", "gvametaconvert", "add-empty-results=true", "!", "gvametapublish",
        "method=file", "file-format=json-lines", f"file-path={metadata}",
        "!", "gvapython", f"module={Path(__file__).with_name('dlstreamer_overlay.py').resolve()}",
        f"function={overlay_function}",
        "!", "videoconvert", "!", encoder, "!", "h264parse",
        "!", "mp4mux", "!", "filesink", f"location={video}",
    ])
    log = run / f"{variant}.log"
    print(f"Running {variant}...", flush=True)
    start = time.monotonic()
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    seconds = time.monotonic() - start
    if process.returncode:
        raise RuntimeError(f"{variant}: GStreamer failed. See {log}")
    if not video.is_file() or not video.stat().st_size:
        raise RuntimeError(f"{variant}: empty video output. See {log}")
    stats = summarize(metadata, classify)
    if not stats["frames"]:
        raise RuntimeError(f"{variant}: no frame metadata. See {log}")
    if classify and stats["yolo_vehicle_boxes"] and stats["unclassified_boxes"] == stats["yolo_vehicle_boxes"]:
        raise RuntimeError(f"{variant}: no vehicle proposals received a classifier label. See {metadata}")
    return {**stats, "wall_seconds": round(seconds, 3), "video": video.name, "metadata": metadata.name}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True, help="Bundle's openvino directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--threshold", type=float, default=0.25)
    args = parser.parse_args()
    args.input, args.models, args.output = (path.resolve() for path in (args.input, args.models, args.output))
    if not args.input.is_file() or not 0 < args.threshold <= 1:
        parser.error("--input must be a readable video and --threshold must be in (0, 1].")
    try:
        for element in ("gvadetect", "gvaclassify", "gvametaconvert", "gvametapublish", "gvapython"):
            if not gst_has(element):
                raise RuntimeError(f"Missing DL Streamer element: {element}")
        encoder = next((name for name in ("x264enc", "openh264enc") if gst_has(name)), None)
        if encoder is None:
            raise RuntimeError("Missing GStreamer H.264 encoder (x264enc or openh264enc).")
        for relative in ("yolo11s/yolo11s.xml", "cnn/model.xml", "resnet18/model.xml"):
            path = args.models / relative
            if not path.is_file() or not path.with_suffix(".bin").is_file():
                raise FileNotFoundError(f"Missing OpenVINO XML/BIN pair: {path}")
            if relative != "yolo11s/yolo11s.xml" and not (path.parent / "model-proc.json").is_file():
                raise FileNotFoundError(f"Missing classifier model-proc.json: {path.parent}")
        args.output.mkdir(parents=True, exist_ok=True)
        run = Path(mkdtemp(prefix="comparison-", dir=args.output))
        print(f"Output directory: {run}", flush=True)
        results = {}
        for variant in ("yolo", "yolo_cnn", "yolo_resnet18"):
            results[variant] = run_variant(args, run, variant, encoder)
            print(json.dumps(results[variant]), flush=True)
        report = {"input": str(args.input), "device": args.device,
                  "yolo_threshold": args.threshold, "classifier_scope": "all_vehicle_rois", "variants": results}
        (run / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    except (OSError, RuntimeError, ValueError) as error:
        print(f"DL Streamer comparison failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
