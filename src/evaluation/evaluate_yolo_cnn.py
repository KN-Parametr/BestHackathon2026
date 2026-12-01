"""Compare YOLO and YOLO + CNN on the same held-out YOLO detection split."""

import argparse
import json
import random
import sys
from pathlib import Path
from tempfile import mkdtemp

import torch
import yaml
from tqdm import tqdm


SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dataset.check_dataset import image_paths, parse_annotation, read_class_names, read_text
from dataset.prepare_cnn_dataset import label_path, read_pixels
from detection.cnn_verifier import EMERGENCY_NAMES, Detection, YOLOCNNPipeline, binary_metrics, sha256_file
from detection.roi import Box, yolo_to_xyxy


def intersection_over_union(a: Box, b: Box) -> float:
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def match_detections(detections: list[Detection], truth: list[Box], threshold: float) -> tuple[int, int, int]:
    unmatched = set(range(len(truth)))
    for detection in sorted(detections, key=lambda item: -item.confidence):
        best_iou, best = max(
            ((intersection_over_union(detection.box, truth[index]), index) for index in unmatched),
            default=(0.0, -1),
        )
        if best >= 0 and best_iou >= threshold:
            unmatched.remove(best)
    tp = len(truth) - len(unmatched)
    return tp, len(detections) - tp, len(unmatched)


def load_split(data: Path, split: str) -> tuple[dict[int, str], list[Path]]:
    metadata = yaml.safe_load(read_text(data))
    classes = read_class_names(data)
    if not any(name.casefold() in EMERGENCY_NAMES for name in classes.values()):
        raise ValueError("The evaluation dataset has no emergency-vehicle annotations.")
    relative = metadata.get(split)
    if not isinstance(relative, str) or not relative.strip():
        raise ValueError(f"The dataset does not define an image directory for split {split}.")
    root = data.parent / (metadata.get("path") or ".")
    folder = (root / relative).resolve()
    if "images" not in folder.parts:
        raise ValueError(f"Expected a YOLO images directory: {folder}")
    images = image_paths(folder)
    if not images:
        raise ValueError(f"No images in {folder}.")
    return classes, images


def evaluate(pipeline, images, classes, iou):
    totals = [[0, 0, 0] for _ in range(2)]
    for image in tqdm(images, desc="Evaluating", unit="image"):
        rgb = read_pixels(image)
        height, width = rgb.shape[:2]
        truth = []
        for line in read_text(label_path(image)).splitlines():
            if line.strip():
                class_id, box = parse_annotation(line, classes)
                if classes[class_id].casefold() in EMERGENCY_NAMES:
                    truth.append(yolo_to_xyxy(tuple(map(float, box)), width, height))
        for total, detections in zip(totals, pipeline.predict(rgb)):
            for index, count in enumerate(match_detections(detections, truth, iou)):
                total[index] += count
    return {name: binary_metrics(*counts) for name, counts in zip(("yolo", "yolo_cnn"), totals)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yolo", type=Path, required=True)
    parser.add_argument("--cnn", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=SRC / "dataset/processed/binary/data.yaml")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output", type=Path, default=SRC / "results/yolo_cnn")
    parser.add_argument("--yolo-conf", type=float, default=0.25)
    parser.add_argument("--cnn-conf", type=float, default=0.5)
    parser.add_argument("--iou", type=float, default=0.5, help="IoU required to match a detection to a label")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--limit", type=int, help="Seeded image subset for a quick execution check")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not all(0 < threshold <= 1 for threshold in (args.iou, args.yolo_conf, args.cnn_conf)):
        parser.error("Thresholds must be in (0, 1].")
    if args.imgsz < 32 or (args.limit is not None and args.limit < 1):
        parser.error("--imgsz must be >= 32 and --limit must be positive.")
    classes, images = load_split(args.data.resolve(), args.split)
    pipeline = YOLOCNNPipeline(args.yolo, args.cnn, torch.device(args.device),
                               args.yolo_conf, args.cnn_conf, args.imgsz)
    if args.limit is not None and args.limit < len(images):
        images = sorted(random.Random(args.seed).sample(images, args.limit))
    for image in images:
        if sha256_file(image) in pipeline.cnn.source_hashes:
            raise ValueError(f"Evaluation image overlaps the CNN training or validation data: {image}")
    metrics = evaluate(pipeline, images, classes, args.iou)
    args.output.mkdir(parents=True, exist_ok=True)
    report = Path(mkdtemp(prefix="comparison-", dir=args.output)) / "metrics.json"
    baseline, cascade = metrics["yolo"], metrics["yolo_cnn"]
    report.write_text(json.dumps({
        "configuration": vars(args), "images": len(images), "metrics": metrics,
        "detections_removed": baseline["tp"] + baseline["fp"] - cascade["tp"] - cascade["fp"],
    }, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Emergency-vehicle detection on {len(images)} {args.split} images")
    for mode, result in metrics.items():
        print(f"{mode}: precision={result['precision']:.3f}, recall={result['recall']:.3f}, "
              f"F1={result['f1']:.3f}, TP={result['tp']}, FP={result['fp']}, FN={result['fn']}")
    print(f"False positives removed: {baseline['fp'] - cascade['fp']}")
    print(f"Additional misses: {cascade['fn'] - baseline['fn']}")
    print(f"Report: {report}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"Evaluation failed: {error}")
