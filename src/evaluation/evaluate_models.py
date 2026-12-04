"""Measure binary vehicle detection and ROI gates on one held-out EVdet split."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import platform
import time

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
from tqdm import tqdm

from dataset.check_dataset import parse_annotation, read_text
from dataset.prepare_cnn_dataset import label_path
from detection.cnn_verifier import CNNVerifier, Detection, EMERGENCY_NAMES, binary_metrics, sha256_file
from detection.roi import yolo_to_xyxy
from evaluation.evaluate_yolo_cnn import load_split
from fine_tuning.experiment import match_frame


SRC = Path(__file__).resolve().parents[1]
IOU_LEVELS = np.linspace(.5, .95, 10)


def ious(box, truth):
    lower = np.maximum(box[:2], truth[:, :2])
    upper = np.minimum(box[2:], truth[:, 2:])
    intersection = np.prod(np.maximum(upper - lower, 0), axis=1)
    return intersection / np.maximum(1e-12, np.prod(box[2:] - box[:2]) +
                                     np.prod(truth[:, 2:] - truth[:, :2], axis=1) - intersection)


def ap_matches(predictions, truth):
    by_class = {label: np.asarray([b for b, cls in truth if cls == label]).reshape(-1, 4) for label in (0, 1)}
    matched = {label: np.zeros((len(boxes), len(IOU_LEVELS)), bool) for label, boxes in by_class.items()}
    for box, label, score in sorted(predictions, key=lambda row: -row[2]):
        matches = np.zeros(len(IOU_LEVELS), bool)
        if len(by_class[label]):
            scores = ious(np.asarray(box), by_class[label])
            available = np.where(matched[label], -1, scores[:, None])
            best = available.argmax(axis=0)
            valid = available[best, np.arange(len(IOU_LEVELS))] >= IOU_LEVELS
            matched[label][best[valid], np.flatnonzero(valid)] = True
            matches = valid
        yield label, score, matches


def curves(rows, targets):
    scores = np.asarray([entry[0] for entry in rows])
    order = np.argsort(-scores, kind="stable")
    if not len(order):
        return np.zeros(10), [], []
    tp = np.cumsum(np.asarray([entry[1] for entry in rows])[order], axis=0)
    recall = tp / max(1, targets)
    precision = tp / np.arange(1, len(tp) + 1)[:, None]
    recall_points = np.linspace(0, 1, 101)
    interpolated = []
    for i in range(len(IOU_LEVELS)):
        envelope = np.maximum.accumulate(precision[::-1, i])[::-1]
        idx = np.searchsorted(recall[:, i], recall_points, side="left")
        interpolated.append(np.r_[envelope, 0][idx])
    return np.mean(interpolated, axis=1), recall_points.tolist(), interpolated[0].tolist()


def collect(model, variants, samples, classes, cfg, device):
    all_rows = defaultdict(lambda: {0: [], 1: []})
    matrices = {name: [[0]*3 for _ in range(3)] for name in variants}
    timing = defaultdict(list)
    inference = defaultdict(list)
    truth_counts = [0, 0]
    cuda = str(device).startswith("cuda")

    def sync():
        if cuda:
            torch.cuda.synchronize(device)

    first = cv2.imread(str(samples[0]))
    for _ in range(8):
        model.predict(first, conf=cfg["candidate_confidence"], imgsz=cfg["imgsz"], device=str(device), verbose=False)
    for verifier in variants.values():
        if verifier:
            verifier.scores(cv2.cvtColor(first, cv2.COLOR_BGR2RGB), [Detection((0, 0, 32, 32), 1.)])
    for path in tqdm(samples, desc=" / ".join(variants)):
        begin = time.perf_counter()
        image = cv2.imread(str(path))
        if image is None:
            raise OSError(f"Cannot decode {path}")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if len(variants) > 1 else None
        sync()
        result = model.predict(image, conf=cfg["candidate_confidence"], imgsz=cfg["imgsz"],
                               device=str(device), verbose=False)[0]
        predictions = [(tuple(row[:4]), int(result.names[int(row[5])].casefold() in EMERGENCY_NAMES), row[4])
                       for row in result.boxes.data.cpu().tolist()]
        sync()
        shared = time.perf_counter() - begin
        height, width = image.shape[:2]
        truth = []
        for line in read_text(label_path(path)).splitlines():
            if line.strip():
                cls, box = parse_annotation(line, classes)
                label = int(classes[cls].casefold() in EMERGENCY_NAMES)
                truth.append((yolo_to_xyxy(tuple(map(float, box)), width, height), label))
                truth_counts[label] += 1
        candidates = [Detection(box, score) for box, label, score in predictions if label]
        for name, verifier in variants.items():
            selected = predictions
            overhead = 0.
            if verifier and candidates:
                sync()
                begin = time.perf_counter()
                scores = iter(verifier.scores(rgb, candidates))
                selected = [row for row in predictions if not row[1] or
                            (score := next(scores)) is not None and score >= cfg["verifier_confidence"]]
                sync()
                overhead = time.perf_counter() - begin
            timing[name].append(shared + overhead)
            inference[name].append(result.speed["inference"] + 1000 * overhead)
            match_frame([row for row in selected if row[2] >= cfg["confidence"]], truth, .5, matrices[name])
            for label, score, matches in ap_matches(selected, truth):
                all_rows[name][label].append((score, matches))
    for name in variants:
        matrix = matrices[name]
        tp = matrix[1][1]
        fp = matrix[0][1] + matrix[2][1]
        fn = matrix[1][0] + matrix[1][2]
        aps, rec, prec = zip(*(curves(all_rows[name][label], truth_counts[label]) for label in (0, 1)))
        yield name, {
            **binary_metrics(tp, fp, fn), "ordinary_fpr": matrix[0][1] / truth_counts[0],
            "matrix": matrix, "matrix_labels": ["Ordinary", "Emergency", "Background"],
            "map50": float(np.mean(aps, axis=0)[0]), "map50_95": float(np.mean(aps)),
            "pr_recall": rec[1], "pr_precision": prec[1], "fps": len(samples) / sum(timing[name]),
            "mean_inference_ms": float(np.mean(inference[name])),
        }


def main(config, output, device_name):
    cfg = json.loads(config.read_text())
    device = torch.device(device_name)
    classes, images = load_split(SRC / cfg["test_data"], "test")
    excluded = set()
    for data in cfg["exclude_training_data"]:
        for split in ("train", "val"):
            _, paths = load_split(SRC / data, split)
            excluded.update(map(sha256_file, paths))
    verifiers = {name: CNNVerifier(SRC / path, device) for name, path in cfg["verifiers"]}
    for verifier in verifiers.values():
        excluded.update(verifier.source_hashes)
    samples = [path for path in images if sha256_file(path) not in excluded]
    if not samples:
        raise ValueError("No common test images remain after provenance checks.")
    results = {}
    output.mkdir(parents=True, exist_ok=True)
    for name, weights in cfg["models"]:
        path = SRC / weights
        if not path.is_file():
            raise FileNotFoundError(path)
        model = YOLO(str(path))
        group = {name: None, **(verifiers if name == "YOLO11s Balanced" else {})}
        for label, values in collect(model, group, samples, classes, cfg, device):
            checkpoint_paths = [path] + [SRC / relative for key, relative in cfg["verifiers"] if key == label]
            parameter_count = sum(p.numel() for p in model.model.parameters())
            if verifier := group[label]:
                parameter_count += sum(p.numel() for p in verifier.model.parameters())
            results[label] = {**values, "parameters": parameter_count,
                              "size_mb": sum(p.stat().st_size for p in checkpoint_paths)/1e6,
                              "checkpoints": {str(p.relative_to(SRC)): sha256_file(p) for p in checkpoint_paths}}
    report = {"models": results, "test_images": len(samples), "excluded_images": len(images)-len(samples),
              "settings": cfg, "hardware": {"device": str(device), "platform": platform.platform(),
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "torch": torch.__version__, "ultralytics": ultralytics.__version__, "opencv": cv2.__version__}}
    (output / "models.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=SRC/"evaluation/configs/hackathon.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    main(args.config, args.out, args.device)
