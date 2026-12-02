"""Build an isolated dataset, fine-tune, and compare on held-out data."""

from collections import Counter
import json
from pathlib import Path
import random
import shutil

import cv2
import yaml
from ultralytics import YOLO

from dataset.check_dataset import image_paths, parse_annotation, read_class_names, read_text
from dataset.prepare_cnn_dataset import label_path
from detection.cnn_verifier import binary_metrics, sha256_file
from detection.roi import yolo_to_xyxy
from evaluation.evaluate_yolo_cnn import intersection_over_union as iou
from .mine import NAMES, boxes, write_case
from .ordinary_pool import extra_ordinary_images
from .videos import audited_rates, readable_video, video_comparison


def checked_labels(path):
    rows = [parse_annotation(line, NAMES) for line in read_text(path).splitlines() if line.strip()]
    return [(label, tuple(map(float, box))) for label, box in rows]


def prepare(src, run, cfg, save):
    target = run / "dataset"
    if (target / "summary.json").is_file():
        return
    original = src / cfg["dataset"]
    settings = yaml.safe_load(original.read_text())
    if read_class_names(original) != NAMES:
        raise ValueError(f"Unexpected dataset classes: {original}")
    root = original.parent / (settings.get("path") or ".")
    partial = target.with_name("dataset.partial")
    if partial.exists():
        shutil.rmtree(partial)
    hashes, fingerprints = set(), []
    report = {}
    for split in ("test", "val", "train"):
        counts = Counter()
        images = partial / "images" / split
        labels = partial / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for image in sorted(image_paths(root / settings[split])):
            digest = sha256_file(image)
            if digest in hashes:
                counts["duplicates"] += 1
                continue
            label = label_path(image)
            rows = checked_labels(label)
            stem = "base-" + digest
            shutil.copyfile(image, images / (stem + image.suffix.lower()))
            shutil.copyfile(label, labels / (stem + ".txt"))
            hashes.add(digest)
            counts["original_images"] += 1
            counts.update(NAMES[cls] for cls, _ in rows)
        report[split] = dict(counts)

    candidates = []
    for metadata in sorted((run / "mined").glob("*/accepted/*.json")):
        case = json.loads(metadata.read_text())
        if case["source"]["split"] == "train":
            candidates.append((metadata, case))
    reviewed = run / "review.json"
    if reviewed.is_file():
        folder = run / "reviewed"
        folder.mkdir(exist_ok=True)
        for item in json.loads(reviewed.read_text()):
            meta = run / "mined" / item["source"] / "review" / (item["id"] + ".json")
            case = json.loads(meta.read_text())
            if (case["source"]["split"] != "train" or case["fingerprint"] != item["fingerprint"]
                    or len(case["proposals"]) != len(item["labels"])
                    or any(label not in (0, 1, None) for label in item["labels"])):
                raise ValueError(f"Invalid visual review: {meta}")
            proposals = [dict(proposal, label=label) for proposal, label in zip(case["proposals"], item["labels"])
                         if label is not None]
            if not any(row["original_class"] == 1 and row["label"] == 0 for row in proposals):
                raise ValueError(f"No corrected emergency prediction in {meta}")
            image = cv2.imread(str(meta.with_suffix(".jpg")))
            if image is None:
                raise ValueError(f"Unreadable image: {meta}")
            case.update(accepted=True, reviewed=True, proposals=proposals)
            write_case(folder, item["id"], image, proposals, case)
            # Keep the original mined pixels for the training image.
            shutil.copyfile(meta.with_suffix(".jpg"), folder / (item["id"] + ".jpg"))
            candidates.append((folder / (item["id"] + ".json"), case))
    random.Random(cfg["seed"]).shuffle(candidates)
    added = Counter()
    limit = max(1, int(report["train"]["original_images"] * cfg.get("max_new_fraction", .15)))
    for meta, case in candidates:
        if added["images"] >= limit:
            break
        image, label = meta.with_suffix(".jpg"), meta.with_suffix(".txt")
        digest, fp = sha256_file(image), int(case["fingerprint"], 16)
        if digest in hashes or any((fp ^ old).bit_count() <= 4 for old in fingerprints):
            continue
        rows = checked_labels(label)
        if not rows or not any(cls == 0 for cls, _ in rows):
            raise ValueError(f"Invalid hard-negative annotations: {label}")
        shutil.copyfile(image, partial / "images/train" / image.name)
        shutil.copyfile(label, partial / "labels/train" / label.name)
        hashes.add(digest)
        fingerprints.append(fp)
        added["images"] += 1
        added["visually_reviewed" if case.get("reviewed") else "automatic"] += 1
        added.update(NAMES[cls] for cls, _ in rows)
    pool_added = Counter()
    if pool := cfg.get("ordinary_pool"):
        target_count = round(report["train"]["emergency_vehicle"] * pool["ordinary_ratio"])
        extra_count = max(0, target_count - report["train"]["other_vehicle"] - added["other_vehicle"])
        screeners = [YOLO(str(src / checkpoint)) for checkpoint in (cfg["baseline"], *pool["screen_weights"])]
        if any(model.names != NAMES for model in screeners):
            raise ValueError("Ordinary pool screening requires binary checkpoints.")
        rejected = 0

        def suspicious(frame):
            nonlocal rejected
            found = any(boxes(model, frame, cfg, pool["screen_confidence"], {NAMES[1]}) for model in screeners)
            rejected += found
            return found

        for image, digest, rows in extra_ordinary_images(
            src / pool["dataset"], hashes, extra_count, cfg["seed"], suspicious
        ):
            stem = "pool-" + digest
            shutil.copyfile(image, partial / "images/train" / (stem + image.suffix.lower()))
            (partial / "labels/train" / (stem + ".txt")).write_text("\n".join(rows) + "\n")
            pool_added.update(images=1, other_vehicle=len(rows))
        if not pool_added:
            raise ValueError("No unused ordinary-only images were found in the training pool.")
        if pool_added["other_vehicle"] < extra_count:
            print(f"Ordinary pool supplied {pool_added['other_vehicle']} of {extra_count} requested boxes.", flush=True)
        pool_added["rejected_by_screening"] = rejected
    if not (added or pool_added):
        raise ValueError("No verified training hard negatives. Inspect annotation_quality.json and review cases.")
    data = {"path": str(target), "train": "images/train", "val": "images/val", "test": "images/test", "names": NAMES}
    (partial / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    summary = {**report, "hard_negatives": dict(added), "ordinary_pool": dict(pool_added)}
    save(partial / "summary.json", summary)
    partial.rename(target)
    print(json.dumps(summary, indent=2), flush=True)


def train(src, run, cfg, resume):
    checkpoint = run / "training/weights/last.pt"
    complete = run / "training-complete.txt"
    if complete.exists():
        return
    data = run / "dataset/data.yaml"
    if not data.is_file():
        raise FileNotFoundError(data)
    training = run / "training"
    if training.exists() and not resume:
        raise ValueError("Training output exists. Use --resume or choose a new run.")
    if resume and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    model = YOLO(str(checkpoint if resume else src / cfg["baseline"]))
    if model.names != NAMES:
        raise ValueError(f"Unexpected checkpoint classes: {model.names}")
    if resume:
        model.train(resume=True, device=cfg["device"])
    else:
        model.train(data=str(data), device=cfg["device"], seed=cfg["seed"], deterministic=True,
                    project=str(run), name="training", exist_ok=False, **cfg["train"])
    if not (training / "weights/best.pt").is_file():
        raise RuntimeError("Training produced no best checkpoint")
    complete.write_text("Training finished\n")


def match_frame(predictions, truth, threshold, matrix):
    remaining = set(range(len(truth)))
    for coordinates, label, _ in sorted(predictions, key=lambda row: -row[2]):
        overlap, index = max(((iou(coordinates, truth[i][0]), i) for i in remaining), default=(0., -1))
        if overlap >= threshold:
            remaining.remove(index)
            matrix[truth[index][1]][label] += 1
        else:
            matrix[2][label] += 1
    for index in remaining:
        matrix[truth[index][1]][2] += 1


def fixed_threshold(model, paths, cfg):
    matrix = [[0] * 3 for _ in range(3)]
    imgsz, batch = (cfg["train"][key] for key in ("imgsz", "batch"))
    for start in range(0, len(paths), batch):
        sources = paths[start:start+batch]
        results = model.predict([str(p) for p in sources], conf=cfg["validation_confidence"], imgsz=imgsz,
                                device=cfg["device"], stream=True, verbose=False)
        for image, result in zip(sources, results, strict=True):
            height, width = result.orig_shape
            truth = [(yolo_to_xyxy(box, width, height), cls) for cls, box in checked_labels(label_path(image))]
            predictions = [(row[:4], int(row[5]), row[4]) for row in result.boxes.data.cpu().tolist()]
            match_frame(predictions, truth, .50, matrix)
    tp = matrix[1][1]
    fp = matrix[0][1] + matrix[2][1]
    fn = matrix[1][0] + matrix[1][2]
    ordinary = sum(matrix[0])
    return {**binary_metrics(tp, fp, fn), "ordinary_vehicle_false_positive_rate":
            matrix[0][1] / ordinary if ordinary else None,
            "matrix_rows_truth_cols_prediction": matrix, "matrix_order": [*NAMES.values(), "background"]}


def evaluate(src, run, cfg, sources, data_dir, save):
    data = run / "dataset/data.yaml"
    project = run / "evaluation"
    project.mkdir(exist_ok=True)
    results = {}
    models = {}
    checkpoints = {}
    checkpoints_to_compare = {"baseline": src / cfg["baseline"], "fine-tuned": run / "training/weights/best.pt"}
    checkpoints_to_compare.update({name: src / path for name, path in cfg.get("comparison_weights", {}).items()})
    for name, path in checkpoints_to_compare.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = sha256_file(path)
        checkpoints[name] = {"path": str(path), "sha256": digest}
        models[name] = YOLO(str(path))
    for source in sources:
        if source["split"] != "test":
            continue
        video = data_dir / source["local"] if "local" in source else run / "media" / source["file"]
        output = project / f"{source['id']}.mp4"
        if video.is_file() and not readable_video(output):
            print(f"Comparing {source['id']}", flush=True)
            video_comparison(models, video, output, cfg)

    for name, model in models.items():
        digest = checkpoints[name]["sha256"]
        report = project / f"{name}.json"
        if report.is_file():
            cached = json.loads(report.read_text())
            if cached["checkpoint_sha256"] != digest:
                raise ValueError(f"Checkpoint changed for {name}. Choose a new run.")
            results[name] = cached["splits"]
            continue
        scores = {}
        for split in ("val", "test"):
            metrics = model.val(data=str(data), split=split, conf=.001, imgsz=cfg["train"]["imgsz"],
                                batch=cfg["train"]["batch"], device=cfg["device"], plots=True,
                                project=str(project), name=f"{name}-{split}", exist_ok=True)
            fixed = fixed_threshold(model, sorted(image_paths(data.parent / "images" / split)), cfg)
            scores[split] = {**fixed, "mAP50": float(metrics.box.map50), "mAP50-95": float(metrics.box.map)}
        results[name] = scores
        save(report, {"checkpoint_sha256": digest, "splits": scores})
    def passes(split):
        baseline, tuned = (results[name][split] for name in ("baseline", "fine-tuned"))
        return tuned["fp"] < baseline["fp"] and tuned["recall"] >= baseline["recall"] - cfg["max_recall_drop"]

    save(run / "report.json", dict(
        models=results, confidence=cfg["validation_confidence"], match_iou=.50,
        passed_validation=passes("val"), passed_test=passes("test"),
        checkpoints=checkpoints,
        video_false_alarms=audited_rates(project, sources, run / "video_audit.json"),
    ))
