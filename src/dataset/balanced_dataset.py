"""Shared preparation for balanced YOLO vehicle detection datasets."""

import argparse
import hashlib
import random
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from tqdm import tqdm

if __package__:
    from .check_dataset import DATASET_DIR, RAW, SPLITS, Sample, dataset_folders, scan_dataset
    from .prepare_dataset import CLASS_MAPPINGS as LEGACY_MAPPINGS, SPLIT_PRIORITY, remap_annotation
else:
    from check_dataset import DATASET_DIR, RAW, SPLITS, Sample, dataset_folders, scan_dataset
    from prepare_dataset import CLASS_MAPPINGS as LEGACY_MAPPINGS, SPLIT_PRIORITY, remap_annotation


MULTICLASS = ("other_vehicle", "ambulance", "police", "fire_truck")
BINARY = ("other_vehicle", "emergency_vehicle")
CLASS_MAPPINGS = {
    **LEGACY_MAPPINGS,
    "detection_cars": {
        "ambulance": "ambulance",
        "police": "police",
        "firetruck": "fire_truck",
    },
}


@dataclass
class Candidate:
    source: Path
    sample: Sample
    split: str
    mapping: dict[int, int]
    counts: tuple[int, ...]
    partial_labels: bool


def target_mapping(source, classes, names):
    ids = {name: index for index, name in enumerate(names)}
    mapping = {}
    for class_id, label in classes.items():
        name = CLASS_MAPPINGS[source].get(label.casefold())
        if name is not None:
            output_name = name if names == MULTICLASS or name == "other_vehicle" else "emergency_vehicle"
            mapping[class_id] = ids[output_name]
    return mapping


def collect_candidates(raw, names, allow_partial_labels):
    candidates = []
    skipped = Counter()
    for folder in dataset_folders(raw):
        if folder.name not in CLASS_MAPPINGS:
            print(f"{folder.name}: no class mapping; skipping source.", file=sys.stderr)
            continue
        classes, samples, _, issues = scan_dataset(folder)
        if issues:
            print(f"{folder.name}: {len(issues)} source issues. First issue: {issues[0]}", file=sys.stderr)
        if classes is None:
            skipped["invalid class metadata"] += len(samples)
            continue
        mapping = target_mapping(folder.name, classes, names)
        for sample in samples:
            if sample.errors or sample.fingerprint is None or len(sample.splits) != 1:
                skipped["invalid image, annotation or split"] += 1
                continue
            if any(class_id not in mapping for class_id, _ in sample.objects):
                skipped["unmapped annotation class"] += 1
                continue
            counts = Counter(mapping[class_id] for class_id, _ in sample.objects)
            split = sample.splits[0]
            # An emergency-only annotation set can leave ordinary vehicles labeled as background.
            partial = folder.name != "evdet" and not counts[0]
            if partial and (not allow_partial_labels or split != "train" or not counts):
                skipped["Roboflow image without explicit ordinary-vehicle annotations"] += 1
                continue
            candidates.append(Candidate(folder, sample, split, mapping,
                                        tuple(counts[index] for index in range(len(names))), partial))
    return candidates, skipped


def remove_duplicates(candidates):
    parents = list(range(len(candidates)))
    by_key = {}

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, item in enumerate(candidates):
        keys = [("pixels", item.sample.fingerprint)]
        original, marker, _ = item.sample.image.name.rpartition(".rf.")
        if item.source.name != "evdet" and marker and original:
            keys.append((item.source.name, original.casefold()))
        for key in keys:
            other = by_key.setdefault(key, index)
            parents[root(index)] = root(other)

    representatives = {}
    ordered = sorted(range(len(candidates)), key=lambda index: (
        SPLIT_PRIORITY[candidates[index].split],
        candidates[index].partial_labels,
        candidates[index].source.name != "evdet",
        -sum(candidates[index].counts),
    ))
    for index in ordered:
        representatives.setdefault(root(index), candidates[index])
    return list(representatives.values())


def totals(items, class_count):
    counts = [0] * class_count
    for item in items:
        for index, count in enumerate(item.counts):
            counts[index] += count
    return counts


def ensure_splits(candidates, class_count, generator):
    splits = {split: [item for item in candidates if item.split == split] for split in SPLITS}
    train = splits["train"]
    available = totals(train, class_count)
    holdout_size = max(1, len(train) // 10)
    for split in ("val", "test"):
        if splits[split]:
            continue
        order = list(train)
        generator.shuffle(order)
        moved = []
        for item in order:
            if item.partial_labels or len(train) - len(moved) <= 1:
                continue
            if any(count and count >= available[index] for index, count in enumerate(item.counts)):
                continue
            moved.append(item)
            available = [total - count for total, count in zip(available, item.counts)]
            if len(moved) == holdout_size:
                break
        if not moved:
            raise ValueError(f"Cannot create a {split} split while retaining annotated training examples of every class.")
        moved_ids = {id(item) for item in moved}
        train[:] = [item for item in train if id(item) not in moved_ids]
        splits[split] = moved
        print(f"Reserved {len(moved)} training images for the missing {split} split.")
    return splits


def balance_train(items, names, generator):
    before = totals(items, len(names))
    if missing := [name for name, count in zip(names, before) if count == 0]:
        raise ValueError(f"Training split is missing annotations for: {', '.join(missing)}.")
    if balanced := optimize_counts(items, before, generator):
        return balanced, before, totals(balanced, len(names))
    print("No close balance found by the integer optimizer. Using whole-image greedy selection.")
    target = min(before)
    count = [0] * len(names)
    selected = []
    accepted = set()

    def add(index, item):
        accepted.add(index)
        selected.append(item)
        for class_id, boxes in enumerate(item.counts):
            count[class_id] += boxes

    # Favor images rich in rare classes. Score whole images to keep every box on a retained image.
    order = list(enumerate(items))
    generator.shuffle(order)
    order.sort(key=lambda pair: sum(boxes / total for boxes, total in zip(pair[1].counts, before)), reverse=True)
    for index, item in order:
        improves = sum((total - target) ** 2 for total in count) > sum(
            (total + boxes - target) ** 2 for total, boxes in zip(count, item.counts)
        )
        if improves or not any(item.counts):
            add(index, item)

    # Mixed images can overshoot the target. Preserve coverage even in that case.
    for class_id in range(len(names)):
        if not count[class_id]:
            index, item = min(
                ((index, item) for index, item in order if index not in accepted and item.counts[class_id]),
                key=lambda pair: sum((total + boxes - target) ** 2 for total, boxes in zip(count, pair[1].counts)),
            )
            add(index, item)
    return selected, before, count


def optimize_counts(items, before, generator):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp

    groups = defaultdict(list)
    background = []
    for item in items:
        if any(item.counts):
            groups[item.counts].append(item)
        else:
            background.append(item)
    vectors = sorted(groups)
    boxes = np.asarray(vectors, dtype=float).T
    sizes = [len(groups[vector]) for vector in vectors]
    ones = np.ones(len(before))
    # Each integer variable is the number of images picked from one annotation-count group.
    # The final variable is the minimum target per class, which we maximize.
    bounds = Bounds([0] * len(vectors) + [1], [*sizes, min(before)])
    lower = LinearConstraint(np.column_stack((boxes, -ones)), 0, np.inf)
    for tolerance in (0, 0.05, 0.15, 0.30):
        upper = LinearConstraint(np.column_stack((boxes, -(1 + tolerance) * ones)), -np.inf, 0)
        result = milp(
            [0] * len(vectors) + [-1], integrality=np.ones(len(vectors) + 1),
            bounds=bounds, constraints=(lower, upper), options={"time_limit": 5},
        )
        if result.x is None:
            continue
        sizes_to_keep = np.rint(result.x[:-1]).astype(int)
        counts = boxes @ sizes_to_keep
        if min(counts) < 1 or max(counts) > (1 + tolerance) * min(counts) + 1e-6:
            continue
        selected = [
            item
            for vector, amount in zip(vectors, sizes_to_keep)
            for item in generator.sample(groups[vector], int(amount))
        ]
        return background + selected
    return []


def write_dataset(output, splits, names):
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=output.parent) as directory:
        staged = Path(directory) / "yolo"
        config = {split: f"images/{split}" for split in SPLITS}
        config["names"] = list(names)
        for split, items in splits.items():
            (staged / "images" / split).mkdir(parents=True)
            (staged / "labels" / split).mkdir(parents=True)
            for item in tqdm(items, desc=f"Writing {split}", unit="image"):
                relative = item.sample.image.relative_to(item.source).as_posix()
                digest = hashlib.sha256(f"{item.source.name}/{relative}".encode()).hexdigest()
                name = f"{item.source.name}_{digest}"
                suffix = item.sample.image.suffix.lower()
                shutil.copyfile(item.sample.image, staged / "images" / split / f"{name}{suffix}")
                (staged / "labels" / split / f"{name}.txt").write_text(
                    remap_annotation(item.sample.objects, item.mapping), encoding="utf-8"
                )
        (staged / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")
        staged.rename(output)


def main(strategy, names):
    parser = argparse.ArgumentParser(description=f"Prepare the balanced {strategy} YOLO detection dataset.")
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=DATASET_DIR / "processed" / strategy)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-partial-labels", action="store_true",
                        help="Allow emergency-only Roboflow images in train; ordinary vehicles may be unlabeled")
    args = parser.parse_args()
    output = args.output.resolve()
    try:
        if output.is_relative_to(args.raw.resolve()):
            raise ValueError("Save the prepared dataset outside the raw directory.")
        if args.output.is_symlink() or output.exists():
            raise FileExistsError(f"Output already exists: {args.output}. Choose a new --output path.")
        candidates, skipped = collect_candidates(args.raw, names, args.allow_partial_labels)
        unique = remove_duplicates(candidates)
        print(f"Removed {len(candidates) - len(unique)} duplicate or same-origin images.")
        for reason, count in skipped.items():
            print(f"Skipped {count} images: {reason}.")
        if not unique:
            raise ValueError("No eligible images. Download EVdet or Roboflow sources with ordinary-vehicle labels.")
        generator = random.Random(args.seed)
        splits = ensure_splits(unique, len(names), generator)
        before_images = len(splits["train"])
        splits["train"], before, after = balance_train(splits["train"], names, generator)
        print(f"Training images before/after balancing: {before_images}/{len(splits['train'])}")
        for index, name in enumerate(names):
            print(f"  {name}: {before[index]} -> {after[index]} annotations")
        for split in ("val", "test"):
            counts = dict(zip(names, totals(splits[split], len(names))))
            print(f"{split}: {len(splits[split])} images, {counts}")
        write_dataset(output, splits, names)
        print(f"Prepared dataset saved to {output}")
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"Dataset preparation failed: {error}", file=sys.stderr)
        return 1
    return 0
