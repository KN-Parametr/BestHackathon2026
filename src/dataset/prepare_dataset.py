"""Prepare the four-class YOLO dataset from downloaded sources."""

import argparse
import hashlib
import shutil
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from tqdm import tqdm

if __package__:
    from .check_dataset import DATASET_DIR, RAW, SPLITS, dataset_folders, scan_dataset
else:
    from check_dataset import DATASET_DIR, RAW, SPLITS, dataset_folders, scan_dataset


TARGET_CLASSES = ["ambulance", "police", "fire_truck", "other_vehicle"]
CLASS_MAPPINGS = {
    "evdet": {
        "emergency medical services": "ambulance",
        "police force": "police",
        "fire department": "fire_truck",
        "car": "other_vehicle",
        "motorcycle": "other_vehicle",
        "bus": "other_vehicle",
        "truck": "other_vehicle",
        "military vehicle": "other_vehicle",
        "rescue vehicle": "other_vehicle",  # Temporary mapping.
    },
    "shikha": {
        "ambulance": "ambulance",
        "police-car": "police",
        "fire-truck": "fire_truck",
        "normal-car": "other_vehicle",
    },
    "emergency_vehicles_idk": {
        "ambulance": "ambulance",
        "police": "police",
        "police_unit": "police",
        "fire_truck": "fire_truck",
        "car": "other_vehicle",
        # Siren_On has no equivalent among the target vehicle classes.
    },
}
SPLIT_PRIORITY = {"test": 0, "val": 1, "train": 2}


def class_mapping(dataset, classes):
    mapping = CLASS_MAPPINGS[dataset]
    return {
        class_id: TARGET_CLASSES.index(mapping[name.casefold()])
        for class_id, name in classes.items()
        if name.casefold() in mapping
    }


def remap_annotation(objects, mapping):
    return "".join(f"{mapping[class_id]} {' '.join(coordinates)}\n" for class_id, coordinates in objects)


def prepare(folders, output):
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}. Choose a new path with --output.")
    stats = Counter()
    skipped = Counter()
    candidates = []
    for folder in folders:
        classes, samples, _, issues = scan_dataset(folder)
        if folder.name not in CLASS_MAPPINGS:
            print(f"{folder.name}: no class mapping defined; skipping dataset.")
            stats["skipped_objects"] += sum(sample.annotation_rows for sample in samples)
            skipped["no dataset class mapping"] += len(samples)
            continue
        for issue in issues:
            print(f"{folder.name}: {issue}", file=sys.stderr)
        if classes is None:
            stats["skipped_objects"] += sum(sample.annotation_rows for sample in samples)
            skipped["unreadable class metadata"] += len(samples)
            continue
        mapping = class_mapping(folder.name, classes)
        unknown = classes.keys() - mapping.keys()
        if unknown:
            print(f"{folder.name}: unmapped classes: {', '.join(classes[key] for key in sorted(unknown))}. "
                  "Images containing these classes will be skipped.")
        for sample in samples:
            if sample.errors:
                skipped["invalid image, annotation, or split"] += 1
            elif any(class_id not in mapping for class_id, _ in sample.objects):
                skipped["unmapped class"] += 1
            else:
                candidates.append((folder, sample, mapping))
                continue
            stats["skipped_objects"] += sample.annotation_rows

    # Process evaluation splits first so duplicate images cannot enter training.
    candidates.sort(key=lambda item: SPLIT_PRIORITY[item[1].splits[0]])
    kept_splits = {}
    split_counts = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".prepare-", dir=output.parent) as directory:
        staged = Path(directory) / "yolo"
        for split in SPLITS:
            (staged / "images" / split).mkdir(parents=True)
            (staged / "labels" / split).mkdir(parents=True)
        for folder, sample, mapping in tqdm(candidates, desc="Preparing YOLO", unit="image"):
            split = sample.splits[0]
            kept_split = kept_splits.setdefault(sample.fingerprint, split)
            if kept_split != split:
                skipped["cross-split duplicate"] += 1
                stats["skipped_objects"] += sample.annotation_rows
                continue
            relative = sample.image.relative_to(folder).as_posix()
            name = hashlib.sha256(f"{folder.name}/{relative}".encode()).hexdigest()
            image_name = f"{folder.name}_{name}{sample.image.suffix.lower()}"
            shutil.copyfile(sample.image, staged / "images" / split / image_name)
            (staged / "labels" / split / f"{folder.name}_{name}.txt").write_text(
                remap_annotation(sample.objects, mapping), encoding="utf-8"
            )
            split_counts[split] += 1
            stats["processed_objects"] += len(sample.objects)

        print(f"Processed: {sum(split_counts.values())} images, {stats['processed_objects']} objects.")
        print(f"Skipped: {sum(skipped.values())} images, {stats['skipped_objects']} annotation rows.")
        for reason, count in sorted(skipped.items()):
            print(f"  {reason}: {count}")
        for split in SPLITS:
            print(f"  {split}: {split_counts[split]} images")
        if not split_counts:
            print("No valid images to write.", file=sys.stderr)
            return 1
        config = {"train": "images/train", "val": "images/val", "names": dict(enumerate(TARGET_CLASSES))}
        if split_counts["test"]:
            config["test"] = "images/test"
        if not split_counts["train"] or not split_counts["val"]:
            print("The output needs nonempty train and validation splits before training.", file=sys.stderr)
        (staged / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}.")
        staged.rename(output)

    print(f"Prepared dataset saved to {output}")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=DATASET_DIR / "processed" / "yolo")
    args = parser.parse_args()
    print("[1] Prepare EVdet dataset\n[2] Prepare all available datasets\n[0] Exit")
    try:
        while (choice := input("> ").strip()) not in {"0", "1", "2"}:
            print("Enter 1, 2, or 0.")
        if choice == "0":
            return 0
        if args.output.resolve().is_relative_to(args.raw.resolve()):
            raise ValueError("Save the prepared dataset outside the raw dataset directory.")
        folders = dataset_folders(args.raw)
        if choice == "1":
            folders = [folder for folder in folders if folder.name == "evdet"]
        if not folders:
            print("No matching downloaded datasets found.", file=sys.stderr)
            return 1
        return prepare(folders, args.output)
    except EOFError:
        return 0
    except (OSError, ValueError) as error:
        print(f"Dataset preparation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
