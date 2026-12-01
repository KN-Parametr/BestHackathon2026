"""Inspect raw YOLO datasets and write a JSON report."""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from PIL import Image, ImageOps
from tqdm import tqdm


DATASET_DIR = Path(__file__).resolve().parent
RAW = DATASET_DIR / "raw"
SPLITS = ("train", "val", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"


@dataclass
class Sample:
    image: Path
    label: Path
    splits: tuple[str, ...]
    fingerprint: str | None = None
    objects: list[tuple[int, tuple[str, ...]]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    annotation_rows: int = 0


def dataset_folders(raw):
    return sorted(path for path in raw.iterdir() if path.is_dir() and not path.name.startswith("."))


def read_text(path):
    data = path.read_bytes()
    if data.startswith(LFS_POINTER):
        raise ValueError("unresolved Git LFS pointer")
    return data.decode("utf-8-sig")


def read_class_names(config):
    metadata = yaml.safe_load(read_text(config))
    names = metadata.get("names") if isinstance(metadata, dict) else None
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict) or not names:
        raise ValueError("YAML must define a nonempty 'names' list or mapping")
    classes = {}
    for key, name in names.items():
        if not (type(key) is int and key >= 0 or isinstance(key, str) and key.isascii() and key.isdecimal()):
            raise ValueError(f"invalid class ID in YAML: {key!r}")
        class_id = int(key)
        if class_id in classes or not isinstance(name, str) or not name.strip():
            raise ValueError(f"invalid or duplicate class definition for ID {class_id}")
        classes[class_id] = name.strip()
    if "nc" in metadata and metadata["nc"] != len(classes):
        raise ValueError("YAML 'nc' differs from the number of class definitions")
    return classes


def parse_annotation(line, classes):
    fields = line.split()
    if len(fields) != 5:
        raise ValueError("expected class ID and four bounding-box coordinates")
    class_token, *coordinates = fields
    if not (class_token.isascii() and class_token.isdecimal()):
        raise ValueError("class ID must be a nonnegative integer")
    class_id = int(class_token)
    if classes is not None and class_id not in classes:
        raise ValueError(f"class ID {class_id} is absent from YAML")

    try:
        x, y, width, height = (float(value) for value in coordinates)
    except ValueError:
        raise ValueError("bounding-box coordinates must be numbers") from None
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in (x, y, width, height)):
        raise ValueError("bounding-box coordinates must be finite and normalized to [0, 1]")
    if width == 0 or height == 0:
        raise ValueError("bounding-box width and height must be positive")
    # Allow small rounding differences in normalized boxes touching an image edge.
    tolerance = 1e-6
    if min(x - width / 2, y - height / 2) < -tolerance or max(x + width / 2, y + height / 2) > 1 + tolerance:
        raise ValueError("bounding box extends outside the image")
    return class_id, tuple(coordinates)


def image_fingerprint(path):
    with path.open("rb") as stream:
        if stream.read(len(LFS_POINTER)) == LFS_POINTER:
            raise ValueError("unresolved Git LFS pointer")
        stream.seek(0)
        with Image.open(stream) as image:
            image.verify()
    with Image.open(path) as image:
        pixels = ImageOps.exif_transpose(image).convert("RGB")
        digest = hashlib.sha256(f"{pixels.width}x{pixels.height}:".encode())
        digest.update(pixels.tobytes())
        return digest.hexdigest()


def inspect_annotation(path, classes):
    try:
        annotation = read_text(path)
    except FileNotFoundError:
        return [], 0, ["Annotation: missing file"]
    except (OSError, ValueError) as error:
        return [], 0, [f"Annotation: {error}"]
    objects = []
    errors = []
    row_count = 0
    for number, line in enumerate(annotation.splitlines(), start=1):
        if not line.strip():
            continue
        row_count += 1
        try:
            objects.append(parse_annotation(line, classes))
        except ValueError as error:
            errors.append(f"Annotation line {number}: {error}")
    return objects, row_count, errors


def inspect_sample(sample, classes):
    try:
        sample.fingerprint = image_fingerprint(sample.image)
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
        sample.errors.append(f"Image: {error}")
    sample.objects, sample.annotation_rows, errors = inspect_annotation(sample.label, classes)
    sample.errors.extend(errors)


def scan_dataset(folder):
    evdet = folder.name == "evdet" or (folder / "Dataset.yaml").is_file()
    config = folder / ("Dataset.yaml" if evdet else "data.yaml")
    issues = []
    try:
        classes = read_class_names(config)
    except (OSError, ValueError, yaml.YAMLError) as error:
        classes = None
        issues.append(f"{config.name}: {error}")

    samples = []
    labels = set()
    if evdet:
        images_dir = folder / "images"
        images = image_paths(images_dir)
        index = {image.relative_to(folder).as_posix(): image for image in images}
        memberships = defaultdict(set)
        for split in SPLITS:
            split_file = folder / f"autosplit_{split}.txt"
            try:
                lines = read_text(split_file).splitlines()
            except (OSError, ValueError) as error:
                issues.append(f"{split_file.name}: {error}")
                continue
            for number, line in enumerate(lines, start=1):
                if not line.strip():
                    continue
                key = Path(line.strip()).as_posix()
                image = index.get(key)
                if image is None:
                    issues.append(f"{split_file.name}:{number}: image not found: {line.strip()}")
                elif split in memberships[image]:
                    issues.append(f"{split_file.name}:{number}: repeated image: {line.strip()}")
                else:
                    memberships[image].add(split)
        labels.update(label_paths(folder / "labels"))
        for image in images:
            splits = tuple(split for split in SPLITS if split in memberships[image])
            label = (folder / "labels" / image.relative_to(images_dir)).with_suffix(".txt")
            sample = Sample(image, label, splits)
            if len(splits) != 1:
                sample.errors.append("Split: assigned to multiple splits" if splits else "Split: unassigned image")
            samples.append(sample)
    else:
        for directory in ("train", "valid", "val", "validation", "test"):
            split = "val" if directory in {"valid", "validation"} else directory
            images_dir = folder / directory / "images"
            labels_dir = folder / directory / "labels"
            labels.update(label_paths(labels_dir))
            for image in image_paths(images_dir):
                label = (labels_dir / image.relative_to(images_dir)).with_suffix(".txt")
                samples.append(Sample(image, label, (split,)))

    if not samples:
        issues.append("No images found.")
    for sample in tqdm(samples, desc=f"Checking {folder.name}", unit="image"):
        inspect_sample(sample, classes)
    orphan_labels = labels - {sample.label for sample in samples}
    for path in sorted(orphan_labels):
        _, _, errors = inspect_annotation(path, classes)
        relative = path.relative_to(folder)
        issues.append(f"Annotation without image: {relative}")
        issues.extend(f"{relative}: {error}" for error in errors)
    return classes, samples, labels, issues


def image_paths(folder):
    return sorted(path for path in folder.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def label_paths(folder):
    return {path for path in folder.rglob("*.txt") if path.is_file()}


def build_report(raw):
    report = {"datasets": {}, "cross_split_duplicates": []}
    fingerprints = defaultdict(list)
    for folder in dataset_folders(raw):
        classes, samples, labels, issues = scan_dataset(folder)
        counts = Counter(class_id for sample in samples for class_id, _ in sample.objects)
        splits = {}
        for split in (*SPLITS, "unassigned"):
            members = [sample for sample in samples if split in (sample.splits or ("unassigned",))]
            splits[split] = {
                "images": len(members),
                "annotations": len({sample.label for sample in members} & labels),
            }
        invalid = []
        for sample in samples:
            image = str(sample.image.relative_to(folder))
            if sample.errors:
                invalid.append({
                    "image": image,
                    "annotation": str(sample.label.relative_to(folder)),
                    "errors": sample.errors,
                })
            if sample.fingerprint and sample.splits:
                fingerprints[sample.fingerprint].append({
                    "dataset": folder.name, "image": image, "splits": sample.splits,
                })
        report["datasets"][folder.name] = {
            "images": len(samples),
            "readable_images": sum(sample.fingerprint is not None for sample in samples),
            "annotation_files": len(labels),
            "splits": splits,
            "objects_by_class": {
                class_id: {"name": (classes or {}).get(class_id), "objects": counts[class_id]}
                for class_id in sorted(counts.keys() | (classes or {}).keys())
            },
            "issues": issues,
            "invalid_samples": invalid,
        }
    for fingerprint, matches in fingerprints.items():
        if len({split for match in matches for split in match["splits"]}) > 1:
            report["cross_split_duplicates"].append({"pixel_sha256": fingerprint, "images": matches})
    return report


def print_summary(report):
    for name, result in report["datasets"].items():
        print(f"\n{name}: {result['images']} images ({result['readable_images']} readable), "
              f"{result['annotation_files']} annotation files")
        for split, counts in result["splits"].items():
            print(f"  {split}: {counts['images']} images, {counts['annotations']} annotations")
        for class_id, details in result["objects_by_class"].items():
            print(f"  Class {class_id} ({details['name'] or 'unknown'}): {details['objects']} objects")
        print(f"  Issues: {len(result['issues'])} dataset issues, {len(result['invalid_samples'])} affected images")
    print(f"\nCross-split duplicate groups: {len(report['cross_split_duplicates'])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--report", type=Path, default=DATASET_DIR / "processed" / "dataset_report.json")
    args = parser.parse_args()
    try:
        if args.report.resolve().is_relative_to(args.raw.resolve()):
            raise ValueError("Save the report outside the raw dataset directory.")
        report = build_report(args.raw)
        print_summary(report)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
        print(f"Report saved to {args.report}")
    except (OSError, ValueError) as error:
        print(f"Dataset check failed: {error}", file=sys.stderr)
        return 1
    if not report["datasets"]:
        print("No downloaded datasets found.", file=sys.stderr)
        return 1
    return int(bool(report["cross_split_duplicates"]) or any(
        result["issues"] or result["invalid_samples"] for result in report["datasets"].values()
    ))


if __name__ == "__main__":
    sys.exit(main())
