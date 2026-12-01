"""Prepare image-classification datasets from YOLO vehicle annotations."""

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageOps
from tqdm import tqdm


SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dataset.check_dataset import IMAGE_EXTENSIONS, SPLITS, parse_annotation, read_class_names, read_text
from detection.roi import Box, extract_roi, yolo_to_xyxy


PROCESSED = SRC / "dataset" / "processed"
VEHICLES = ("ambulance", "police", "firetruck", "other_vehicle")
EMERGENCY = VEHICLES[:3]
VARIANTS = {"multiclass": VEHICLES, "binary": ("emergency", "other_vehicle")}
SKIPPED_BOXES = (
    "invalid_boxes", "boxes_below_minimum_size", "boxes_on_duplicate_images",
    "boxes_on_unreadable_images", "duplicate_boxes_across_splits",
)


@dataclass(frozen=True)
class Crop:
    image: Path
    split: str
    line: int
    vehicle: str
    box: Box
    width: int
    height: int


def load_source(config: Path) -> tuple[Path, dict[int, str], dict[str, list[Path]]]:
    metadata = yaml.safe_load(read_text(config))
    names = {
        index: "firetruck" if name.casefold() == "fire_truck" else name.casefold()
        for index, name in read_class_names(config).items()
    }
    if set(names.values()) != set(VEHICLES) or len(names) != len(VEHICLES):
        raise ValueError("Use a four-class YOLO dataset with individual ambulance, police, "
                         "firetruck and other_vehicle labels. Binary YOLO labels have no subtype information.")
    root = (config.parent / (metadata.get("path") or ".")).resolve()
    splits = {}
    for split in SPLITS:
        folders = metadata.get(split) or []
        if isinstance(folders, str):
            folders = [folders]
        if not isinstance(folders, list) or not all(isinstance(value, str) for value in folders):
            raise ValueError(f"Expected image directories for the {split} split.")
        paths = set()
        for value in folders:
            folder = (root / value).resolve()
            if not folder.is_dir() or not folder.is_relative_to(root) or "images" not in folder.relative_to(root).parts:
                raise ValueError(f"Expected a YOLO images directory under {root}: {folder}")
            paths.update(path for path in folder.rglob("*")
                         if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
        splits[split] = sorted(paths)
    if not splits["train"]:
        raise ValueError("No training images found in the YOLO configuration.")
    return root, names, splits


def label_path(image: Path) -> Path:
    parts = list(image.parts)
    index = max(index for index, part in enumerate(parts[:-1]) if part == "images")
    parts[index] = "labels"
    return Path(*parts).with_suffix(".txt")


def read_pixels(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))


def pixel_hash(pixels: np.ndarray) -> bytes:
    digest = hashlib.sha256(f"{pixels.shape}:".encode())
    digest.update(pixels if pixels.flags.c_contiguous else pixels.tobytes())
    return digest.digest()


def collect_crops(
    splits: dict[str, list[Path]], names: dict[int, str], min_size: int, margin: float,
) -> tuple[list[Crop], Counter[str]]:
    records = []
    skipped: Counter[str] = Counter(dict.fromkeys((*SKIPPED_BOXES, "unreadable_images",
                                                   "duplicate_images", "missing_or_unreadable_label_files"), 0))
    seen_images = set()
    crop_splits: dict[bytes, str] = {}
    # Evaluation splits take priority when identical source images or crops span splits.
    for split in reversed(SPLITS):
        for image in tqdm(splits[split], desc=f"Scanning {split}", unit="image"):
            try:
                labels = read_text(label_path(image)).splitlines()
            except (OSError, ValueError):
                skipped["missing_or_unreadable_label_files"] += 1
                continue
            try:
                pixels = read_pixels(image)
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                skipped["unreadable_images"] += 1
                skipped["boxes_on_unreadable_images"] += sum(bool(line.strip()) for line in labels)
                continue
            fingerprint = pixel_hash(pixels)
            if fingerprint in seen_images:
                skipped["duplicate_images"] += 1
                skipped["boxes_on_duplicate_images"] += sum(bool(line.strip()) for line in labels)
                continue
            seen_images.add(fingerprint)

            height, width = pixels.shape[:2]
            for number, line in enumerate(labels, start=1):
                if not line.strip():
                    continue
                try:
                    class_id, coordinates = parse_annotation(line, names)
                    box = yolo_to_xyxy(tuple(map(float, coordinates)), width, height)
                    roi = extract_roi(pixels, box, margin=margin)
                except ValueError:
                    skipped["invalid_boxes"] += 1
                    continue
                roi_height, roi_width = roi.shape[:2]
                if min(roi.shape[:2]) < min_size:
                    skipped["boxes_below_minimum_size"] += 1
                    continue
                if crop_splits.setdefault(pixel_hash(roi), split) != split:
                    skipped["duplicate_boxes_across_splits"] += 1
                    continue
                records.append(Crop(image, split, number, names[class_id], box, roi_width, roi_height))
    return records, skipped


def output_class(vehicle: str, variant: str) -> str:
    return "emergency" if variant == "binary" and vehicle in EMERGENCY else vehicle


def select_records(records: list[Crop], variant: str, undersample: bool, seed: int) -> list[Crop]:
    training = defaultdict(list)
    for record in records:
        if record.split == "train":
            training[record.vehicle].append(record)
    if missing := [name for name in VEHICLES if not training[name]]:
        raise ValueError(f"No valid training crops for: {', '.join(missing)}. "
                         "Check the YOLO labels or lower --min-size.")
    if not undersample:
        return records

    generator = random.Random(seed)
    generator_groups = [training[name] for name in VEHICLES]
    if variant == "multiclass":
        target = min(map(len, generator_groups))
        selected = [record for group in generator_groups for record in generator.sample(group, target)]
    else:
        emergency_groups = [training[name] for name in EMERGENCY]
        target = min(len(training["other_vehicle"]), sum(map(len, emergency_groups)))
        if target < len(EMERGENCY):
            raise ValueError("Binary undersampling needs at least three ordinary-vehicle crops to retain every emergency subtype.")
        quotas = [0] * len(EMERGENCY)
        remaining = target
        while remaining:
            for index, group in enumerate(emergency_groups):
                if remaining and quotas[index] < len(group):
                    quotas[index] += 1
                    remaining -= 1
        selected = generator.sample(training["other_vehicle"], target)
        for group, quota in zip(emergency_groups, quotas):
            selected.extend(generator.sample(group, quota))
    return [record for record in records if record.split != "train"] + selected


def size_summary(values: list[int]) -> dict[str, float] | None:
    if not values:
        return None
    return {"min": min(values), "max": max(values), "mean": round(statistics.mean(values), 2),
            "median": statistics.median(values)}


def summarize(records: list[Crop], variant: str) -> dict[str, Any]:
    groups = defaultdict(list)
    for record in records:
        groups[record.split, output_class(record.vehicle, variant)].append(record)
    summary = {}
    for split in SPLITS:
        summary[split] = {}
        for name in VARIANTS[variant]:
            group = groups[split, name]
            summary[split][name] = {
                "count": len(group),
                "width_px": size_summary([crop.width for crop in group]),
                "height_px": size_summary([crop.height for crop in group]),
                "source_classes": dict(Counter(crop.vehicle for crop in group)),
            }
    return summary


def save_preview(folder: Path, classes: tuple[str, ...], examples: int, seed: int) -> None:
    tile_width, tile_height = 160, 122
    sheet = Image.new("RGB", (max(460, examples * tile_width), len(classes) * tile_height), "#eeeeee")
    draw = ImageDraw.Draw(sheet)
    generator = random.Random(seed)
    for row, name in enumerate(classes):
        candidates = sorted((folder / "train" / name).glob("*.png"))
        samples = generator.sample(candidates, min(examples, len(candidates)))
        draw.text((8, row * tile_height + 5), name, fill="black")
        for column, path in enumerate(samples):
            with Image.open(path) as image:
                thumbnail = ImageOps.contain(image, (tile_width - 12, tile_height - 25))
                sheet.paste(thumbnail, (column * tile_width + 6, row * tile_height + 21))
    sheet.save(folder / "preview.png")


def write_variant(
    folder: Path, variant: str, records: list[Crop], original: list[Crop],
    skipped: Counter[str], args: argparse.Namespace, source_root: Path,
) -> None:
    for split in SPLITS:
        for name in VARIANTS[variant]:
            (folder / split / name).mkdir(parents=True)
    by_image = defaultdict(list)
    for record in records:
        by_image[record.image].append(record)
    for image, crops in tqdm(by_image.items(), desc=f"Writing {variant}", unit="image"):
        pixels = read_pixels(image)
        image_id = hashlib.sha256(image.relative_to(source_root).as_posix().encode()).hexdigest()
        for record in crops:
            crop = extract_roi(pixels, record.box, margin=args.margin)
            name = output_class(record.vehicle, variant)
            Image.fromarray(crop).save(folder / record.split / name / f"{image_id}_{record.line}.png")

    summary = summarize(records, variant)
    report = {
        "source_yaml": str(args.data),
        "variant": variant,
        "seed": args.seed,
        "margin_px": args.margin,
        "minimum_side_px": args.min_size,
        "undersampled": args.undersample,
        "train_before": dict(Counter(output_class(crop.vehicle, variant) for crop in original if crop.split == "train")),
        "splits": summary,
        "skipped": dict(skipped),
        "skipped_box_total": sum(skipped[reason] for reason in SKIPPED_BOXES),
        "training_crops_removed_by_undersampling": len(original) - len(records),
    }
    (folder / "stats.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    save_preview(folder, VARIANTS[variant], args.examples, args.seed)
    print(f"{variant}:")
    for split, classes in summary.items():
        print(f"  {split}: " + ", ".join(f"{name}={detail['count']}" for name, detail in classes.items()))
    if variant == "binary":
        print(f"  train emergency subtypes: {summary['train']['emergency']['source_classes']}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROCESSED / "yolo" / "data.yaml")
    parser.add_argument("--output", type=Path, default=PROCESSED, help="Parent directory for cnn_multiclass and cnn_binary")
    parser.add_argument("--variant", choices=("both", *VARIANTS), default="both")
    parser.add_argument("--min-size", type=int, default=16, help="Minimum width and height in pixels after clipping")
    parser.add_argument("--margin", type=float, default=0, help="Padding in source-image pixels before clipping")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--undersample", action="store_true", help="Balance class counts in the training split only")
    parser.add_argument("--examples", type=int, default=6, help="Preview images per class")
    args = parser.parse_args()
    args.data = args.data.resolve()
    variants = tuple(VARIANTS) if args.variant == "both" else (args.variant,)
    output = args.output.resolve()
    try:
        if args.min_size < 1 or args.examples < 1 or not math.isfinite(args.margin) or args.margin < 0:
            raise ValueError("--min-size and --examples must be positive, and --margin must be finite and nonnegative.")
        source_root, names, splits = load_source(args.data)
        for variant in variants:
            target = output / f"cnn_{variant}"
            if (target.exists() or target.is_symlink() or args.data.is_relative_to(target)
                    or target.is_relative_to(source_root) or source_root.is_relative_to(target)):
                raise FileExistsError(f"Output already exists or overlaps the YOLO dataset: {target}")
        records, skipped = collect_crops(splits, names, args.min_size, args.margin)
        selections = {variant: select_records(records, variant, args.undersample, args.seed) for variant in variants}
        output.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".cnn-", dir=output) as temp:
            for variant, selected in selections.items():
                write_variant(Path(temp) / f"cnn_{variant}", variant, selected, records, skipped, args, source_root)
            for variant in variants:
                (Path(temp) / f"cnn_{variant}").rename(output / f"cnn_{variant}")
        print(f"Skipped input: {dict(skipped)}")
        print(f"Saved datasets, size statistics and previews under {output}.")
        return 0
    except (OSError, ValueError, yaml.YAMLError) as error:
        print(f"CNN dataset preparation failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
