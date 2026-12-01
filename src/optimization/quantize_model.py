"""Calibrate trained YOLO models with Intel NNCF and export INT8 OpenVINO IR."""

import argparse
import random
import shutil
import sys
from pathlib import Path

import yaml

if __package__:
    from .export_openvino import (
        SRC, add_export_arguments, class_names, cli, run_exports, select_experiments, validate_shape,
    )
else:
    from export_openvino import (
        SRC, add_export_arguments, class_names, cli, run_exports, select_experiments, validate_shape,
    )


DATA = SRC / "dataset" / "processed" / "yolo" / "data.yaml"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def select_calibration_images(data, count, seed):
    metadata = yaml.safe_load(data.read_text(encoding="utf-8"))
    names = class_names(metadata["names"])
    root = (data.parent / (metadata.get("path") or ".")).resolve()
    train = (root / "images" / "train").resolve()
    configured_train = (root / metadata["train"]).resolve()
    if configured_train != train or train != root / "images" / "train":
        raise ValueError("Calibration requires the prepared EVdet images/train directory.")
    for split in ("val", "test"):
        if metadata.get(split):
            split_dir = (root / metadata[split]).resolve()
            if split_dir.is_relative_to(train) or train.is_relative_to(split_dir):
                raise ValueError(f"The configured {split} split overlaps the training directory.")
    labels = train.parent.parent / "labels" / "train"
    candidates = []
    for image in sorted(train.rglob("evdet_*")):
        if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if not image.resolve().is_relative_to(train):
            continue
        label = (labels / image.relative_to(train)).with_suffix(".txt")
        if label.is_file() and label.resolve().is_relative_to(labels):
            candidates.append((image, label))
    if not candidates:
        raise ValueError(f"No prepared EVdet training image/label pairs found in {train}.")
    selected = random.Random(seed).sample(candidates, min(count, len(candidates)))
    return root, names, sorted(selected)


def stage_calibration(data, workspace, count, seed):
    root, names, selected = select_calibration_images(data, count, seed)
    if len(selected) < count:
        print(f"Requested {count} calibration images; using all {len(selected)} available EVdet pairs.")
    else:
        print(f"Using {len(selected)} EVdet train images for calibration (seed {seed}).", flush=True)

    staged = workspace / "calibration"
    for image, label in selected:
        # Keep the loader's cache and any image repairs isolated from the prepared dataset.
        for source in (image, label):
            destination = staged / source.relative_to(root)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
    config = staged / "data.yaml"
    # Older exporters read val by default. Both keys refer to the training-only sample.
    metadata = {"train": "images/train", "val": "images/train", "names": names}
    config.write_text(yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8")
    details = {
        "dataset_yaml": str(data),
        "split": "train",
        "seed": seed,
        "requested_images": count,
        "images": [image.relative_to(root).as_posix() for image, _ in selected],
    }
    return config, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_export_arguments(parser)
    parser.add_argument("--data", type=Path, default=DATA, help="Prepared EVdet data.yaml")
    parser.add_argument("--calibration-images", type=int, default=500, help="Number of EVdet training images (default: 500)")
    parser.add_argument("--seed", type=int, default=42, help="Calibration sampling seed (default: 42)")
    args = parser.parse_args()
    validate_shape(args.imgsz, 1)
    if args.calibration_images < 1:
        raise ValueError("--calibration-images must be positive.")
    experiments = select_experiments()
    if not experiments:
        return 0
    data = args.data.resolve()
    try:
        import nncf  # noqa: F401
    except ImportError as error:
        raise ImportError("Intel NNCF is required. Rebuild the trainer image.") from error

    def calibrate(workspace):
        return stage_calibration(data, workspace, args.calibration_images, args.seed)

    return run_exports(experiments, ("INT8",), args, calibrate=calibrate)


if __name__ == "__main__":
    sys.exit(cli(main))
