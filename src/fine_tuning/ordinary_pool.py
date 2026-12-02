"""Extend the balanced training split with previously unused ordinary vehicles."""

import random

import cv2
import yaml

from dataset.check_dataset import image_paths, parse_annotation, read_class_names, read_text
from dataset.prepare_cnn_dataset import label_path
from detection.cnn_verifier import sha256_file
from .mine import fingerprint


def extra_ordinary_images(config, hashes, target, seed, suspicious):
    """Yield unique ordinary-only frames from the pool's training split."""
    data = yaml.safe_load(config.read_text())
    classes = read_class_names(config)
    if set(classes.values()) != {"other_vehicle", "ambulance", "police", "fire_truck"}:
        raise ValueError(f"Unexpected pool classes: {classes}")
    folder = config.parent / (data.get("path") or ".") / data["train"]
    images = sorted(image_paths(folder))
    random.Random(seed).shuffle(images)
    accepted = []
    remaining = target
    for image in images:
        if not remaining:
            break
        rows = [parse_annotation(line, classes) for line in read_text(label_path(image)).splitlines() if line.strip()]
        if not rows or len(rows) > remaining or any(classes[label] != "other_vehicle" for label, _ in rows):
            continue
        digest = sha256_file(image)
        if digest in hashes:
            continue
        frame = cv2.imread(str(image))
        if frame is None:
            continue
        visual = fingerprint(frame)
        if any((visual ^ previous).bit_count() <= 4 for previous in accepted):
            continue
        if suspicious(frame):
            continue
        hashes.add(digest)
        accepted.append(visual)
        remaining -= len(rows)
        yield image, digest, [f"0 {' '.join(box)}" for _, box in rows]
