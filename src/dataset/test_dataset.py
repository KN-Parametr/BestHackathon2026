from pathlib import Path

import pytest
import yaml
from PIL import Image

from check_dataset import LFS_POINTER, build_report, parse_annotation, read_class_names
from prepare_dataset import TARGET_CLASSES, class_mapping, prepare, remap_annotation


def test_mapping_resolves_class_ids_from_yaml(tmp_path):
    config = tmp_path / "Dataset.yaml"
    config.write_text(
        "names: {7: Police Force, 2: Emergency Medical Services, "
        "5: Rescue Vehicle, 3: Fire Department, 8: Unrecognized}\n",
        encoding="utf-8",
    )
    source_classes = read_class_names(config)
    mapping = class_mapping("evdet", source_classes)
    assert mapping == {7: 1, 2: 0, 5: 3, 3: 2}

    annotation = parse_annotation("7 0.5000 5e-1 .4 .20", source_classes)
    assert remap_annotation([annotation], mapping) == "1 0.5000 5e-1 .4 .20\n"
    assert remap_annotation([], mapping) == ""


def test_additional_sources_use_independent_explicit_mappings():
    assert class_mapping("shikha", {3: "Fire-Truck", 0: "normal-car", 2: "Police-car"}) == {
        3: 2, 0: 3, 2: 1,
    }
    assert class_mapping("emergency_vehicles_idk", {0: "Siren_On", 3: "Police_unit", 2: "Fire_Truck"}) == {
        3: 1, 2: 2,
    }


@pytest.mark.parametrize("line", [
    "1 .5 .5 .3",
    "1 .5 .5 .3 .3 .7",
    "-1 .5 .5 .3 .3",
    "1.0 .5 .5 .3 .3",
    "2 .5 .5 .3 .3",
    "1 nan .5 .3 .3",
    "1 .5 .5 inf .3",
    "1 .5 .5 0 .3",
    "1 .5 .5 -.3 .3",
    "1 1.1 .5 .3 .3",
    "1 .95 .5 .3 .3",
])
def test_invalid_annotations(line):
    with pytest.raises(ValueError):
        parse_annotation(line, {1: "police"})


def write_sample(image: Path, label: Path, color, annotation):
    image.parent.mkdir(parents=True, exist_ok=True)
    label.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4), color=color).save(image)
    label.write_text(annotation, encoding="utf-8")


def test_report_and_prepare_preserve_splits_and_source(tmp_path):
    raw = tmp_path / "raw"
    evdet = raw / "evdet"
    shikha = raw / "shikha"
    image_a = evdet / "images" / "frame 1.png"
    label_a = evdet / "labels" / "frame 1.txt"
    write_sample(image_a, label_a, "red", "7 .5 .5 .25 .25\n")
    write_sample(evdet / "images" / "empty.png", evdet / "labels" / "empty.txt", "blue", "")
    lfs = evdet / "images" / "missing.png"
    lfs.write_bytes(LFS_POINTER)
    (evdet / "Dataset.yaml").write_text("names: {7: Police Force}\n", encoding="utf-8")
    (evdet / "autosplit_train.txt").write_text("./images/frame 1.png\n./images/missing.png\n", encoding="utf-8")
    (evdet / "autosplit_val.txt").write_text("./images/empty.png\n", encoding="utf-8")
    (evdet / "autosplit_test.txt").write_text("", encoding="utf-8")

    image_b = shikha / "test" / "images" / "other.bmp"
    label_b = shikha / "test" / "labels" / "other.txt"
    write_sample(image_b, label_b, "red", "0 0.5000 .5 .25 .25\n")
    corrupt = shikha / "train" / "images" / "corrupt.png"
    write_sample(corrupt, shikha / "train" / "labels" / "corrupt.txt", "green", "0 .5 .5 0 .25\n")
    corrupt.write_bytes(b"not an image")
    (shikha / "data.yaml").write_text("names: [Ambulance]\n", encoding="utf-8")
    original = {path: path.read_bytes() for path in raw.rglob("*") if path.is_file()}

    report = build_report(raw)
    assert len(report["cross_split_duplicates"]) == 1
    assert report["datasets"]["evdet"]["readable_images"] == 2
    assert report["datasets"]["evdet"]["objects_by_class"][7]["objects"] == 1
    errors = report["datasets"]["evdet"]["invalid_samples"][0]["errors"]
    assert any("Git LFS pointer" in error for error in errors)
    assert any("missing file" in error for error in errors)
    corrupt_errors = report["datasets"]["shikha"]["invalid_samples"][0]["errors"]
    assert any(error.startswith("Image:") for error in corrupt_errors)
    assert any("must be positive" in error for error in corrupt_errors)

    output = tmp_path / "processed" / "yolo"
    assert prepare([evdet, shikha], output) == 0
    assert not list((output / "images" / "train").iterdir())
    assert next((output / "images" / "test").iterdir()).read_bytes() == image_b.read_bytes()
    assert next((output / "labels" / "test").iterdir()).read_text() == "0 0.5000 .5 .25 .25\n"
    assert next((output / "labels" / "val").iterdir()).read_bytes() == b""
    config = yaml.safe_load((output / "data.yaml").read_text())
    assert config["names"] == dict(enumerate(TARGET_CLASSES))
    assert {path: path.read_bytes() for path in raw.rglob("*") if path.is_file()} == original

    with pytest.raises(FileExistsError):
        prepare([evdet], output)
