"""Export trained Ultralytics detection models to static OpenVINO IR."""

import argparse
import hashlib
import json
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import yaml


SRC = Path(__file__).resolve().parents[1]
TRAINED = SRC / "models" / "trained"
OPENVINO = SRC / "models" / "openvino"
REPORTS = SRC / "results" / "optimization"
ARCHITECTURES = ("yolo11n", "yolo11s", "yolo26n", "yolo26s")
CLASSES = ["ambulance", "police", "fire_truck", "other_vehicle"]


@dataclass(frozen=True)
class Experiment:
    architecture: str
    checkpoint: Path

    @property
    def run(self):
        return self.checkpoint.parents[1].name


def discover_experiments():
    experiments = []
    for checkpoint in sorted(TRAINED.glob("*/weights/best.pt")):
        if not checkpoint.is_file():
            continue
        run = checkpoint.parents[1]
        run_name = run.name.lower()
        architecture = next(
            (name for name in ARCHITECTURES if run_name == name or run_name.startswith(f"{name}-")), None
        )
        try:
            summary = json.loads((run / "training_summary.json").read_text(encoding="utf-8"))
            architecture = summary["source"]["model"].lower()
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass
        if architecture in ARCHITECTURES:
            experiments.append(Experiment(architecture, checkpoint))
        else:
            print(f"Skipping unrecognized experiment name: {checkpoint.parents[1].name}", file=sys.stderr)
    return experiments


def select_experiments():
    experiments = discover_experiments()
    if not experiments:
        raise FileNotFoundError(f"No supported best.pt checkpoints found under {TRAINED}.")
    print("Select a trained model:\n")
    for number, experiment in enumerate(experiments, start=1):
        print(f"[{number}] {experiment.architecture.upper()} ({experiment.run})")
    print("[a] All available models\n[0] Exit")
    while True:
        choice = input("> ").strip().lower()
        if choice == "0":
            return []
        if choice == "a":
            return experiments
        if choice.isascii() and choice.isdecimal() and len(choice) <= len(str(len(experiments))):
            index = int(choice)
            if 1 <= index <= len(experiments):
                return [experiments[index - 1]]
        print("Select a model number, a, or 0.")


def add_export_arguments(parser):
    parser.add_argument("--imgsz", type=int, default=640, help="Static square input size (default: 640)")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing export of the same experiment and precision")


def validate_shape(imgsz, batch):
    if imgsz < 32 or imgsz % 32 or batch < 1:
        raise ValueError("--imgsz must be a positive multiple of 32 and batch must be positive.")


def precision_options(precision):
    from ultralytics.cfg import DEFAULT_CFG_DICT

    if "quantize" in DEFAULT_CFG_DICT:
        return {"quantize": {"FP32": None, "FP16": 16, "INT8": 8}[precision]}
    return {"half": precision == "FP16", "int8": precision == "INT8"}


def class_names(names, expected=CLASSES):
    if isinstance(names, dict):
        names = {int(key): value for key, value in names.items()}
        names = [names[index] for index in sorted(names)] if sorted(names) == list(range(len(names))) else None
    if names != expected:
        raise ValueError(f"Expected ordered class names {expected}, found {names}.")
    return names


def target_path(experiment, precision):
    return OPENVINO / experiment.architecture / precision.lower() / experiment.run


def ir_size(folder):
    files = list(folder.glob("*.xml"))
    if len(files) != 1:
        raise ValueError(f"Expected one OpenVINO XML in {folder}.")
    xml = files[0]
    binary = xml.with_suffix(".bin")
    if not xml.stat().st_size or not binary.is_file() or not binary.stat().st_size:
        raise ValueError(f"Incomplete OpenVINO IR files in {folder}.")
    return xml, xml.stat().st_size + binary.stat().st_size


def verify_ir(folder, shape, precision, expected=CLASSES):
    import numpy as np
    import openvino as ov

    xml, size = ir_size(folder)
    core = ov.Core()
    model = core.read_model(str(xml))
    if len(model.inputs) != 1 or model.input().partial_shape.is_dynamic or list(model.input().shape) != shape:
        raise ValueError(f"Unexpected OpenVINO input; expected one static NCHW input {shape}.")
    if precision == "INT8" and not any(op.get_type_name() == "FakeQuantize" for op in model.get_ops()):
        raise ValueError("The exported INT8 graph contains no FakeQuantize operations.")
    if not model.has_rt_info(["model_info", "model_type"]):
        raise ValueError("Missing embedded model_type metadata required by DL Streamer.")
    output = core.compile_model(model, "CPU")([np.zeros(shape, dtype=model.input().element_type.to_dtype())])
    if not output or any(not value.size or not np.isfinite(value).all() for value in output.values()):
        raise ValueError("OpenVINO CPU inference returned invalid output.")
    class_names(yaml.safe_load((folder / "metadata.yaml").read_text(encoding="utf-8"))["names"], expected)
    return size


def export_variant(snapshot, precision, workspace, shape, calibration=None, *, expected_classes=CLASSES):
    from ultralytics import YOLO
    from ultralytics.cfg import DEFAULT_CFG_DICT

    workspace.mkdir()
    weights = workspace / snapshot.name
    shutil.copyfile(snapshot, weights)
    model = YOLO(str(weights))
    if model.task != "detect":
        raise ValueError("The selected checkpoint is not a detection model.")
    names = class_names(model.names, expected_classes)
    options = {
        "format": "openvino", "imgsz": shape[-1], "batch": shape[0],
        "dynamic": False, "device": "cpu", "nms": False, **precision_options(precision),
    }
    if calibration:
        options["data"] = str(calibration)
        if "split" in DEFAULT_CFG_DICT:
            options["split"] = "train"
    start = time.monotonic()
    folder = Path(model.export(**options))
    duration = time.monotonic() - start
    (folder / "labels.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    (folder / "model_config.yaml").write_text(yaml.safe_dump(model.model.yaml, sort_keys=False), encoding="utf-8")
    size = verify_ir(folder, shape, precision, expected_classes)
    return folder, size, duration


def baseline_size(experiment, snapshot, workspace, shape, digest):
    baseline = target_path(experiment, "FP32")
    try:
        info = json.loads((baseline / "export_report.json").read_text(encoding="utf-8"))
        if info["input_shape"] == shape and info["source_sha256"] == digest:
            return ir_size(baseline)[1]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    print("Measuring a matching FP32 baseline for the compression ratio...", flush=True)
    _, size, _ = export_variant(snapshot, "FP32", workspace, shape)
    return size


def package_versions():
    versions = {}
    for package in ("openvino", "nncf", "ultralytics"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def publish(folder, target, overwrite):
    if not (target.exists() or target.is_symlink()):
        folder.rename(target)
        return
    if not overwrite or target.is_symlink() or not target.is_dir():
        raise FileExistsError(f"Export already exists: {target}")
    backup = folder.parent / "previous-export"
    target.rename(backup)
    try:
        folder.rename(target)
    except BaseException:
        backup.rename(target)
        raise


def export_experiment(experiment, precision, args, *, batch=1, calibrate=None):
    target = target_path(experiment, precision)
    if (target.exists() or target.is_symlink()) and not args.overwrite:
        print(f"Skipping existing export: {target}")
        return
    shape = [batch, 3, args.imgsz, args.imgsz]
    report = {
        "architecture": experiment.architecture,
        "experiment": experiment.run,
        "source_checkpoint": str(experiment.checkpoint),
        "source_sha256": None,
        "precision": precision,
        "input_shape": shape,
        "model_size_mb": None,
        "compression_ratio_vs_fp32": None,
        "export_duration_seconds": None,
        "calibration_dataset_size": 0,
        "versions": package_versions(),
        "status": "failed",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "output_directory": str(target),
    }
    print(f"Exporting {experiment.run} as {precision}...", flush=True)
    start = time.monotonic()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".export-", dir=target.parent) as temp:
            workspace = Path(temp)
            snapshot = workspace / f"{experiment.architecture}.pt"
            shutil.copyfile(experiment.checkpoint, snapshot)
            with snapshot.open("rb") as stream:
                report["source_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
            calibration = None
            if calibrate:
                calibration, details = calibrate(workspace)
                report["calibration_dataset_size"] = len(details["images"])
            folder, size, duration = export_variant(snapshot, precision, workspace / "model", shape, calibration)
            report["export_duration_seconds"] = round(duration, 3)
            baseline = size if precision == "FP32" else baseline_size(
                experiment, snapshot, workspace / "baseline", shape, report["source_sha256"]
            )
            report["model_size_mb"] = round(size / 1_000_000, 6)
            report["compression_ratio_vs_fp32"] = round(baseline / size, 6)
            if calibrate:
                write_json(folder / "calibration.json", details)
            report["status"] = "success"
            write_json(folder / "export_report.json", report)
            publish(folder, target, args.overwrite)
        print(f"Verified on CPU and saved to {target} ({report['model_size_mb']:.2f} MB).")
    except (Exception, KeyboardInterrupt) as error:
        report["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
        report["error"] = str(error) or type(error).__name__
        if report["export_duration_seconds"] is None:
            report["export_duration_seconds"] = round(time.monotonic() - start, 3)
        raise
    finally:
        REPORTS.mkdir(parents=True, exist_ok=True)
        name = f"{experiment.run}-{precision.lower()}-{uuid4().hex[:12]}.json"
        write_json(REPORTS / name, report)


def run_exports(experiments, precisions, args, *, batch=1, calibrate=None):
    status = 0
    for experiment in experiments:
        for precision in precisions:
            try:
                export_experiment(experiment, precision, args, batch=batch, calibrate=calibrate)
            except Exception as error:
                print(f"{experiment.run} {precision}: {error}", file=sys.stderr)
                status = 1
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_export_arguments(parser)
    parser.add_argument("--batch", type=int, default=1, help="Static input batch size (default: 1)")
    args = parser.parse_args()
    validate_shape(args.imgsz, args.batch)
    experiments = select_experiments()
    if not experiments:
        return 0
    print("\n[1] FP32\n[2] FP16\n[3] Both\n[0] Exit")
    choices = {"1": ("FP32",), "2": ("FP16",), "3": ("FP32", "FP16"), "0": ()}
    while (choice := input("> ").strip()) not in choices:
        print("Enter 1, 2, 3, or 0.")
    return run_exports(experiments, choices[choice], args, batch=args.batch)


def cli(command):
    try:
        return command()
    except EOFError:
        return 0
    except KeyboardInterrupt:
        print("\nExport cancelled.", file=sys.stderr)
        return 130
    except (OSError, ValueError, ImportError) as error:
        print(f"Export failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(cli(main))
