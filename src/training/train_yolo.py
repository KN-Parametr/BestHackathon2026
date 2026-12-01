"""Fine-tune official YOLO weights on the prepared emergency vehicle dataset."""

import argparse
import hashlib
import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

import yaml


SRC = Path(__file__).resolve().parents[1]
# Support running the script directly from the trainer container.
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from scripts.download_models import MODELS, model_path, valid_weights


DATA = SRC / "dataset" / "processed" / "yolo" / "data.yaml"
CONFIG = SRC / "training" / "config.yaml"
TRAINED = SRC / "models" / "trained"
CLASSES = {0: "ambulance", 1: "police", 2: "fire_truck", 3: "other_vehicle"}
SUPPORTED_CLASS_ORDERS = (
    tuple(CLASSES.values()),
    ("other_vehicle", "ambulance", "police", "fire_truck"),
    ("other_vehicle", "emergency_vehicle"),
)
PARAMETERS = {
    "epochs": int, "imgsz": int, "batch": int, "device": int, "workers": int,
    "patience": int, "optimizer": str, "amp": bool, "seed": int, "plots": bool,
}
RESUME_OVERRIDES = {"imgsz", "batch", "device", "workers", "patience", "plots"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Prepared four-class data.yaml")
    parser.add_argument("--smoke-test", action="store_true", help="Run one epoch on small train and validation subsets")
    parser.add_argument("--checkpoint", type=Path, help="Select weights/last.pt for menu option 6")
    for name, kind in PARAMETERS.items():
        if kind is bool:
            parser.add_argument(f"--{name}", action=argparse.BooleanOptionalAction, default=None)
        else:
            parser.add_argument(f"--{name}", type=kind, default=None)
    return parser.parse_args()


def cli_overrides(args):
    return {name: getattr(args, name) for name in PARAMETERS if getattr(args, name) is not None}


def validate_parameters(config):
    for name, kind in PARAMETERS.items():
        if name not in config:
            continue
        value = config[name]
        if type(value) is not kind:
            raise ValueError(f"{name} must be of type {kind.__name__}.")
        if kind is int and value < (1 if name in {"epochs", "imgsz", "batch"} else 0):
            raise ValueError(f"Invalid value for {name}: {value}.")


def training_config(args):
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.keys() != PARAMETERS.keys():
        raise ValueError(f"Unexpected training options in {CONFIG}.")
    if args.smoke_test:
        config.update(epochs=1, imgsz=320, batch=4, workers=0)
    config.update(cli_overrides(args))
    if args.smoke_test and config["epochs"] != 1:
        raise ValueError("--smoke-test requires --epochs 1.")
    validate_parameters(config)
    return config


def dataset_config(path):
    if not path.is_file():
        raise FileNotFoundError(f"Prepared dataset configuration is missing: {path}")
    metadata = yaml.safe_load(path.read_text(encoding="utf-8"))
    names = metadata.get("names") if isinstance(metadata, dict) else None
    if isinstance(names, list):
        names = dict(enumerate(names))
    if isinstance(names, dict):
        names = {str(key): value for key, value in names.items()}
    if not isinstance(names, dict) or not any(
        names == {str(index): name for index, name in enumerate(order)}
        for order in SUPPORTED_CLASS_ORDERS
    ):
        raise ValueError(f"Unexpected class IDs or names in {path}. Supported orders: {SUPPORTED_CLASS_ORDERS}.")
    if metadata.get("nc", len(names)) != len(names):
        raise ValueError(f"Class count does not match the names in {path}.")
    root = Path(metadata.get("path") or path.parent)
    if not root.is_absolute():
        raise ValueError("The optional dataset 'path' must be absolute.")
    splits = {}
    for split in ("train", "val"):
        relative = metadata.get(split)
        if not isinstance(relative, str) or not relative.strip():
            raise ValueError(f"Dataset YAML must define a directory for '{split}'.")
        folder = root / relative
        images = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not images:
            raise ValueError(f"No images in the '{split}' split: {folder}")
        splits[split] = images
    return splits, {int(key): name for key, name in names.items()}


def smoke_dataset(run, splits, seed, names):
    config = {"names": names}
    generator = random.Random(seed)
    for split, images in splits.items():
        sampled = sorted(generator.sample(images, min(32, len(images))))
        manifest = run / f"smoke_{split}.txt"
        manifest.write_text("".join(f"{path.resolve()}\n" for path in sampled), encoding="utf-8")
        config[split] = str(manifest)
    path = run / "smoke_data.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return path


def require_gpu(index):
    import torch
    from ultralytics.utils.torch_utils import select_device

    try:
        # Use the same device selection as the Ultralytics trainer.
        device = select_device(str(index))
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable.")
        free, total = torch.cuda.mem_get_info(device)
        print(f"GPU {index}: {torch.cuda.get_device_name(device)} | VRAM: {free / 2**30:.2f} GiB free "
              f"of {total / 2**30:.2f} GiB", flush=True)
    except (ValueError, RuntimeError) as error:
        raise RuntimeError(f"CUDA GPU {index} is unavailable. Check GPU access in trainer. {error}") from None


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run_training(model, run, options, *, source):
    import ultralytics

    with (run / ".training.lock").open("a") as lock:
        import fcntl

        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"A training process is already using {run}.") from None
        run_attempt(model, run, options, source, ultralytics.__version__)


def run_attempt(model, run, options, source, version):
    summary = run / "training_summary.json"
    previous = json.loads(summary.read_text(encoding="utf-8")) if summary.is_file() else {}
    attempts = previous.get("attempts", [])
    if previous.get("status") == "completed":
        raise ValueError(f"Training has already completed in {run}.")
    data = Path(options["data"])
    digest = file_digest(data)
    if previous and previous.get("data_sha256") != digest:
        raise ValueError("The dataset YAML has changed since the previous training attempt.")
    start = time.monotonic()
    attempt = {"started_at": datetime.now(timezone.utc).isoformat(), "options": options}
    attempts.append(attempt)
    state = {
        "source": previous.get("source", source),
        "data": str(data),
        "data_sha256": digest,
        "attempts": attempts,
    }

    def save_summary(status):
        state["status"] = status
        state["training_seconds"] = sum(item.get("seconds", 0) for item in attempts)
        temporary = summary.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(summary)

    attempt["ultralytics_version"] = version
    save_summary("running")
    print(f"Run directory: {run}", flush=True)
    status = "failed"
    try:
        results = model.train(**options)
        metrics = {}
        reported = results if isinstance(results, dict) else getattr(results, "results_dict", {})
        for name, value in reported.items():
            value = float(value)
            metrics[name] = value if math.isfinite(value) else None
        state["validation_metrics"] = metrics
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    except Exception as error:
        status = "failed"
        attempt["error"] = str(error)
        raise
    finally:
        attempt["seconds"] = round(time.monotonic() - start, 3)
        save_summary(status)
    print(f"Finished in {state['training_seconds']:.1f} seconds. Summary: {summary}")


def train_new(name, data, splits, config, smoke_test, names):
    from ultralytics import YOLO

    weights = model_path(name)
    if not valid_weights(weights, name):
        raise ValueError(f"Missing or invalid weights at {weights}. Run scripts/download_models.py first.")
    model = YOLO(str(weights), task="detect")
    TRAINED.mkdir(parents=True, exist_ok=True)
    prefix = f"{name.lower()}{'-smoke' if smoke_test else ''}-"
    run = Path(mkdtemp(prefix=prefix, dir=TRAINED))
    actual_data = smoke_dataset(run, splits, config["seed"], names) if smoke_test else data
    options = {
        **config, "data": str(actual_data), "project": str(run.parent), "name": run.name,
        "exist_ok": True, "deterministic": True, "val": True, "save": True,
    }
    source = {"model": name, "weights": str(weights), "weights_sha256": MODELS[name][1], "smoke_test": smoke_test}
    run_training(model, run, options, source=source)


def select_checkpoint(explicit):
    if explicit is not None:
        return explicit.resolve()
    checkpoints = sorted(TRAINED.glob("*/weights/last.pt"), key=lambda path: path.stat().st_mtime, reverse=True)
    if not checkpoints:
        raise FileNotFoundError(f"No last.pt checkpoints in {TRAINED}.")
    print("\nSelect a last.pt checkpoint:")
    for index, path in enumerate(checkpoints, start=1):
        print(f"[{index}] {path.parents[1].name}")
    print("[0] Cancel")
    choices = {str(index): path for index, path in enumerate(checkpoints, start=1)}
    while (choice := input("> ").strip()) not in {*choices, "0"}:
        print("Select a checkpoint number or 0.")
    return choices.get(choice)


def resume_training(checkpoint, args):
    from ultralytics import YOLO

    if checkpoint.name != "last.pt" or checkpoint.parent.name != "weights" or not checkpoint.is_file():
        raise ValueError("Select an existing weights/last.pt checkpoint.")
    run = checkpoint.parents[1]
    if run.parent != TRAINED:
        raise ValueError("Select a checkpoint from an original run under models/trained.")
    overrides = cli_overrides(args)
    if args.smoke_test or args.data or overrides.keys() - RESUME_OVERRIDES:
        raise ValueError("Resume accepts CLI overrides for device, batch, imgsz, workers, patience, and plots.")
    validate_parameters(overrides)
    model = YOLO(str(checkpoint), task="detect")
    state = model.ckpt
    if not state or state.get("optimizer") is None or state.get("epoch", -1) < 0:
        raise ValueError("The checkpoint is completed or lacks the optimizer state required to resume.")
    saved = state["train_args"]
    expected_run = saved.get("save_dir") or (Path(saved["project"]) / saved["name"])
    if Path(expected_run).resolve() != run:
        raise ValueError("Resume requires an original run under models/trained with its checkpoint in place.")
    if state["epoch"] + 1 >= saved["epochs"]:
        raise ValueError("The checkpoint already reached the configured number of epochs.")
    data = Path(saved["data"]).resolve()
    if not data.is_file():
        raise FileNotFoundError(f"Original dataset configuration is missing: {data}")
    require_gpu(int(overrides.get("device", saved["device"])))
    options = {**overrides, "data": str(data), "resume": True}
    run_training(model, run, options, source={"checkpoint": str(checkpoint)})


def main():
    args = parse_args()
    choices = {str(index): model for index, model in enumerate(MODELS, start=1)}
    print("Select model to train:\n")
    for key, model in choices.items():
        print(f"[{key}] {model}")
    print("[5] Train all models\n[6] Resume interrupted training\n[0] Exit")
    while (choice := input("> ").strip()) not in {*choices, "5", "6", "0"}:
        print("Enter a number from 0 to 6.")
    if choice == "0":
        return 0
    if choice == "6":
        if checkpoint := select_checkpoint(args.checkpoint):
            resume_training(checkpoint, args)
        return 0
    if args.checkpoint:
        raise ValueError("--checkpoint applies only to menu option 6.")
    data = (args.data or DATA).resolve()
    splits, names = dataset_config(data)
    config = training_config(args)
    require_gpu(config["device"])
    status = 0
    for model in MODELS if choice == "5" else (choices[choice],):
        try:
            train_new(model, data, splits, config, args.smoke_test, names)
        except Exception as error:
            print(f"{model}: training failed: {error}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    try:
        sys.exit(main())
    except EOFError:
        sys.exit(0)
    except KeyboardInterrupt:
        print("\nTraining interrupted. Use option 6 to resume from an available last.pt.", file=sys.stderr)
        sys.exit(130)
    except Exception as error:
        print(f"Training failed: {error}", file=sys.stderr)
        sys.exit(1)
