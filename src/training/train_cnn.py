"""Train a binary vehicle verifier on prepared CNN ROI crops."""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from tempfile import mkdtemp

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from tqdm import tqdm


SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dataset.prepare_cnn_dataset import load_source
from detection.cnn_verifier import CLASSES, Letterbox, binary_metrics, build_classifier, sha256_file


def crop_loaders(args: argparse.Namespace) -> tuple[dict[str, DataLoader], dict[str, ImageFolder]]:
    loaders = {}
    folders = {}
    rng = random.Random(args.seed)
    for split in ("train", "val"):
        dataset = ImageFolder(args.data / split, transform=Letterbox(args.image_size, args.architecture))
        if tuple(dataset.classes) != CLASSES:
            raise ValueError(f"{split} must contain these class folders: {CLASSES}")
        folders[split] = dataset
        selection = dataset
        if args.limit_per_class:
            indices = []
            for label in range(len(CLASSES)):
                members = [index for index, target in enumerate(dataset.targets) if target == label]
                indices.extend(rng.sample(members, min(len(members), args.limit_per_class)))
            selection = Subset(dataset, indices)
        loaders[split] = DataLoader(
            selection, batch_size=args.batch, shuffle=split == "train", num_workers=args.workers,
            generator=torch.Generator().manual_seed(args.seed),
        )
    return loaders, folders


def source_provenance(data: Path, folders: dict[str, ImageFolder]) -> tuple[float, list[str]]:
    report = json.loads((data / "stats.json").read_text(encoding="utf-8"))
    root, _, splits = load_source(Path(report["source_yaml"]))
    origins = {
        hashlib.sha256(path.relative_to(root).as_posix().encode()).hexdigest(): (split, path)
        for split in ("train", "val")
        for path in splits[split]
    }
    sources = set()
    for split, dataset in folders.items():
        for filename, _ in dataset.samples:
            key = Path(filename).stem.split("_", 1)[0]
            if key not in origins or origins[key][0] != split:
                raise ValueError(f"Cannot verify the original YOLO image for crop: {filename}")
            sources.add(origins[key][1])
    return float(report["margin_px"]), sorted({sha256_file(path) for path in sources})


def run_epoch(model, loader, device, loss_function, optimizer=None) -> dict[str, int | float]:
    training = optimizer is not None
    model.train(training)
    loss_sum = tp = fp = fn = 0
    with torch.set_grad_enabled(training):
        for inputs, targets in tqdm(loader, desc="Training" if training else "Validation", unit="batch", leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = loss_function(logits, targets)
            if training:
                loss.backward()
                optimizer.step()
            predicted = logits.argmax(dim=1) == 0
            emergency = targets == 0
            tp += int((predicted & emergency).sum())
            fp += int((predicted & ~emergency).sum())
            fn += int((~predicted & emergency).sum())
            loss_sum += float(loss.detach()) * len(targets)
    return {**binary_metrics(tp, fp, fn), "loss": loss_sum / len(loader.dataset)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=SRC / "dataset/processed/cnn_binary")
    parser.add_argument("--architecture", choices=("vehicle_cnn", "resnet18"), default="vehicle_cnn")
    parser.add_argument("--output", type=Path, default=SRC / "models/trained")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, help="Defaults to 0.001 for VehicleCNN or 0.0003 for ResNet-18")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit-per-class", type=int, help="Cap crops per class in train and val for a quick test")
    args = parser.parse_args()
    if args.lr is None:
        args.lr = 0.0003 if args.architecture == "resnet18" else 0.001
    if min(args.epochs, args.batch, args.image_size // 8) < 1 or args.workers < 0 or args.lr <= 0:
        parser.error("Use positive epochs, batch and learning rate, image size >= 8 and nonnegative workers.")
    if args.limit_per_class is not None and args.limit_per_class < 1:
        parser.error("--limit-per-class must be positive.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    loaders, folders = crop_loaders(args)
    margin, hashes = source_provenance(args.data, folders)
    model = build_classifier(args.architecture, pretrained=args.architecture == "resnet18").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss_function = nn.CrossEntropyLoss()
    args.output.mkdir(parents=True, exist_ok=True)
    prefix = "cnn-binary-resnet18-" if args.architecture == "resnet18" else "cnn-binary-"
    run = Path(mkdtemp(prefix=prefix, dir=args.output))
    print(f"Training on {device}. Run directory: {run}", flush=True)
    best = (-1.0, float("-inf"))
    history = []
    for epoch in range(1, args.epochs + 1):
        train = run_epoch(model, loaders["train"], device, loss_function, optimizer)
        val = run_epoch(model, loaders["val"], device, loss_function)
        history.append({"epoch": epoch, "train": train, "val": val})
        score = (val["f1"], -val["loss"])
        if score > best:
            best = score
            torch.save({
                "model": model.state_dict(), "classes": list(CLASSES), "image_size": args.image_size,
                "architecture": args.architecture,
                "margin_px": margin, "source_hashes": hashes, "epoch": epoch,
            }, run / "best.pt")
        print(f"Epoch {epoch}/{args.epochs} | train loss {train['loss']:.4f} | "
              f"val loss {val['loss']:.4f} | emergency val F1 {val['f1']:.3f}", flush=True)
        (run / "history.json").write_text(json.dumps({
            "configuration": vars(args), "epochs": history,
        }, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Best checkpoint: {run / 'best.pt'}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        sys.exit(f"CNN training failed: {error}")
