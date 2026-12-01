"""Download official Ultralytics detection weights."""

import hashlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


PRETRAINED = Path(__file__).resolve().parents[1] / "models" / "pretrained"
RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
# SHA-256 digests and sizes from the official GitHub release assets.
MODELS = {
    "YOLO11n": (5613764, "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"),
    "YOLO11s": (19313732, "85a76fe86dd8afe384648546b56a7a78580c7cb7b404fc595f97969322d502d5"),
    "YOLO26n": (5544453, "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"),
    "YOLO26s": (20422725, "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b"),
}


def model_path(model):
    return PRETRAINED / f"{model.lower()}.pt"


def valid_weights(path, model):
    size, digest = MODELS[model]
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == digest


def download_model(model):
    path = model_path(model)
    if valid_weights(path, model):
        print(f"{model}: already verified ({path.stat().st_size / 2**20:.1f} MiB).")
        return

    from ultralytics.utils.downloads import safe_download

    if path.exists():
        print(f"{model}: existing file failed verification and will be replaced after a verified download.")
    size, _ = MODELS[model]
    print(f"Downloading {model} from Ultralytics ({size / 2**20:.1f} MiB)...", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".download-", dir=path.parent) as temp:
        downloaded = Path(temp) / path.name
        safe_download(f"{RELEASE}/{path.name}", file=downloaded, min_bytes=size - 1, progress=True)
        if not valid_weights(downloaded, model):
            raise ValueError("Downloaded file does not match the official size and SHA-256.")
        downloaded.replace(path)
    print(f"{model}: saved to {path}")


def main():
    choices = {str(index): model for index, model in enumerate(MODELS, start=1)}
    print("Select models to download:\n")
    for key, model in choices.items():
        print(f"[{key}] {model}")
    print("[5] Download all models\n[0] Exit")
    while (choice := input("> ").strip()) not in {*choices, "5", "0"}:
        print("Enter a number from 0 to 5.")
    if choice == "0":
        return 0
    status = 0
    for model in MODELS if choice == "5" else (choices[choice],):
        try:
            download_model(model)
        except Exception as error:
            print(f"{model}: download failed: {error}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    try:
        sys.exit(main())
    except EOFError:
        sys.exit(0)
    except KeyboardInterrupt:
        print("\nDownload cancelled.", file=sys.stderr)
        sys.exit(130)
