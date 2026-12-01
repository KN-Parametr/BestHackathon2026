"""Download and verify the original emergency vehicle datasets."""

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from http.client import HTTPException
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

from tqdm import tqdm


RAW = Path(__file__).resolve().parent / "raw"
MANIFEST = ".download.json"
EVDET_URL = "https://github.com/PeterLoukas/Autonomous-Vehicle-Detection.git"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
LFS_POINTER = b"version https://git-lfs.github.com/spec/v1"


class DownloadError(Exception):
    """Report a download or verification failure."""


def fingerprints(folder):
    files = {}
    paths = (path for path in folder.rglob("*") if path.is_file() and path != folder / MANIFEST)
    for path in tqdm(sorted(paths), desc="Verifying files", unit="file"):
        with path.open("rb") as stream:
            if stream.read(len(LFS_POINTER)) == LFS_POINTER:
                raise DownloadError(f"Unresolved Git LFS pointer: {path.name}")
            stream.seek(0)
            files[path.relative_to(folder).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    return files


def is_complete(folder, source):
    try:
        manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
        return (
            isinstance(manifest, dict)
            and manifest.get("source") == source
            and bool(manifest.get("files"))
            and manifest["files"] == fingerprints(folder)
        )
    except (OSError, ValueError, DownloadError):
        return False


def verify_split(folder, expected, *, allow_missing_labels=False):
    images = {
        image.stem
        for image in (folder / "images").iterdir()
        if image.is_file() and image.suffix.lower() in IMAGE_EXTENSIONS and image.stat().st_size
    }
    labels = {label.stem: label for label in (folder / "labels").glob("*.txt") if label.is_file()}
    if not images or not labels or labels.keys() - images:
        raise DownloadError(f"Missing images or matching annotations in {folder.name}.")
    if not allow_missing_labels and images - labels.keys():
        raise DownloadError(f"Missing annotations in {folder.name}.")
    if len(images) != expected:
        raise DownloadError(f"Expected {expected} images in {folder.name}, found {len(images)}.")
    # Unlabeled background images and empty label files are valid YOLO inputs.
    for label in labels.values():
        for line in label.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if not fields:
                continue
            try:
                valid = (
                    len(fields) == 5
                    and int(fields[0]) >= 0
                    and all(math.isfinite(float(value)) for value in fields[1:])
                )
            except ValueError:
                valid = False
            if not valid:
                raise DownloadError(f"Invalid YOLO annotation: {label.name}")


def run_git(*args, cwd):
    env = {**os.environ, "GIT_LFS_SKIP_SMUDGE": "1", "GIT_TERMINAL_PROMPT": "0", "GIT_LFS_FORCE_PROGRESS": "1"}
    subprocess.run(["git", *args], cwd=cwd, env=env, check=True, timeout=3600)


def fetch_evdet(staging):
    repo = staging / "repository"
    metadata = ["Dataset.yaml", "autosplit_train.txt", "autosplit_val.txt", "autosplit_test.txt"]
    paths = ["dataset/images/", "dataset/labels/", *(f"dataset/{name}" for name in metadata)]
    print("Checking out EVdet metadata and Git LFS pointers...", flush=True)
    run_git("clone", "--depth=1", "--filter=blob:none", "--no-checkout", "--progress", EVDET_URL, str(repo), cwd=staging)
    run_git("sparse-checkout", "set", "--no-cone", "/.gitattributes", *(f"/{path}" for path in paths), cwd=repo)
    run_git("checkout", cwd=repo)
    print("Downloading EVdet Git LFS objects...", flush=True)
    run_git("lfs", "pull", "--include=dataset/images/**,dataset/labels/**,dataset/autosplit_*.txt", "--exclude=", cwd=repo)
    dataset = repo / "dataset"
    verify_split(dataset, 13953)
    if any(not (dataset / name).is_file() or not (dataset / name).stat().st_size for name in metadata):
        raise DownloadError("EVdet dataset configuration or split lists are missing.")
    return dataset


def fetch_roboflow(staging, version, splits):
    api_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if not api_key:
        raise DownloadError("Set ROBOFLOW_API_KEY to download this dataset.")
    query = urlencode({"api_key": api_key, "nocache": "true"})
    endpoint = f"https://api.roboflow.com/{version}/yolov8?{query}"
    archive = staging / "dataset.zip"
    try:
        print("Requesting the Roboflow YOLOv8 export...", flush=True)
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            with urlopen(endpoint, timeout=60) as response:
                export = json.load(response)
                if response.status != 202 and export.get("ready") is not False:
                    link = export["export"]["link"]
                    break
            print("Waiting for the Roboflow export...", flush=True)
            time.sleep(5)
        else:
            raise DownloadError("Timed out waiting for the Roboflow export.")

        if urlsplit(link).scheme != "https":
            raise DownloadError("Roboflow returned a download link without HTTPS.")
        with urlopen(link, timeout=60) as response, archive.open("wb") as stream:
            if response.status != 200 or urlsplit(response.geturl()).scheme != "https":
                raise DownloadError("Roboflow returned an unexpected download response.")
            total = response.headers.get("Content-Length")
            with tqdm(total=int(total) if total else None, unit="B", unit_scale=True, desc="Downloading ZIP") as progress:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
                    progress.update(len(chunk))
                if total and progress.n != int(total):
                    raise DownloadError("Incomplete Roboflow ZIP download.")
    except HTTPError as error:
        raise DownloadError(f"Roboflow returned HTTP {error.code}. Check API access and try again.") from None
    except (URLError, HTTPException, TimeoutError):
        raise DownloadError("Roboflow connection interrupted. Check your connection and try again.") from None
    except (AttributeError, KeyError, TypeError, ValueError):
        raise DownloadError("Roboflow returned an invalid export response.") from None

    dataset = staging / "dataset"
    dataset.mkdir()
    with ZipFile(archive) as zipped:
        # Extraction checks each member's CRC. Reject paths outside the staging folder.
        for member in tqdm(zipped.infolist(), desc="Extracting ZIP", unit="file"):
            path = dataset / member.filename
            if not path.is_relative_to(dataset) or ".." in path.parts or "\\" in member.filename:
                raise DownloadError("Unsafe path in the Roboflow ZIP.")
            zipped.extract(member, dataset)

    if not (dataset / "data.yaml").is_file():
        raise DownloadError("Roboflow YOLO configuration is missing.")
    for split, expected in splits.items():
        verify_split(dataset / split, expected, allow_missing_labels=True)
    return dataset


def install_dataset(name, source, fetch, *args):
    destination = RAW / name
    if is_complete(destination, source):
        print(f"{name}: already downloaded and verified.")
        return

    RAW.mkdir(parents=True, exist_ok=True)
    print(f"{name}: starting download.", flush=True)
    with TemporaryDirectory(prefix=f".{name}-", dir=RAW) as directory:
        staging = Path(directory)
        dataset = fetch(staging, *args)
        manifest = {"source": source, "files": fingerprints(dataset)}
        (dataset / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")

        if destination.exists():
            if is_complete(destination, source):
                print(f"{name}: already downloaded and verified.")
                return
            backup = staging / "previous"
            destination.rename(backup)
            try:
                dataset.rename(destination)
            except BaseException:
                backup.rename(destination)
                raise
        else:
            dataset.rename(destination)
    print(f"{name}: download verified and saved to {destination}.")


def download_evdet():
    install_dataset("evdet", EVDET_URL, fetch_evdet)


def download_shikha():
    version = "shikha-eavtx/emergency_vehicle/2"
    install_dataset("shikha", f"{version}/yolov8", fetch_roboflow, version, {"train": 1788, "valid": 447})


def download_emergency_vehicles_idk():
    version = "idk-zjlje/emergency-vehicles-v59qx/12"
    install_dataset(
        "emergency_vehicles_idk", f"{version}/yolov8", fetch_roboflow, version, {"train": 1749, "valid": 108}
    )


def download_detection_cars():
    version = "detection-cars/ambulance-police-firetruck/4"
    install_dataset(
        "detection_cars", f"{version}/yolov8", fetch_roboflow, version,
        {"train": 1377, "valid": 387, "test": 184},
    )


def main():
    print("Select datasets to download:\n\n[1] EVdet (main dataset)\n[2] Roboflow datasets only\n[0] Exit")
    while (choice := input("> ").strip()) not in {"0", "1", "2"}:
        print("Enter 1, 2, or 0.")
    if choice == "0":
        return 0

    downloads = (
        [download_evdet] if choice == "1"
        else [download_shikha, download_emergency_vehicles_idk, download_detection_cars]
    )

    status = 0
    for download in downloads:
        try:
            download()
        except (DownloadError, OSError, ValueError, BadZipFile) as error:
            print(f"{download.__name__}: {error}", file=sys.stderr)
            status = 1
        except subprocess.SubprocessError:
            print("EVdet: Git or Git LFS failed. Check the output above and retry.", file=sys.stderr)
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
