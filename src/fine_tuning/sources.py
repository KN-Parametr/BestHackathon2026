"""Resolve licensed sources and cache complete video files."""

import hashlib
import shutil
import subprocess
from urllib.parse import quote
from urllib.request import Request, urlopen


def fetch(sources, data, cache):
    cache.mkdir(parents=True, exist_ok=True)
    records = []
    for source in sources:
        name = source["file"]
        page = "https://commons.wikimedia.org/wiki/File:" + quote(name)
        digest = hashlib.md5(name.encode(), usedforsecurity=False).hexdigest()
        url = f"https://upload.wikimedia.org/wikipedia/commons/{digest[0]}/{digest[:2]}/{quote(name)}"
        video = data / source["local"] if "local" in source else cache / name
        record = {**source, "page": page, "url": url, "video": str(video)}
        try:
            if "local" not in source and not video.exists():
                partial = video.with_suffix(".part")
                try:
                    request = Request(url, headers={"User-Agent": "LocalAI-VehicleResearch/1.0"})
                    with urlopen(request, timeout=60) as response, partial.open("wb") as stream:
                        shutil.copyfileobj(response, stream)
                        size = response.headers.get("Content-Length")
                    if size is not None and partial.stat().st_size != int(size):
                        raise ValueError("Incomplete download")
                    probe(partial)
                    partial.replace(video)
                finally:
                    partial.unlink(missing_ok=True)
            probe(video)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            record["error"] = str(error)
        records.append(record)
        print(f'{source["id"]}: {record.get("error", "ready")}', flush=True)
    return records


def probe(video):
    if not video.is_file():
        raise FileNotFoundError(video)
    if not shutil.which("ffprobe"):
        import cv2

        capture = cv2.VideoCapture(str(video))
        try:
            if not capture.read()[0]:
                raise ValueError(f"No decodable video stream: {video}")
        finally:
            capture.release()
        return
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    )
    if not result.stdout.strip():
        raise ValueError(f"No video stream: {video}")
