"""Upload handling: validate, stream to disk, probe with OpenCV."""
from __future__ import annotations

import re
import uuid
from pathlib import Path

import cv2
from fastapi import HTTPException, UploadFile

from .schemas import VideoInfo

_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_ALLOWED_TYPES = {"video/mp4", "application/octet-stream", "application/mp4", ""}
_CHUNK = 1024 * 1024


def video_path(upload_dir: Path, video_id: str) -> Path | None:
    """Path of a stored video, or None. The id format check prevents path traversal."""
    if not _ID_RE.match(video_id):
        return None
    p = upload_dir / f"{video_id}.mp4"
    return p if p.is_file() else None


def load_video_info(upload_dir: Path, video_id: str) -> VideoInfo | None:
    """Probe result stored at upload time (sidecar JSON); falls back to probing the file."""
    path = video_path(upload_dir, video_id)
    if path is None:
        return None
    side = upload_dir / f"{video_id}.json"
    try:
        return VideoInfo.model_validate_json(side.read_text())
    except (OSError, ValueError):
        pass
    try:
        w, h, fps, count = probe_video(path)
    except ValueError:
        return None
    return VideoInfo(video_id=video_id, width=w, height=h, fps=fps, frame_count=count)


def probe_video(path: Path) -> tuple[int, int, float, int]:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("File cannot be opened as a video")
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError("Video has no decodable frames")
        h, w = frame.shape[:2]
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return w, h, fps, max(count, 1)
    finally:
        cap.release()


async def save_upload(file: UploadFile, upload_dir: Path, max_bytes: int) -> VideoInfo:
    name = (file.filename or "").lower()
    if not name.endswith(".mp4"):
        raise HTTPException(415, "Only .mp4 files are accepted")
    if (file.content_type or "").lower() not in _ALLOWED_TYPES:
        raise HTTPException(415, f"Unsupported content type: {file.content_type}")

    upload_dir.mkdir(parents=True, exist_ok=True)
    video_id = uuid.uuid4().hex
    final = upload_dir / f"{video_id}.mp4"
    part = upload_dir / f"{video_id}.part"
    size = 0
    try:
        with part.open("wb") as out:
            while chunk := await file.read(_CHUNK):
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(413, f"File exceeds the {max_bytes // (1024 * 1024)} MB limit")
                out.write(chunk)
        if size == 0:
            raise HTTPException(400, "Uploaded file is empty")
        with part.open("rb") as f:
            if f.read(12)[4:8] != b"ftyp":
                raise HTTPException(400, "File is not a valid MP4 (missing ftyp box)")
        try:
            part.rename(final)  # OpenCV needs the .mp4 name; the final file is removed on failure
            w, h, fps, count = probe_video(final)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        info = VideoInfo(video_id=video_id, width=w, height=h, fps=fps, frame_count=count)
        (upload_dir / f"{video_id}.json").write_text(info.model_dump_json())
        return info
    except BaseException:
        part.unlink(missing_ok=True)
        final.unlink(missing_ok=True)
        (upload_dir / f"{video_id}.json").unlink(missing_ok=True)
        raise

