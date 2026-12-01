"""Uploaded video storage: <upload_dir>/<video_id>.mp4, with TTL cleanup. File input only, no HTTP types here."""

import re
import time
import uuid
from pathlib import Path

VIDEO_ID_RE = re.compile(r"^[0-9a-f]{32}$")


class UploadStore:
    def __init__(self, directory: str, ttl_hours: float):
        self.directory = Path(directory)
        self.ttl_seconds = ttl_hours * 3600
        self.directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex

    def path_for(self, video_id: str) -> Path | None:
        """Final path of a stored video, or None if the id is malformed. Does not check existence."""
        if not VIDEO_ID_RE.fullmatch(video_id):
            return None
        return self.directory / f"{video_id}.mp4"

    def temp_path_for(self, video_id: str) -> Path:
        return self.directory / f"{video_id}.mp4.part"

    def cleanup_expired(self) -> int:
        """Delete stored videos (and abandoned partial uploads) older than the TTL. Returns the number removed."""
        self.directory.mkdir(parents=True, exist_ok=True)
        cutoff = time.time() - self.ttl_seconds
        removed = 0
        for entry in self.directory.iterdir():
            if not (entry.name.endswith(".mp4") or entry.name.endswith(".mp4.part")):
                continue
            try:
                if entry.is_file() and entry.stat().st_mtime < cutoff:
                    entry.unlink()
                    removed += 1
            except OSError:
                pass  # removed concurrently or not ours to delete
        return removed
