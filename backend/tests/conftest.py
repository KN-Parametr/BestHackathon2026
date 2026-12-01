import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from app.pipeline.types import Frame, PipelineError, Region

# Teammates' detector package (src/detection) is reused, not copied; make it importable like PYTHONPATH does in Docker.
_SRC = str(Path(__file__).resolve().parents[2] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)


def make_frame(width=64, height=48, regions=None, pts_ms=0.0, dropped_before=0):
    return Frame(image=np.zeros((height, width, 3), np.uint8), pts_ms=pts_ms,
                 regions=regions or [], dropped_before=dropped_before)


class FakePipeline:
    """Stands in for a real detector pipeline. `count=None` streams until stop()."""

    def __init__(self, count=3, regions=None, delay=0.0, fail_after=None, width=64, height=48):
        self.count, self.regions, self.delay, self.fail_after = count, regions or [], delay, fail_after
        self.width, self.height = width, height
        self.stopped = threading.Event()
        self.finished = threading.Event()

    def frames(self):
        try:
            i = 0
            while not self.stopped.is_set() and (self.count is None or i < self.count):
                if self.fail_after is not None and i == self.fail_after:
                    raise PipelineError("pipeline_failed", "decoder blew up")
                yield make_frame(self.width, self.height, list(self.regions), pts_ms=i * 40.0)
                i += 1
                time.sleep(self.delay)
        finally:
            self.finished.set()

    def stop(self):
        self.stopped.set()


@pytest.fixture
def region():
    return Region(label="ambulance", confidence=0.9, box=(10, 10, 30, 30), track_id=1)


@pytest.fixture(autouse=True)
def _isolated_upload_dir(tmp_path, monkeypatch):
    """Settings() reads UPLOAD_DIR; keep every test away from the real default folder."""
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path / "uploads"))
