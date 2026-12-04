"""Timestamp video buffers inside gst-launch's processing process."""

import time


class FrameClock:
    def __init__(self, path):
        self.stream = open(path, "w", buffering=1)

    def process_frame(self, frame):
        buffer = frame._VideoFrame__buffer
        self.stream.write(f"{buffer.pts},{time.monotonic_ns()}\n")
        return True
