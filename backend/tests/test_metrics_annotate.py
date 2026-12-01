import cv2
import numpy as np

from app.pipeline.annotate import annotate_jpeg
from app.pipeline.metrics import PipelineMetrics
from app.schemas import FrameResult, Vehicle


def test_fps_over_window():
    now = [0.0]
    metrics = PipelineMetrics(1.0, clock=lambda: now[0])
    assert metrics.fps() == 0.0
    for _ in range(11):
        metrics.tick()
        now[0] += 0.1
    assert abs(metrics.fps() - 10.0) < 0.01
    now[0] += 5
    assert metrics.fps() == 0.0


def test_dropped_counter():
    metrics = PipelineMetrics()
    metrics.add_dropped(2)
    metrics.add_dropped(0)
    metrics.add_dropped()
    assert metrics.dropped == 3


def test_annotated_jpeg_keeps_frame_size():
    image = np.zeros((48, 64, 3), np.uint8)
    result = FrameResult(emergency_active=True, vehicles=[Vehicle(confidence=0.9, box_2d=(5, 5, 30, 30))])
    decoded = cv2.imdecode(np.frombuffer(annotate_jpeg(image, result, 12.3, 80), np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (48, 64, 3)
    assert image.sum() == 0  # the source frame is not modified
