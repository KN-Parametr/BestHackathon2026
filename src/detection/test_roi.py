import numpy as np
import pytest

from .roi import extract_roi, yolo_to_xyxy


def test_extract_returns_a_view_and_clips_xyxy():
    image = np.arange(60).reshape(4, 5, 3)
    crop = extract_roi(image, (-1.5, 1.2, 3.1, 7))
    np.testing.assert_array_equal(crop, image[1:4, :4])
    assert np.shares_memory(crop, image)


def test_extract_grayscale_with_margin():
    image = np.arange(25).reshape(5, 5)
    np.testing.assert_array_equal(extract_roi(image, (1, 1, 3, 3), margin=1), image[:4, :4])


@pytest.mark.parametrize("bbox", [(1, 1, 1, 2), (3, 1, 1, 2), (5, 1, 6, 2), (0, 0, float("nan"), 2), (0, 0)])
def test_extract_rejects_invalid_boxes(bbox):
    with pytest.raises(ValueError):
        extract_roi(np.zeros((5, 5)), bbox)


def test_extract_rejects_invalid_image_and_margin():
    with pytest.raises(ValueError):
        extract_roi(np.empty((0, 5)), (0, 0, 1, 1))
    with pytest.raises(ValueError):
        extract_roi(np.zeros((5, 5)), (0, 0, 1, 1), margin=-1)


def test_yolo_to_xyxy_on_rectangular_image():
    assert yolo_to_xyxy((0.5, 0.5, 0.5, 0.25), 400, 200) == (100, 75, 300, 125)


def test_yolo_to_xyxy_keeps_unclipped_edges():
    assert yolo_to_xyxy((0, 0, 0.5, 0.5), 400, 200) == (-100, -50, 100, 50)


@pytest.mark.parametrize("bbox", [(1.1, 0.5, 0.5, 0.5), (0.5, 0.5, 0, 0.5), (0.5, 0.5, float("inf"), 0.5)])
def test_yolo_to_xyxy_rejects_invalid_boxes(bbox):
    with pytest.raises(ValueError):
        yolo_to_xyxy(bbox, 400, 200)


def test_yolo_to_xyxy_rejects_invalid_image_size():
    with pytest.raises(ValueError):
        yolo_to_xyxy((0.5, 0.5, 0.5, 0.5), 0, 100)
