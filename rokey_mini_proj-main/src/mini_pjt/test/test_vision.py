"""Tests for mini_pjt."""

import numpy as np

from mini_pjt.vision_utils import (
    Detection2DItem,
    localize_detection_3d,
    select_target_detections,
)
from mini_pjt.webcam_vision_node import WebcamVisionNode


def test_target_selection_and_3d_localization():
    dets = [
        Detection2DItem('dummy', 0.99, 0, 0, 40, 40, track_id=1),
        Detection2DItem('rc_car', 0.85, 270, 190, 370, 290, track_id=2),
    ]
    filtered, primary, tid = select_target_detections(dets)
    assert len(filtered) == 1
    assert primary is not None and tid == 2

    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    depth = np.full((480, 640), 1000, dtype=np.uint16)  # 1.0m
    d3 = localize_detection_3d(primary, depth, K)
    assert d3 is not None
    assert abs(d3.z - 1.0) < 1e-4
    assert abs(d3.x) < 1e-4
    assert abs(d3.y) < 1e-4


def test_webcam_roi_polygon_filtering():
    roi_pts = np.array([[100, 100], [500, 100], [500, 400], [100, 400]], dtype=np.int32)
    inside = Detection2DItem('car', 0.9, 200, 200, 260, 280)   # bottom-center (230, 280)
    outside = Detection2DItem('car', 0.9, 10, 10, 60, 80)       # bottom-center (35, 80)
    assert WebcamVisionNode._inside_roi(inside, roi_pts) is True
    assert WebcamVisionNode._inside_roi(outside, roi_pts) is False
    assert WebcamVisionNode._inside_roi(outside, None) is True


def test_webcam_pixel_to_map():
    # Simple scale+translation homography: x = 0.01*u - 2.0, y = -0.01*v + 3.0
    H = np.array([
        [0.01, 0.0, -2.0],
        [0.0, -0.01, 3.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    mx, my = WebcamVisionNode._pixel_to_map(200.0, 100.0, H)
    assert abs(mx - 0.0) < 1e-6
    assert abs(my - 2.0) < 1e-6
