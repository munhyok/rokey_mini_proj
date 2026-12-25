"""Unit tests for amr_vision.vision_core."""

import numpy as np

from amr_vision.vision_core import (
    Detection2DItem,
    deproject_pixel_to_3d,
    extract_center_patch_depth,
    localize_detection_3d,
    select_target_detections,
)


def test_select_target_ignores_dummy_and_prefers_active_track():
    dets = [
        Detection2DItem('dummy', 0.99, 10, 10, 50, 50, track_id=1),
        Detection2DItem('rc_car', 0.72, 100, 100, 200, 200, track_id=7),
        Detection2DItem('rc_car', 0.91, 300, 100, 380, 180, track_id=9),
    ]
    filtered, primary, next_tid = select_target_detections(
        dets, target_class='rc_car', ignore_classes=('dummy',), active_track_id=7
    )
    assert len(filtered) == 2
    assert primary is not None
    assert primary.track_id == 7
    assert next_tid == 7


def test_extract_center_patch_depth_uint16_ignores_zeros_and_outliers():
    depth = np.full((100, 100), 1500, dtype=np.uint16)  # 1.5 m
    # Put zero (invalid) and far outlier in corners of bbox (outside center 40% patch)
    depth[10:25, 10:25] = 0
    depth[75:90, 75:90] = 9500  # 9.5 m > max_depth_m=8.0
    # Put a single noisy pixel inside center patch
    depth[50, 50] = 0

    z = extract_center_patch_depth(depth, 10, 10, 90, 90, patch_ratio=0.4)
    assert z is not None
    assert abs(z - 1.5) < 1e-4


def test_extract_center_patch_depth_float32_with_resolution_scaling():
    # RGB is 640x480, depth is 320x240
    depth = np.full((240, 320), 2.25, dtype=np.float32)
    z = extract_center_patch_depth(
        depth, 200, 100, 400, 300, patch_ratio=0.4, rgb_shape=(480, 640)
    )
    assert z is not None
    assert abs(z - 2.25) < 1e-4


def test_deproject_and_localize_3d():
    K = np.array(
        [
            [500.0, 0.0, 320.0],
            [0.0, 500.0, 240.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    xyz = deproject_pixel_to_3d(420.0, 340.0, 2.0, K)
    assert xyz is not None
    assert abs(xyz[0] - 0.4) < 1e-5
    assert abs(xyz[1] - 0.4) < 1e-5
    assert abs(xyz[2] - 2.0) < 1e-5

    depth = np.full((480, 640), 2000, dtype=np.uint16)
    det = Detection2DItem('rc_car', 0.88, 370.0, 290.0, 470.0, 390.0, track_id=3)
    d3 = localize_detection_3d(det, depth, K)
    assert d3 is not None
    assert abs(d3.x - 0.4) < 1e-4
    assert abs(d3.y - 0.4) < 1e-4
    assert abs(d3.z - 2.0) < 1e-4
    assert abs(d3.size_x - 0.4) < 1e-4
    assert abs(d3.size_y - 0.4) < 1e-4
