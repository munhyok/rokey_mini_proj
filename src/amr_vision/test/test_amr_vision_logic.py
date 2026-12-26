import numpy as np
import pytest

from amr_vision.vision_utils import (
    Detection2DItem,
    localize_detection_3d,
    select_target_detections,
)


def test_target_selection_ignores_dummy_and_localizes_3d():
    dets = [
        Detection2DItem('dummy', 0.99, 0, 0, 40, 40, track_id=1),
        Detection2DItem('rc_car', 0.85, 270, 190, 370, 290, track_id=2),
    ]
    filtered, primary, tid = select_target_detections(dets)
    assert len(filtered) == 1
    assert primary is not None and tid == 2

    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    depth = np.full((480, 640), 1500, dtype=np.uint16)  # 1.5m
    d3 = localize_detection_3d(primary, depth, K)
    assert d3 is not None
    assert d3.z == pytest.approx(1.5, abs=1e-4)
    assert d3.x == pytest.approx(0.0, abs=1e-4)
    assert d3.y == pytest.approx(0.0, abs=1e-4)


def test_invalid_depth_returns_none():
    det = Detection2DItem('rc_car', 0.90, 100, 100, 200, 200, track_id=3)
    K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    depth = np.zeros((480, 640), dtype=np.uint16)
    assert localize_detection_3d(det, depth, K) is None
