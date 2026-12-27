"""최대 인식거리와 ROI 밖의 검출을 2D·3D 모두에서 빼는지 확인."""

import os

os.environ.pop('ROS_DISCOVERY_SERVER', None)
os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
os.environ['ROS_DOMAIN_ID'] = '58'

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import rclpy  # noqa: E402
from sensor_msgs.msg import CameraInfo  # noqa: E402

from amr_vision.amr_vision_node import AmrVisionNode  # noqa: E402
from amr_vision.vision_utils import Detection2DItem  # noqa: E402


class Fixed:
    def __init__(self, bottom):
        self.det = Detection2DItem('rc_car', 0.9, 300.0, bottom - 40.0, 380.0, bottom)

    def detect(self, _image, _conf):
        return [self.det]


def counts(params, bottom, depth_mm):
    """(2D 검출 수, 3D 검출 수)."""
    args = [v for p in params for v in ('-p', p)]
    rclpy.init(args=['--ros-args', *args] if args else [])
    node = AmrVisionNode(detector=Fixed(bottom))
    try:
        node._on_camera_info(CameraInfo(k=[970., 0., 353., 0., 970., 354., 0., 0., 1.]))
        out = {}
        node.pub_2d.publish = lambda m: out.update(d2=len(m.detections))
        node.pub_3d.publish = lambda m: out.update(d3=len(m.detections))
        rgb = node.bridge.cv2_to_imgmsg(np.zeros((704, 704, 3), np.uint8), 'bgr8')
        depth = node.bridge.cv2_to_imgmsg(np.full((704, 704), depth_mm, np.uint16), '16UC1')
        node._on_synced(rgb, depth)
        return out['d2'], out['d3']
    finally:
        node.destroy_node()
        rclpy.shutdown()


LIMITS = ['max_distance_m:=2.5', 'roi:=[0.0, 0.61, 1.0, 1.0]']


@pytest.mark.parametrize('params, bottom, depth_mm, expected', [
    (LIMITS, 460.0, 2400, (1, 1)),   # 범위 안
    (LIMITS, 460.0, 2600, (0, 0)),   # 너무 멂
    (LIMITS, 400.0, 2000, (0, 0)),   # 바닥 ROI 위 (벽, 책상)
    (LIMITS, 704.0, 700, (1, 1)),    # 화면 맨 아래의 가까운 차
    (LIMITS, 460.0, 0, (1, 0)),      # Depth 가 비면 2D 만
    ([], 400.0, 6000, (1, 1)),       # 기본값은 제한 없음
])
def test_range_and_roi(params, bottom, depth_mm, expected):
    assert counts(params, bottom, depth_mm) == expected


def test_bad_roi_is_rejected():
    with pytest.raises(ValueError):
        rclpy.init(args=['--ros-args', '-p', 'roi:=[0.0, 0.9, 1.0, 0.5]'])
        try:
            AmrVisionNode(detector=object())
        finally:
            rclpy.shutdown()


def test_dummy_is_published_separately():
    """더미는 RC카 토픽에 섞이지 않고, RC카와 겹친 더미는 버린다."""
    class Scene:
        def __init__(self, *dets):
            self.dets = dets

        def detect(self, _image, _conf):
            return list(self.dets)

    car = Detection2DItem('rc_car', 0.9, 300.0, 420.0, 380.0, 460.0)
    dummy = Detection2DItem('dummy', 0.9, 450.0, 420.0, 530.0, 460.0)
    fake = Detection2DItem('dummy', 0.6, 305.0, 420.0, 380.0, 460.0)
    rclpy.init(args=['--ros-args', '-p', 'max_distance_m:=2.5'])
    node = AmrVisionNode(detector=Scene(car, dummy, fake))
    try:
        node._on_camera_info(CameraInfo(k=[970., 0., 353., 0., 970., 354., 0., 0., 1.]))
        out = {}
        for name in ('pub_2d', 'pub_3d', 'pub_dummy'):
            getattr(node, name).publish = lambda m, n=name: out.update({n: [
                d.results[0].hypothesis.class_id for d in m.detections]})
        for mm, dummies in ((2000, ['dummy']), (2600, [])):
            node._on_synced(
                node.bridge.cv2_to_imgmsg(np.zeros((704, 704, 3), np.uint8), 'bgr8'),
                node.bridge.cv2_to_imgmsg(np.full((704, 704), mm, np.uint16), '16UC1'))
            assert out['pub_dummy'] == dummies
            assert 'dummy' not in out['pub_2d'] + out['pub_3d']
    finally:
        node.destroy_node()
        rclpy.shutdown()
