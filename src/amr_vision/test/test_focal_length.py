"""focal_length_px 설정이 camera_info 의 초점거리를 바꾸고, 0 이면 그대로 두는지 확인."""

import os

os.environ.pop('ROS_DISCOVERY_SERVER', None)
os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
os.environ['ROS_DOMAIN_ID'] = '59'

import pytest  # noqa: E402
import rclpy  # noqa: E402
from sensor_msgs.msg import CameraInfo  # noqa: E402

from amr_vision.amr_vision_node import AmrVisionNode  # noqa: E402


@pytest.mark.parametrize('setting, expected', [('0.0', 570.0), ('970.0', 970.0)])
def test_focal_length(setting, expected):
    rclpy.init(args=['--ros-args', '-p', f'focal_length_px:={setting}'])
    node = AmrVisionNode(detector=object())
    try:
        node._on_camera_info(CameraInfo(k=[570., 0., 353., 0., 570., 354., 0., 0., 1.]))
        assert node.K[0, 0] == node.K[1, 1] == expected
        assert (node.K[0, 2], node.K[1, 2]) == (353.0, 354.0)
    finally:
        node.destroy_node()
        rclpy.shutdown()
