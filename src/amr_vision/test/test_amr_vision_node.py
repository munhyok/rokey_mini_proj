"""ROS 2 integration test for AmrVisionNode using synthetic RGB, Depth, and CameraInfo."""

import numpy as np
import rclpy
from sensor_msgs.msg import CameraInfo, Image
from vision_msgs.msg import Detection2DArray, Detection3DArray

from amr_vision.amr_vision_node import AmrVisionNode
from amr_vision.vision_core import Detection2DItem


class _MockDetector:
    def __init__(self) -> None:
        self.next_detections = []

    def detect(self, bgr_image: np.ndarray, conf_threshold: float):
        return list(self.next_detections)


def _make_bgr_image(stamp_sec: int, stamp_nsec: int, frame_id: str = 'oakd_rgb') -> Image:
    msg = Image()
    msg.header.stamp.sec = stamp_sec
    msg.header.stamp.nanosec = stamp_nsec
    msg.header.frame_id = frame_id
    msg.height = 480
    msg.width = 640
    msg.encoding = 'bgr8'
    msg.step = 640 * 3
    msg.data = np.zeros((480, 640, 3), dtype=np.uint8).tobytes()
    return msg


def _make_depth_image(stamp_sec: int, stamp_nsec: int, depth_mm: int = 2000) -> Image:
    msg = Image()
    msg.header.stamp.sec = stamp_sec
    msg.header.stamp.nanosec = stamp_nsec
    msg.header.frame_id = 'oakd_stereo'
    msg.height = 480
    msg.width = 640
    msg.encoding = '16UC1'
    msg.step = 640 * 2
    msg.data = np.full((480, 640), depth_mm, dtype=np.uint16).tobytes()
    return msg


def _make_camera_info() -> CameraInfo:
    msg = CameraInfo()
    msg.header.frame_id = 'oakd_rgb_camera_optical_frame'
    msg.height = 480
    msg.width = 640
    msg.k = [500.0, 0.0, 320.0, 0.0, 500.0, 240.0, 0.0, 0.0, 1.0]
    return msg


def test_amr_vision_node_sync_and_timestamp_preservation():
    rclpy.init()
    mock_det = _MockDetector()
    node = AmrVisionNode(detector=mock_det)
    helper = rclpy.create_node('test_amr_vision_helper')

    received_2d = []
    received_3d = []
    helper.create_subscription(Detection2DArray, '/rc_car/detection_2d', received_2d.append, 10)
    helper.create_subscription(Detection3DArray, '/rc_car/detection_3d', received_3d.append, 10)

    pub_info = helper.create_publisher(CameraInfo, '/robot4/oakd/stereo/camera_info', 10)
    pub_rgb = helper.create_publisher(Image, '/robot4/oakd/rgb/image_raw', 10)
    pub_depth = helper.create_publisher(Image, '/robot4/oakd/stereo/image_raw', 10)

    try:
        # 1. Send CameraInfo
        pub_info.publish(_make_camera_info())
        for _ in range(10):
            rclpy.spin_once(node, timeout_sec=0.02)
            rclpy.spin_once(helper, timeout_sec=0.02)

        # 2. Send frame with rc_car + dummy
        mock_det.next_detections = [
            Detection2DItem('dummy', 0.95, 10.0, 10.0, 80.0, 80.0, track_id=1),
            Detection2DItem('rc_car', 0.88, 370.0, 290.0, 470.0, 390.0, track_id=42),
        ]
        pub_rgb.publish(_make_bgr_image(123, 456000000))
        pub_depth.publish(_make_depth_image(123, 466000000, depth_mm=2000))  # 10ms slop < 30ms

        for _ in range(20):
            rclpy.spin_once(node, timeout_sec=0.02)
            rclpy.spin_once(helper, timeout_sec=0.02)
            if received_2d and received_3d:
                break

        assert len(received_2d) == 1
        assert len(received_2d[0].detections) == 1  # dummy filtered out
        assert received_2d[0].header.stamp.sec == 123
        assert received_2d[0].header.stamp.nanosec == 456000000

        assert len(received_3d) == 1
        assert received_3d[0].header.stamp.sec == 123
        assert received_3d[0].header.stamp.nanosec == 456000000
        pos = received_3d[0].detections[0].bbox.center.position
        assert abs(pos.x - 0.4) < 1e-3
        assert abs(pos.y - 0.4) < 1e-3
        assert abs(pos.z - 2.0) < 1e-3

        # 3. Send frame with NO detections -> Detection2DArray must still publish empty!
        mock_det.next_detections = []
        pub_rgb.publish(_make_bgr_image(124, 0))
        pub_depth.publish(_make_depth_image(124, 5000000, depth_mm=2000))

        for _ in range(20):
            rclpy.spin_once(node, timeout_sec=0.02)
            rclpy.spin_once(helper, timeout_sec=0.02)
            if len(received_2d) >= 2:
                break

        assert len(received_2d) == 2
        assert len(received_2d[1].detections) == 0
        assert received_2d[1].header.stamp.sec == 124
    finally:
        helper.destroy_node()
        node.destroy_node()
        rclpy.shutdown()
