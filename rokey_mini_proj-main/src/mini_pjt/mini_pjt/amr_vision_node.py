"""AMR OAK-D RGB+Depth synchronized YOLO26s node for solo mission."""

import math
import struct
import time
from typing import List, Optional, Tuple

from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2, PointField
from vision_msgs.msg import Detection2DArray, Detection3DArray

from mini_pjt.vision_utils import (
    Detection3DItem,
    DetectorBackend,
    UltralyticsDetector,
    build_detection_2d_array,
    build_detection_3d_array,
    decode_compressed_bgr,
    localize_detection_3d,
    resolve_weight_path,
    select_target_detections,
)


class SoloAmrVisionNode(Node):
    """Synchronizes OAK-D RGB + Depth and publishes /rc_car/detection_2d and 3d."""

    def __init__(self, detector: Optional[DetectorBackend] = None) -> None:
        super().__init__('amr_vision_node')

        self.declare_parameter('robot_namespace', '/robot4')
        self.declare_parameter('use_compressed', False)
        self.declare_parameter('model_path', resolve_weight_path('amr_yolo26s_best.pt'))
        self.declare_parameter('target_classes', ['rc_car', 'car'])
        self.declare_parameter('ignore_classes', ['dummy'])
        self.declare_parameter('conf_threshold', 0.40)
        self.declare_parameter('sync_slop', 0.1)
        self.declare_parameter('patch_ratio', 0.40)
        self.declare_parameter('lost_reset_frames', 15)
        self.declare_parameter('camera_info_subtopic', 'oakd/rgb/camera_info')

        ns = str(self.get_parameter('robot_namespace').value).strip().rstrip('/')
        if ns and not ns.startswith('/'):
            ns = '/' + ns
        use_comp = bool(self.get_parameter('use_compressed').value)
        info_sub = str(self.get_parameter('camera_info_subtopic').value).lstrip('/')
        rgb_topic = f'{ns}/oakd/rgb/image_raw/compressed' if use_comp else f'{ns}/oakd/rgb/image_raw'
        depth_topic = f'{ns}/oakd/stereo/image_raw'
        info_topic = f'{ns}/{info_sub}'

        self.target_classes = list(self.get_parameter('target_classes').value)
        self.ignore_classes = list(self.get_parameter('ignore_classes').value)
        self.conf_threshold = float(self.get_parameter('conf_threshold').value)
        self.patch_ratio = float(self.get_parameter('patch_ratio').value)
        self.lost_reset_frames = int(self.get_parameter('lost_reset_frames').value)
        self.use_compressed = use_comp

        if detector is not None:
            self.detector = detector
        else:
            model_path = str(self.get_parameter('model_path').value)
            self.get_logger().info(f'Loading AMR OAK-D YOLO model: {model_path}')
            self.detector = UltralyticsDetector(model_path=model_path)

        self.bridge = CvBridge()
        self.K: Optional[np.ndarray] = None
        self.camera_frame_id: Optional[str] = None
        self.active_track_id: Optional[int] = None
        self.missing_frames = 0

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        self.pub_2d = self.create_publisher(Detection2DArray, '/rc_car/detection_2d', reliable_qos)
        self.pub_3d = self.create_publisher(Detection3DArray, '/rc_car/detection_3d', reliable_qos)
        dummy_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.pub_dummy_cloud = self.create_publisher(PointCloud2, '/dummy/obstacles_amr', dummy_qos)
        self._last_dummy_pub_time = 0.0
        self.create_subscription(CameraInfo, info_topic, self._on_camera_info, sensor_qos)

        rgb_type = CompressedImage if use_comp else Image
        self.sub_rgb = Subscriber(self, rgb_type, rgb_topic, qos_profile=sensor_qos)
        self.sub_depth = Subscriber(self, Image, depth_topic, qos_profile=sensor_qos)
        self.sync = ApproximateTimeSynchronizer(
            [self.sub_rgb, self.sub_depth],
            queue_size=3,
            slop=float(self.get_parameter('sync_slop').value),
        )
        self.sync.registerCallback(self._on_synced)

    def _on_camera_info(self, msg: CameraInfo) -> None:
        if self.K is None:
            self.K = np.array(msg.k, dtype=np.float64).reshape((3, 3))
            self.camera_frame_id = msg.header.frame_id or None

    def _on_synced(self, rgb_msg, depth_msg: Image) -> None:
        bgr = (
            decode_compressed_bgr(bytes(rgb_msg.data))
            if isinstance(rgb_msg, CompressedImage)
            else self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding='bgr8')
        )
        if bgr is None:
            return

        depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        raw = self.detector.detect(bgr, self.conf_threshold)
        targets, primary, next_tid = select_target_detections(
            raw,
            target_classes=self.target_classes,
            ignore_classes=self.ignore_classes,
            active_track_id=self.active_track_id,
        )

        if primary is not None:
            self.active_track_id = next_tid
            self.missing_frames = 0
        else:
            self.missing_frames += 1
            if self.missing_frames >= self.lost_reset_frames:
                self.active_track_id = None

        stamp = rgb_msg.header.stamp
        frame_id = rgb_msg.header.frame_id or self.camera_frame_id or 'oakd_rgb_camera_optical_frame'
        self.pub_2d.publish(build_detection_2d_array(targets, stamp, frame_id))

        if targets and self.K is not None:
            rgb_shape: Tuple[int, int] = (bgr.shape[0], bgr.shape[1])
            det3d_items: List[Detection3DItem] = []
            for det in targets:
                item = localize_detection_3d(
                    det, depth, self.K, patch_ratio=self.patch_ratio, rgb_shape=rgb_shape
                )
                if item is not None:
                    det3d_items.append(item)
            if det3d_items:
                self.pub_3d.publish(
                    build_detection_3d_array(det3d_items, stamp, self.camera_frame_id or frame_id)
                )

        # Publish AMR-detected low dummy obstacles (2 Hz) for Nav2 costmap avoidance
        if self.K is not None:
            now_mono = time.monotonic()
            if now_mono - self._last_dummy_pub_time >= 0.5:
                self._last_dummy_pub_time = now_mono
                ignore_set = {c.strip().lower() for c in self.ignore_classes}
                rgb_shape = (bgr.shape[0], bgr.shape[1])
                dummy_items: List[Detection3DItem] = []
                for det in raw:
                    if det.class_name.strip().lower() in ignore_set:
                        item = localize_detection_3d(
                            det, depth, self.K, patch_ratio=self.patch_ratio, rgb_shape=rgb_shape
                        )
                        if item is not None:
                            dummy_items.append(item)
                if dummy_items:
                    cam_frame = self.camera_frame_id or frame_id
                    self.pub_dummy_cloud.publish(
                        self._build_dummy_pointcloud_cam(dummy_items, stamp, cam_frame)
                    )

    @staticmethod
    def _build_dummy_pointcloud_cam(
        items: List[Detection3DItem], stamp, frame_id: str, radius: float = 0.20
    ) -> PointCloud2:
        """Build horizontal ring PointCloud2 in camera optical frame (X right, Y down, Z forward)."""
        pts_bytes = bytearray()
        count = 0
        for item in items:
            for k in range(8):
                ang = (2.0 * math.pi * k) / 8.0
                px = item.x + radius * math.cos(ang)
                pz = item.z + radius * math.sin(ang)
                pts_bytes.extend(struct.pack('<fff', px, item.y, pz))
                count += 1
        cloud = PointCloud2()
        cloud.header.stamp = stamp
        cloud.header.frame_id = frame_id
        cloud.height = 1
        cloud.width = count
        cloud.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        ]
        cloud.is_bigendian = False
        cloud.point_step = 12
        cloud.row_step = 12 * count
        cloud.is_dense = True
        cloud.data = bytes(pts_bytes)
        return cloud


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SoloAmrVisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
