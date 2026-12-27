"""OAK-D RGB+Depth synchronized YOLO26s + ByteTrack + 3D projection node (amr_vision_node)."""

import time
from typing import List, Optional, Tuple

import cv2
from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from vision_msgs.msg import Detection2DArray, Detection3DArray

from amr_vision.vision_utils import (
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


class AmrVisionNode(Node):
    """Synchronizes OAK-D RGB + Depth and publishes /rc_car/detection_2d and /rc_car/detection_3d."""

    def __init__(self, detector: Optional[DetectorBackend] = None) -> None:
        super().__init__('amr_vision_node')

        self.declare_parameter('robot_namespace', '/robot4')
        self.declare_parameter('use_compressed', True)
        self.declare_parameter('camera_info_subtopic', 'oakd/rgb/camera_info')
        self.declare_parameter('model_path', resolve_weight_path('amr_yolo26s_best.pt'))
        self.declare_parameter('target_classes', ['rc_car', 'car'])
        self.declare_parameter('ignore_classes', ['dummy'])
        self.declare_parameter('conf_threshold', 0.40)
        self.declare_parameter('sync_slop', 0.10)
        self.declare_parameter('patch_ratio', 0.40)
        self.declare_parameter('lost_reset_frames', 15)
        self.declare_parameter('device', '')

        ns = str(self.get_parameter('robot_namespace').value).strip().rstrip('/')
        if ns and not ns.startswith('/'):
            ns = '/' + ns
        use_comp = bool(self.get_parameter('use_compressed').value)
        info_sub = str(self.get_parameter('camera_info_subtopic').value).lstrip('/')
        rgb_topic = (
            f'{ns}/oakd/rgb/image_raw/compressed'
            if use_comp
            else f'{ns}/oakd/rgb/image_raw'
        )
        depth_topic = f'{ns}/oakd/stereo/image_raw'
        info_topic = f'{ns}/{info_sub}'

        self.target_classes = list(self.get_parameter('target_classes').value)
        self.ignore_classes = list(self.get_parameter('ignore_classes').value)
        self.conf_threshold = float(self.get_parameter('conf_threshold').value)
        self.patch_ratio = float(self.get_parameter('patch_ratio').value)
        self.lost_reset_frames = int(self.get_parameter('lost_reset_frames').value)

        if detector is not None:
            self.detector = detector
        else:
            model_path = str(self.get_parameter('model_path').value)
            device = str(self.get_parameter('device').value).strip() or None
            self.get_logger().info(
                f'Loading AMR OAK-D YOLO model: {model_path} (device={device or "auto"})'
            )
            self.detector = UltralyticsDetector(model_path=model_path, device=device)

        self.bridge = CvBridge()
        self.K: Optional[np.ndarray] = None
        self.camera_frame_id: Optional[str] = None
        self.active_track_id: Optional[int] = None
        self.missing_frames = 0
        self._frame_count = 0
        self._fps_t0 = time.monotonic()

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        output_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.pub_2d = self.create_publisher(
            Detection2DArray, '/rc_car/detection_2d', output_qos
        )
        self.pub_3d = self.create_publisher(
            Detection3DArray, '/rc_car/detection_3d', output_qos
        )
        self.pub_debug = self.create_publisher(
            Image, '/rc_car/debug_image', output_qos
        )
        self.create_subscription(
            CameraInfo, info_topic, self._on_camera_info, sensor_qos
        )

        rgb_type = CompressedImage if use_comp else Image
        self.sub_rgb = Subscriber(self, rgb_type, rgb_topic, qos_profile=sensor_qos)
        self.sub_depth = Subscriber(self, Image, depth_topic, qos_profile=sensor_qos)
        self.sync = ApproximateTimeSynchronizer(
            [self.sub_rgb, self.sub_depth],
            queue_size=3,
            slop=float(self.get_parameter('sync_slop').value),
        )
        self.sync.registerCallback(self._on_synced)
        self.get_logger().info(
            f'amr_vision_node ready | rgb={rgb_topic} depth={depth_topic} info={info_topic}'
        )

    def _on_camera_info(self, msg: CameraInfo) -> None:
        if self.K is None:
            self.K = np.array(msg.k, dtype=np.float64).reshape((3, 3))
            self.camera_frame_id = msg.header.frame_id or None

    def _on_synced(self, rgb_msg, depth_msg: Image) -> None:
        proc_t0 = time.monotonic()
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
        frame_id = (
            rgb_msg.header.frame_id
            or self.camera_frame_id
            or 'oakd_rgb_camera_optical_frame'
        )
        # Always publish 2D (empty array when undetected, per architecture spec)
        self.pub_2d.publish(build_detection_2d_array(targets, stamp, frame_id))

        det3d_items: List[Detection3DItem] = []
        if targets and self.K is not None:
            rgb_shape: Tuple[int, int] = (bgr.shape[0], bgr.shape[1])
            for det in targets:
                item = localize_detection_3d(
                    det, depth, self.K, patch_ratio=self.patch_ratio, rgb_shape=rgb_shape
                )
                if item is not None:
                    det3d_items.append(item)
        self.pub_3d.publish(
            build_detection_3d_array(det3d_items, stamp, self.camera_frame_id or frame_id)
        )

        if self.pub_debug.get_subscription_count() > 0:
            self._publish_debug(bgr, det3d_items, targets, rgb_msg.header)

        self._log_perf(proc_t0)

    def _publish_debug(
        self,
        bgr: np.ndarray,
        det3d_items: List[Detection3DItem],
        targets,
        header,
    ) -> None:
        vis = bgr.copy()
        item_by_box = {(d.detection_2d.x1, d.detection_2d.y1): d for d in det3d_items}
        for det in targets:
            p1 = (int(det.x1), int(det.y1))
            p2 = (int(det.x2), int(det.y2))
            cv2.rectangle(vis, p1, p2, (0, 255, 0), 2)
            label = f'{det.class_name} {det.confidence:.2f}'
            d3 = item_by_box.get((det.x1, det.y1))
            if d3 is not None:
                label += f' Z={d3.z:.2f}m'
            cv2.putText(
                vis,
                label,
                (p1[0], max(18, p1[1] - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0),
                2,
            )
        msg = self.bridge.cv2_to_imgmsg(vis, encoding='bgr8')
        msg.header = header
        self.pub_debug.publish(msg)

    def _log_perf(self, proc_t0: float) -> None:
        self._frame_count += 1
        now = time.monotonic()
        elapsed = now - self._fps_t0
        if elapsed < 2.0:
            return
        fps = self._frame_count / elapsed
        proc_ms = (now - proc_t0) * 1000.0
        self.get_logger().info(f'Perf: {fps:.1f} FPS | proc={proc_ms:.1f}ms')
        self._frame_count = 0
        self._fps_t0 = now


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AmrVisionNode()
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
