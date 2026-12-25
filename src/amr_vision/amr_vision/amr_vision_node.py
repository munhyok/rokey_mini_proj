"""ROS 2 node for synchronized OAK-D RGB + Depth YOLO detection and 3D localization."""

from pathlib import Path
from typing import List, Optional, Tuple

from cv_bridge import CvBridge
from message_filters import ApproximateTimeSynchronizer, Subscriber
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from vision_msgs.msg import (
    Detection2D,
    Detection2DArray,
    Detection3D,
    Detection3DArray,
    ObjectHypothesisWithPose,
)

from amr_vision.vision_core import (
    Detection2DItem,
    Detection3DItem,
    DetectorBackend,
    UltralyticsDetector,
    decode_compressed_bgr,
    draw_debug_overlay,
    localize_detection_3d,
    select_target_detections,
)


def _default_weights_path() -> str:
    """Resolve packaged weights/best.pt in both source and installed share layouts."""
    source_candidate = Path(__file__).resolve().parent.parent / 'weights' / 'best.pt'
    if source_candidate.exists():
        return str(source_candidate)
    try:
        from ament_index_python.packages import get_package_share_directory

        share_candidate = Path(get_package_share_directory('amr_vision')) / 'weights' / 'best.pt'
        if share_candidate.exists():
            return str(share_candidate)
    except Exception:
        pass
    return str(source_candidate)


def _resolve_ns_topic(robot_namespace: str, explicit_topic: str, suffix: str) -> str:
    if explicit_topic:
        return explicit_topic
    ns = robot_namespace.strip().rstrip('/')
    if ns and not ns.startswith('/'):
        ns = '/' + ns
    return f'{ns}{suffix}' if ns else suffix


class AmrVisionNode(Node):
    """Synchronizes OAK-D RGB + Depth, runs YOLO, and publishes 2D/3D target detections."""

    def __init__(self, detector: Optional[DetectorBackend] = None) -> None:
        super().__init__('amr_vision_node')

        self.declare_parameter('robot_namespace', '/robot4')
        self.declare_parameter('rgb_topic', '')
        self.declare_parameter('depth_topic', '')
        self.declare_parameter('camera_info_topic', '')
        self.declare_parameter('use_compressed', False)
        self.declare_parameter('model_path', _default_weights_path())
        self.declare_parameter('target_class', 'rc_car')
        self.declare_parameter('ignore_classes', ['dummy'])
        self.declare_parameter('conf_threshold', 0.40)
        self.declare_parameter('tracker_cfg', 'bytetrack.yaml')
        self.declare_parameter('imgsz', 640)
        self.declare_parameter('device', '')
        self.declare_parameter('disable_cudnn', True)
        self.declare_parameter('sync_queue_size', 10)
        self.declare_parameter('sync_slop', 0.03)
        self.declare_parameter('patch_ratio', 0.40)
        self.declare_parameter('min_depth_m', 0.15)
        self.declare_parameter('max_depth_m', 8.0)
        self.declare_parameter('lost_reset_frames', 15)
        self.declare_parameter('publish_debug_image', True)
        self.declare_parameter('detection_2d_topic', '/rc_car/detection_2d')
        self.declare_parameter('detection_3d_topic', '/rc_car/detection_3d')
        self.declare_parameter('debug_image_topic', '/amr_vision/debug_image')

        ns = str(self.get_parameter('robot_namespace').value)
        use_compressed = bool(self.get_parameter('use_compressed').value)
        rgb_suffix = '/oakd/rgb/image_raw/compressed' if use_compressed else '/oakd/rgb/image_raw'
        self.rgb_topic = _resolve_ns_topic(ns, str(self.get_parameter('rgb_topic').value), rgb_suffix)
        self.use_compressed = use_compressed or self.rgb_topic.endswith('/compressed')
        self.depth_topic = _resolve_ns_topic(
            ns, str(self.get_parameter('depth_topic').value), '/oakd/stereo/image_raw'
        )
        self.camera_info_topic = _resolve_ns_topic(
            ns, str(self.get_parameter('camera_info_topic').value), '/oakd/stereo/camera_info'
        )

        self.target_class = str(self.get_parameter('target_class').value)
        self.ignore_classes = list(self.get_parameter('ignore_classes').value)
        self.conf_threshold = float(self.get_parameter('conf_threshold').value)
        self.patch_ratio = float(self.get_parameter('patch_ratio').value)
        self.min_depth_m = float(self.get_parameter('min_depth_m').value)
        self.max_depth_m = float(self.get_parameter('max_depth_m').value)
        self.lost_reset_frames = int(self.get_parameter('lost_reset_frames').value)
        self.publish_debug_image = bool(self.get_parameter('publish_debug_image').value)

        if detector is not None:
            self.detector = detector
        else:
            model_path = str(self.get_parameter('model_path').value)
            self.get_logger().info(f'Loading YOLO model: {model_path}')
            self.detector = UltralyticsDetector(
                model_path=model_path,
                tracker_cfg=str(self.get_parameter('tracker_cfg').value),
                imgsz=int(self.get_parameter('imgsz').value),
                device=str(self.get_parameter('device').value).strip() or None,
                disable_cudnn=bool(self.get_parameter('disable_cudnn').value),
            )

        self.bridge = CvBridge()
        self.K: Optional[np.ndarray] = None
        self.camera_info_shape: Optional[Tuple[int, int]] = None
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

        self.pub_det_2d = self.create_publisher(
            Detection2DArray,
            str(self.get_parameter('detection_2d_topic').value),
            reliable_qos,
        )
        self.pub_det_3d = self.create_publisher(
            Detection3DArray,
            str(self.get_parameter('detection_3d_topic').value),
            reliable_qos,
        )
        self.pub_debug = (
            self.create_publisher(
                Image,
                str(self.get_parameter('debug_image_topic').value),
                sensor_qos,
            )
            if self.publish_debug_image
            else None
        )

        self.create_subscription(CameraInfo, self.camera_info_topic, self._on_camera_info, reliable_qos)

        rgb_msg_type = CompressedImage if self.use_compressed else Image
        self.sub_rgb = Subscriber(self, rgb_msg_type, self.rgb_topic, qos_profile=sensor_qos)
        self.sub_depth = Subscriber(self, Image, self.depth_topic, qos_profile=sensor_qos)
        self.sync = ApproximateTimeSynchronizer(
            [self.sub_rgb, self.sub_depth],
            queue_size=int(self.get_parameter('sync_queue_size').value),
            slop=float(self.get_parameter('sync_slop').value),
        )
        self.sync.registerCallback(self._on_synced_frames)

        self.get_logger().info(
            f'amr_vision_node ready: rgb={self.rgb_topic}, depth={self.depth_topic}, '
            f'camera_info={self.camera_info_topic}'
        )

    def _on_camera_info(self, msg: CameraInfo) -> None:
        if self.K is None:
            self.K = np.array(msg.k, dtype=np.float64).reshape((3, 3))
            if msg.height > 0 and msg.width > 0:
                self.camera_info_shape = (int(msg.height), int(msg.width))
            self.camera_frame_id = msg.header.frame_id or None
            self.get_logger().info(
                f'CameraInfo locked: fx={self.K[0, 0]:.1f}, fy={self.K[1, 1]:.1f}, '
                f'cx={self.K[0, 2]:.1f}, cy={self.K[1, 2]:.1f}, frame={self.camera_frame_id}'
            )

    def _decode_rgb(self, msg) -> Optional[np.ndarray]:
        if isinstance(msg, CompressedImage):
            return decode_compressed_bgr(bytes(msg.data))
        return self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

    def _on_synced_frames(self, rgb_msg, depth_msg: Image) -> None:
        bgr = self._decode_rgb(rgb_msg)
        if bgr is None:
            self.get_logger().warning('Failed to decode synchronized RGB frame.')
            return

        depth_img = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding='passthrough')
        raw_detections = self.detector.detect(bgr, self.conf_threshold)
        targets, primary, next_tid = select_target_detections(
            raw_detections,
            target_class=self.target_class,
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

        # Always preserve the original RGB capture timestamp (NODE_ARCHITECTURE.md rule 4).
        rgb_stamp = rgb_msg.header.stamp
        frame_id = rgb_msg.header.frame_id or self.camera_frame_id or 'oakd_rgb_camera_optical_frame'

        det2d_msg = self._build_detection_2d_array(targets, rgb_stamp, frame_id)
        self.pub_det_2d.publish(det2d_msg)

        det3d_items: List[Detection3DItem] = []
        if targets and self.K is not None:
            rgb_shape = (bgr.shape[0], bgr.shape[1])
            for det in targets:
                item = localize_detection_3d(
                    det=det,
                    depth_image=depth_img,
                    K=self.K,
                    patch_ratio=self.patch_ratio,
                    min_depth_m=self.min_depth_m,
                    max_depth_m=self.max_depth_m,
                    rgb_shape=rgb_shape,
                    camera_info_shape=self.camera_info_shape,
                )
                if item is not None:
                    det3d_items.append(item)

            if det3d_items:
                det3d_frame = self.camera_frame_id or frame_id
                det3d_msg = self._build_detection_3d_array(det3d_items, rgb_stamp, det3d_frame)
                self.pub_det_3d.publish(det3d_msg)

        if self.pub_debug is not None:
            vis = draw_debug_overlay(bgr, targets, det3d_items, primary_det=primary)
            debug_msg = self.bridge.cv2_to_imgmsg(vis, encoding='bgr8')
            debug_msg.header.stamp = rgb_stamp
            debug_msg.header.frame_id = frame_id
            self.pub_debug.publish(debug_msg)

    @staticmethod
    def _build_detection_2d_array(
        detections: List[Detection2DItem], stamp, frame_id: str
    ) -> Detection2DArray:
        arr = Detection2DArray()
        arr.header.stamp = stamp
        arr.header.frame_id = frame_id
        for det in detections:
            msg = Detection2D()
            msg.header.stamp = stamp
            msg.header.frame_id = frame_id
            msg.id = str(det.track_id) if det.track_id is not None else ''
            msg.bbox.center.position.x = float(det.center_x)
            msg.bbox.center.position.y = float(det.center_y)
            msg.bbox.center.theta = 0.0
            msg.bbox.size_x = float(det.width)
            msg.bbox.size_y = float(det.height)

            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = det.class_name
            hyp.hypothesis.score = float(det.confidence)
            msg.results.append(hyp)
            arr.detections.append(msg)
        return arr

    @staticmethod
    def _build_detection_3d_array(
        detections: List[Detection3DItem], stamp, frame_id: str
    ) -> Detection3DArray:
        arr = Detection3DArray()
        arr.header.stamp = stamp
        arr.header.frame_id = frame_id
        for item in detections:
            det = item.detection_2d
            msg = Detection3D()
            msg.header.stamp = stamp
            msg.header.frame_id = frame_id
            msg.id = str(det.track_id) if det.track_id is not None else ''
            msg.bbox.center.position.x = float(item.x)
            msg.bbox.center.position.y = float(item.y)
            msg.bbox.center.position.z = float(item.z)
            msg.bbox.center.orientation.w = 1.0
            msg.bbox.size.x = float(item.size_x)
            msg.bbox.size.y = float(item.size_y)
            msg.bbox.size.z = float(item.size_z)

            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = det.class_name
            hyp.hypothesis.score = float(det.confidence)
            hyp.pose.pose = msg.bbox.center
            msg.results.append(hyp)
            arr.detections.append(msg)
        return arr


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
