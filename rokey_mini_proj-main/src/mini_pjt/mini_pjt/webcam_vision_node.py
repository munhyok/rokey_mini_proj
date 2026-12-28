"""Fixed webcam YOLO26n node (supports ROS image topic, USB device, or IP-cam URL)."""

import math
from pathlib import Path
import struct
import time
from typing import List, Optional, Sequence, Tuple

import cv2
from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped
import numpy as np
import rclpy
from rclpy.exceptions import ParameterUninitializedException
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, PointCloud2, PointField
from vision_msgs.msg import Detection2DArray

from mini_pjt.vision_utils import (
    DetectorBackend,
    UltralyticsDetector,
    build_detection_2d_array,
    resolve_weight_path,
    select_target_detections,
)


class WebcamVisionNode(Node):
    """Detects RC cars on fixed overhead/side webcam and publishes /webcam/detections."""

    def __init__(self, detector: Optional[DetectorBackend] = None) -> None:
        super().__init__('webcam_vision_node')

        self.declare_parameter('use_ros_topic', True)
        self.declare_parameter('image_topic', '/webcam/image_raw')
        self.declare_parameter('video_source', '/dev/video2')
        self.declare_parameter('fps', 10.0)
        self.declare_parameter('model_path', resolve_weight_path('webcam_yolo26n.pt'))
        self.declare_parameter('target_classes', ['rc_car', 'car'])
        self.declare_parameter('ignore_classes', ['dummy'])
        self.declare_parameter('conf_threshold', 0.70)
        self.declare_parameter('detections_topic', '/webcam/detections')
        self.declare_parameter('debug_image_topic', '/webcam/debug_image')
        self.declare_parameter('roi_polygon', rclpy.Parameter.Type.DOUBLE_ARRAY)
        self.declare_parameter('homography_matrix', rclpy.Parameter.Type.DOUBLE_ARRAY)
        self.declare_parameter('show_dummy_debug', True)
        self.declare_parameter('max_car_area_ratio', 0.025)

        self.target_classes = list(self.get_parameter('target_classes').value)
        self.ignore_classes = list(self.get_parameter('ignore_classes').value)
        self.conf_threshold = float(self.get_parameter('conf_threshold').value)
        self.roi_polygon: List[float] = self._get_float_list_param('roi_polygon')
        h_vals = self._get_float_list_param('homography_matrix')
        self.homography: Optional[np.ndarray] = (
            np.array(h_vals, dtype=np.float64).reshape(3, 3) if len(h_vals) == 9 else None
        )
        self.show_dummy_debug = bool(self.get_parameter('show_dummy_debug').value)
        self.max_car_area_ratio = float(self.get_parameter('max_car_area_ratio').value)

        if detector is not None:
            self.detector = detector
        else:
            model_path = str(self.get_parameter('model_path').value)
            self.get_logger().info(f'Loading webcam YOLO model: {model_path}')
            self.detector = UltralyticsDetector(model_path=model_path, tracker_cfg='')

        self.bridge = CvBridge()
        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.pub_det = self.create_publisher(
            Detection2DArray,
            str(self.get_parameter('detections_topic').value),
            reliable_qos,
        )
        debug_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.pub_debug = self.create_publisher(
            Image,
            str(self.get_parameter('debug_image_topic').value),
            debug_qos,
        )
        point_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.pub_webcam_point = self.create_publisher(
            PointStamped, '/rc_car/webcam_point', point_qos
        )
        self.pub_dummy_cloud = self.create_publisher(
            PointCloud2, '/dummy/obstacles', point_qos
        )
        self._last_dummy_pub_time = 0.0

        self.cap: Optional[cv2.VideoCapture] = None
        if bool(self.get_parameter('use_ros_topic').value):
            topic = str(self.get_parameter('image_topic').value)
            self.create_subscription(Image, topic, self._on_image, sensor_qos)
            self.get_logger().info(f'webcam_vision_node subscribing to {topic}')
        else:
            src = str(self.get_parameter('video_source').value)
            source_arg = self._resolve_video_source(src)
            self.cap = cv2.VideoCapture(source_arg)
            period = 1.0 / max(1.0, float(self.get_parameter('fps').value))
            self.create_timer(period, self._on_timer)
            self.get_logger().info(f'webcam_vision_node capturing from {source_arg}')

    def _get_float_list_param(self, name: str) -> List[float]:
        try:
            val = self.get_parameter(name).value
            return [float(x) for x in val] if val is not None else []
        except ParameterUninitializedException:
            return []

    def _resolve_video_source(self, src: str):
        if src != 'auto':
            return int(src) if src.isdigit() else src
        v4l_root = Path('/sys/class/video4linux')
        if v4l_root.exists():
            candidates = sorted(
                v4l_root.glob('video*'),
                key=lambda p: int(p.name.replace('video', ''))
                if p.name.replace('video', '').isdigit()
                else 999,
            )
            # Prefer external USB camera (skip built-in HP Wide Vision camera)
            for dev in candidates:
                name_file = dev / 'name'
                name = name_file.read_text(errors='ignore').strip() if name_file.exists() else ''
                if 'HP Wide Vision' in name:
                    continue
                dev_path = f'/dev/{dev.name}'
                cap = cv2.VideoCapture(dev_path)
                ok = cap.isOpened()
                cap.release()
                if ok:
                    self.get_logger().info(f'Auto-detected USB webcam: {dev_path} ({name})')
                    return dev_path
        return '/dev/video0'

    def _on_image(self, msg: Image) -> None:
        bgr = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        self._process_frame(bgr, msg.header.stamp, msg.header.frame_id or 'webcam_frame')

    def _on_timer(self) -> None:
        if self.cap is None or not self.cap.isOpened():
            return
        ok, frame = self.cap.read()
        if not ok:
            return
        self._process_frame(frame, self.get_clock().now().to_msg(), 'webcam_frame')

    def _get_roi_points(self, width: int, height: int) -> Optional[np.ndarray]:
        if len(self.roi_polygon) < 6 or len(self.roi_polygon) % 2 != 0:
            return None
        pts = np.array(self.roi_polygon, dtype=np.float64).reshape(-1, 2)
        if np.all((pts >= 0.0) & (pts <= 1.0)):
            pts[:, 0] *= float(width)
            pts[:, 1] *= float(height)
        return pts.astype(np.int32)

    @staticmethod
    def _build_dummy_pointcloud(
        centers_xy: List[Tuple[float, float]], stamp, radius: float = 0.20
    ) -> PointCloud2:
        pts_bytes = bytearray()
        count = 0
        for cx, cy in centers_xy:
            for k in range(8):
                ang = (2.0 * math.pi * k) / 8.0
                px = cx + radius * math.cos(ang)
                py = cy + radius * math.sin(ang)
                pts_bytes.extend(struct.pack('<fff', px, py, 0.20))
                count += 1
        cloud = PointCloud2()
        cloud.header.stamp = stamp
        cloud.header.frame_id = 'map'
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

    @staticmethod
    def _pixel_to_map(u: float, v: float, homography: np.ndarray) -> Optional[Tuple[float, float]]:
        vec = homography @ np.array([float(u), float(v), 1.0], dtype=np.float64)
        if abs(vec[2]) < 1e-6:
            return None
        return float(vec[0] / vec[2]), float(vec[1] / vec[2])

    @staticmethod
    def _inside_roi(det, roi_pts: Optional[np.ndarray]) -> bool:
        if roi_pts is None:
            return True
        cx = 0.5 * (det.x1 + det.x2)
        by = det.y2  # bottom-center on floor plane
        return cv2.pointPolygonTest(roi_pts, (float(cx), float(by)), False) >= 0

    def _process_frame(self, bgr, stamp, frame_id: str) -> None:
        h, w = bgr.shape[:2]
        roi_pts = self._get_roi_points(w, h)
        raw = self.detector.detect(bgr, self.conf_threshold)
        raw_in_roi = [d for d in raw if self._inside_roi(d, roi_pts)]

        img_area = float(w * h)
        raw_filtered = [
            d for d in raw_in_roi
            if d.class_name.strip().lower() not in {c.strip().lower() for c in self.target_classes}
            or (self.max_car_area_ratio <= 0.0 or (d.area / img_area) <= self.max_car_area_ratio)
        ]

        targets, primary, _ = select_target_detections(
            raw_filtered, target_classes=self.target_classes, ignore_classes=self.ignore_classes
        )
        self.pub_det.publish(build_detection_2d_array(targets, stamp, frame_id))

        if primary is not None and self.homography is not None:
            map_xy = self._pixel_to_map(
                0.5 * (primary.x1 + primary.x2), primary.y2, self.homography
            )
            if map_xy is not None:
                pt = PointStamped()
                pt.header.stamp = stamp
                pt.header.frame_id = 'map'
                pt.point.x = map_xy[0]
                pt.point.y = map_xy[1]
                pt.point.z = 0.0
                self.pub_webcam_point.publish(pt)

        if self.homography is not None:
            now_mono = time.monotonic()
            if now_mono - self._last_dummy_pub_time >= 0.5:  # 2 Hz low-bandwidth update
                self._last_dummy_pub_time = now_mono
                ignore_set = {c.strip().lower() for c in self.ignore_classes}
                dummy_pts: List[Tuple[float, float]] = []
                for det in raw_in_roi:
                    if det.class_name.strip().lower() in ignore_set:
                        xy = self._pixel_to_map(
                            0.5 * (det.x1 + det.x2), det.y2, self.homography
                        )
                        if xy is not None:
                            dummy_pts.append(xy)
                if dummy_pts:
                    self.pub_dummy_cloud.publish(
                        self._build_dummy_pointcloud(dummy_pts, stamp)
                    )

        if self.pub_debug.get_subscription_count() == 0:
            return

        vis = bgr.copy()
        if roi_pts is not None:
            cv2.polylines(vis, [roi_pts], isClosed=True, color=(255, 255, 0), thickness=2)

        if self.show_dummy_debug:
            ignore_set = {c.strip().lower() for c in self.ignore_classes}
            for det in raw_in_roi:
                if det.class_name.strip().lower() in ignore_set:
                    cv2.rectangle(
                        vis,
                        (int(det.x1), int(det.y1)),
                        (int(det.x2), int(det.y2)),
                        (0, 165, 255),
                        2,
                    )
                    cv2.putText(
                        vis,
                        f'{det.class_name} {det.confidence:.2f}',
                        (int(det.x1), max(16, int(det.y1) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 165, 255),
                        2,
                    )

        for det in targets:
            cv2.rectangle(
                vis,
                (int(det.x1), int(det.y1)),
                (int(det.x2), int(det.y2)),
                (0, 255, 0),
                2,
            )
            cv2.putText(
                vis,
                f'{det.class_name} {det.confidence:.2f}',
                (int(det.x1), max(16, int(det.y1) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )
        dbg = self.bridge.cv2_to_imgmsg(vis, encoding='bgr8')
        dbg.header.stamp = stamp
        dbg.header.frame_id = frame_id
        self.pub_debug.publish(dbg)

    def destroy_node(self) -> bool:
        if self.cap is not None:
            self.cap.release()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WebcamVisionNode()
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
