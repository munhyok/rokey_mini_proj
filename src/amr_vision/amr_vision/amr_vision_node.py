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
    box_iou,
    build_detection_2d_array,
    build_detection_3d_array,
    decode_compressed_bgr,
    inside_roi,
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
        # RC카는 아니지만 피해 갈 물체. /dummy/detection_3d 로 따로 발행
        self.declare_parameter('obstacle_classes', ['dummy'])
        self.declare_parameter('conf_threshold', 0.40)
        self.declare_parameter('sync_slop', 0.10)
        self.declare_parameter('patch_ratio', 0.40)
        self.declare_parameter('lost_reset_frames', 15)
        # 0 이면 camera_info 값 사용. camera_info 의 초점거리가 틀릴 때만 실측값(px)을 지정
        self.declare_parameter('focal_length_px', 0.0)
        # 이보다 먼 검출은 버림 (Depth 기준 m, 0 = 제한 없음)
        self.declare_parameter('max_distance_m', 0.0)
        # bbox 하단 중앙이 있어야 하는 영역. 영상 크기에 대한 비율 (왼쪽, 위, 오른쪽, 아래)
        self.declare_parameter('roi', [0.0, 0.0, 1.0, 1.0])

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
        self.obstacle_classes = {c.lower() for c in self.get_parameter('obstacle_classes').value}
        self.conf_threshold = float(self.get_parameter('conf_threshold').value)
        self.patch_ratio = float(self.get_parameter('patch_ratio').value)
        self.max_distance_m = float(self.get_parameter('max_distance_m').value)
        self.roi = tuple(float(v) for v in self.get_parameter('roi').value)
        if len(self.roi) != 4 or not (0 <= self.roi[0] < self.roi[2] <= 1
                                      and 0 <= self.roi[1] < self.roi[3] <= 1):
            raise ValueError(f'roi 는 0~1 비율 (왼쪽, 위, 오른쪽, 아래) 이어야 함: {self.roi}')
        self.focal_length_px = float(self.get_parameter('focal_length_px').value)
        self.lost_reset_frames = int(self.get_parameter('lost_reset_frames').value)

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
        self.pub_dummy = self.create_publisher(
            Detection3DArray, '/dummy/detection_3d', output_qos
        )
        self.pub_debug = self.create_publisher(
            Image, '/rc_car/debug_image', output_qos
        )
        self.create_subscription(
            CameraInfo, info_topic, self._on_camera_info, sensor_qos
        )

        rgb_type = CompressedImage if use_comp else Image
        self.sub_rgb = Subscriber(self, rgb_type, rgb_topic, qos_profile=sensor_qos)
        # Depth 원본은 커서 BEST_EFFORT 로는 조각이 빠져 프레임이 자주 사라짐 → RELIABLE
        self.sub_depth = Subscriber(self, Image, depth_topic, qos_profile=output_qos)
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
            if self.focal_length_px > 0.0:
                self.get_logger().info(
                    f'초점거리: camera_info {self.K[0, 0]:.0f} → 설정값 {self.focal_length_px:.0f} px')
                self.K[0, 0] = self.K[1, 1] = self.focal_length_px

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
        rgb_shape: Tuple[int, int] = (bgr.shape[0], bgr.shape[1])
        raw = [d for d in self.detector.detect(bgr, self.conf_threshold)
               if inside_roi(d, self.roi, rgb_shape)]
        targets, primary, next_tid = select_target_detections(
            raw,
            target_classes=self.target_classes,
            ignore_classes=self.ignore_classes,
            active_track_id=self.active_track_id,
        )

        # Depth 로 거리를 먼저 구해 최대 인식거리 밖의 검출을 2D·3D 모두에서 뺀다.
        # Depth 가 빈 검출은 거리를 모르므로 ROI 만 통과하면 2D 로 남긴다.
        items = {}
        if self.K is not None:
            for det in targets:
                item = localize_detection_3d(
                    det, depth, self.K, patch_ratio=self.patch_ratio, rgb_shape=rgb_shape)
                if item is not None:
                    items[det] = item
        if self.max_distance_m > 0.0:
            targets = [d for d in targets
                       if d not in items or items[d].z <= self.max_distance_m]
            if primary not in targets:
                primary = None
        det3d_items: List[Detection3DItem] = [items[d] for d in targets if d in items]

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

        self.pub_3d.publish(
            build_detection_3d_array(det3d_items, stamp, self.camera_frame_id or frame_id)
        )

        dummies = self._localize_dummies(raw, targets, depth, rgb_shape)
        self.pub_dummy.publish(
            build_detection_3d_array(dummies, stamp, self.camera_frame_id or frame_id)
        )

        if self.pub_debug.get_subscription_count() > 0:
            self._publish_debug(bgr, det3d_items + dummies,
                                targets + [d.detection_2d for d in dummies], rgb_msg.header)

        self._log_perf(proc_t0)

    def _localize_dummies(self, raw, targets, depth, rgb_shape) -> List[Detection3DItem]:
        """거리를 아는 더미. RC카와 거의 겹친 상자는 RC카를 잘못 본 것이므로 뺀다."""
        out: List[Detection3DItem] = []
        if self.K is None:
            return out
        for det in raw:
            if det.class_name.strip().lower() not in self.obstacle_classes:
                continue
            if any(box_iou(det, t) > 0.5 for t in targets):
                continue
            item = localize_detection_3d(
                det, depth, self.K, patch_ratio=self.patch_ratio, rgb_shape=rgb_shape)
            if item is not None and not 0.0 < self.max_distance_m < item.z:
                out.append(item)
        return out

    def _publish_debug(
        self,
        bgr: np.ndarray,
        det3d_items: List[Detection3DItem],
        targets,
        header,
    ) -> None:
        vis = bgr.copy()
        h, w = vis.shape[:2]
        cv2.rectangle(vis, (int(self.roi[0] * w), int(self.roi[1] * h)),
                      (int(self.roi[2] * w) - 1, int(self.roi[3] * h) - 1), (0, 200, 255), 1)
        item_by_box = {(d.detection_2d.x1, d.detection_2d.y1): d for d in det3d_items}
        targets_ok = [d for d in targets if d.class_name.lower() not in self.obstacle_classes]
        for det in targets:
            p1 = (int(det.x1), int(det.y1))
            p2 = (int(det.x2), int(det.y2))
            color = (0, 255, 0) if det in targets_ok else (0, 140, 255)  # 더미는 주황
            cv2.rectangle(vis, p1, p2, color, 2)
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
                color,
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
