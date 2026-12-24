from pathlib import Path
from typing import Optional, Tuple

import cv2
from geometry_msgs.msg import PointStamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image
import torch
from ultralytics import YOLO


def imgmsg_to_bgr(msg: Image) -> Optional[np.ndarray]:
    """Decode sensor_msgs/Image into a BGR uint8 OpenCV array without cv_bridge."""
    h, w = int(msg.height), int(msg.width)
    if h <= 0 or w <= 0:
        return None
    enc = msg.encoding.lower()
    raw = np.frombuffer(msg.data, dtype=np.uint8)

    if enc in ('bgr8', 'rgb8'):
        row_bytes = w * 3
        step = max(int(msg.step), row_bytes)
        if raw.size < h * step:
            return None
        img = raw[: h * step].reshape((h, step))[:, :row_bytes].reshape((h, w, 3))
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if enc == 'rgb8' else img.copy()

    if enc in ('bgra8', 'rgba8'):
        row_bytes = w * 4
        step = max(int(msg.step), row_bytes)
        if raw.size < h * step:
            return None
        img = raw[: h * step].reshape((h, step))[:, :row_bytes].reshape((h, w, 4))
        code = cv2.COLOR_BGRA2BGR if enc == 'bgra8' else cv2.COLOR_RGBA2BGR
        return cv2.cvtColor(img, code)

    if enc in ('mono8', '8uc1'):
        step = max(int(msg.step), w)
        if raw.size < h * step:
            return None
        img = raw[: h * step].reshape((h, step))[:, :w]
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    return None


def compressed_to_bgr(msg: CompressedImage) -> Optional[np.ndarray]:
    """Decode sensor_msgs/CompressedImage into a BGR uint8 OpenCV array."""
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def bgr_to_imgmsg(frame: np.ndarray, stamp, frame_id: str) -> Image:
    """Encode a BGR uint8 OpenCV array into sensor_msgs/Image."""
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height, msg.width = frame.shape[:2]
    msg.encoding = 'bgr8'
    msg.is_bigendian = 0
    msg.step = msg.width * 3
    msg.data = frame.tobytes()
    return msg


class YoloCarDetector(Node):
    """Detects and tracks cars with YOLO + ByteTrack and publishes normalized target offsets."""

    def __init__(self) -> None:
        super().__init__('yolo_car_detector')

        default_model = str(Path(__file__).resolve().parent / 'best.pt')
        self.declare_parameter('rgb_topic', '/webcam/image_raw')
        self.declare_parameter('use_compressed', False)
        self.declare_parameter('model_path', default_model)
        self.declare_parameter('target_class', 'rc_car')
        self.declare_parameter('conf_threshold', 0.4)
        self.declare_parameter('tracker_cfg', 'bytetrack.yaml')
        self.declare_parameter('lost_reset_frames', 15)
        self.declare_parameter('disable_cudnn', True)
        self.declare_parameter('device', '')

        rgb_topic = str(self.get_parameter('rgb_topic').value)
        use_compressed = bool(self.get_parameter('use_compressed').value) or rgb_topic.endswith(
            '/compressed'
        )
        model_path = str(self.get_parameter('model_path').value)
        self.target_class = str(self.get_parameter('target_class').value).strip().lower()
        self.conf_threshold = float(self.get_parameter('conf_threshold').value)
        self.tracker_cfg = str(self.get_parameter('tracker_cfg').value)
        self.lost_reset_frames = int(self.get_parameter('lost_reset_frames').value)
        disable_cudnn = bool(self.get_parameter('disable_cudnn').value)
        self.device = str(self.get_parameter('device').value).strip() or None

        if disable_cudnn:
            torch.backends.cudnn.enabled = False

        self.get_logger().info(f'Loading YOLO model: {model_path}')
        self.model = YOLO(model_path)
        self.active_track_id: Optional[int] = None
        self.missing_frames = 0
        self._next_fallback_id = 1
        self._prev_fallback_tracks: list[Tuple[int, Tuple[float, float, float, float]]] = []
        try:
            import lap  # noqa: F401
            self.use_bytetrack = True
        except ImportError:
            self.use_bytetrack = False
            self.get_logger().warning(
                'Package "lap" not found; falling back to YOLO predict() without ByteTrack IDs. '
                'Install with: /usr/bin/python3 -m pip install --user --break-system-packages "lap>=0.5.12"'
            )

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        if use_compressed:
            self.sub = self.create_subscription(
                CompressedImage, rgb_topic, self.compressed_callback, qos
            )
        else:
            self.sub = self.create_subscription(Image, rgb_topic, self.image_callback, qos)
        self.target_pub = self.create_publisher(PointStamped, '/car_tracker/target', 10)
        self.debug_pub = self.create_publisher(Image, '/car_tracker/debug_image', 10)
        self.debug_compressed_pub = self.create_publisher(
            CompressedImage, '/car_tracker/debug_image/compressed', 10
        )

        self.get_logger().info(
            f'Listening on {rgb_topic} (compressed={use_compressed}) | '
            f'target_class="{self.target_class}" | conf={self.conf_threshold}'
        )

    def _matches_target_class(self, cls_id: int) -> bool:
        if self.target_class in ('', 'all', '*'):
            return True
        names = self.model.names
        cls_name = str(names.get(cls_id, cls_id)).lower()
        return cls_name == self.target_class or str(cls_id) == self.target_class

    def image_callback(self, msg: Image) -> None:
        frame = imgmsg_to_bgr(msg)
        if frame is not None:
            self._process_frame(frame, msg.header.stamp, msg.header.frame_id)

    def compressed_callback(self, msg: CompressedImage) -> None:
        frame = compressed_to_bgr(msg)
        if frame is not None:
            self._process_frame(frame, msg.header.stamp, msg.header.frame_id)

    def _process_frame(self, frame: np.ndarray, stamp, frame_id: str) -> None:
        h, w = frame.shape[:2]
        if self.use_bytetrack:
            results = self.model.track(
                frame,
                persist=True,
                tracker=self.tracker_cfg,
                conf=self.conf_threshold,
                device=self.device,
                verbose=False,
            )
        else:
            results = self.model.predict(
                frame,
                conf=self.conf_threshold,
                device=self.device,
                verbose=False,
            )

        candidates = []
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            xyxy_list = boxes.xyxy.cpu().numpy()
            cls_list = boxes.cls.int().cpu().tolist()
            conf_list = boxes.conf.cpu().tolist()
            id_list = (
                boxes.id.int().cpu().tolist()
                if boxes.id is not None
                else [None] * len(cls_list)
            )

            for xyxy, cls_id, conf, track_id in zip(xyxy_list, cls_list, conf_list, id_list):
                if not self._matches_target_class(cls_id):
                    continue
                x1, y1, x2, y2 = [float(v) for v in xyxy]
                area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / float(w * h)
                candidates.append((track_id, cls_id, conf, (x1, y1, x2, y2), area_ratio))

        if not self.use_bytetrack:
            candidates = self._assign_fallback_ids(candidates)

        selected = self._select_target(candidates)
        debug_frame = frame.copy()

        # Draw center crosshair
        cv2.line(debug_frame, (w // 2, 0), (w // 2, h), (100, 100, 100), 1)

        if selected is not None:
            track_id, cls_id, conf, (x1, y1, x2, y2), area_ratio = selected
            cx_box = 0.5 * (x1 + x2)
            cy_box = 0.5 * (y1 + y2)

            err_x = (cx_box - (w * 0.5)) / (w * 0.5)
            norm_y = cy_box / float(h)

            target_msg = PointStamped()
            target_msg.header.stamp = stamp
            target_msg.header.frame_id = f'id:{track_id}' if track_id is not None else 'id:none'
            target_msg.point.x = float(err_x)
            target_msg.point.y = float(norm_y)
            target_msg.point.z = float(area_ratio)
            self.target_pub.publish(target_msg)

            # Draw active target
            cv2.rectangle(debug_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 3)
            cv2.circle(debug_frame, (int(cx_box), int(cy_box)), 5, (0, 255, 255), -1)
            label = f'TRACK ID:{track_id} ({conf:.2f}) err_x:{err_x:+.2f} area:{area_ratio:.2f}'
            cv2.putText(
                debug_frame,
                label,
                (int(x1), max(20, int(y1) - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
            )

        # Draw non-selected candidates in green
        for cand in candidates:
            if cand is selected:
                continue
            tid, _, conf, (x1, y1, x2, y2), _ = cand
            cv2.rectangle(debug_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 1)
            cv2.putText(
                debug_frame,
                f'ID:{tid} {conf:.2f}',
                (int(x1), max(15, int(y1) - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 200, 0),
                1,
            )

        if self.debug_pub.get_subscription_count() > 0:
            self.debug_pub.publish(bgr_to_imgmsg(debug_frame, stamp, frame_id))
        if self.debug_compressed_pub.get_subscription_count() > 0:
            ok, enc = cv2.imencode('.jpg', debug_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                cmsg = CompressedImage()
                cmsg.header.stamp = stamp
                cmsg.header.frame_id = frame_id
                cmsg.format = 'jpeg'
                cmsg.data = enc.tobytes()
                self.debug_compressed_pub.publish(cmsg)

    @staticmethod
    def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0.0:
            return 0.0
        area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
        union = area_a + area_b - inter
        return inter / union if union > 0.0 else 0.0

    def _assign_fallback_ids(self, candidates):
        if not candidates:
            self._prev_fallback_tracks = []
            return candidates

        assigned = []
        used_prev = set()
        new_tracks = []

        for _, cls_id, conf, box, area_ratio in candidates:
            best_tid = None
            best_iou = 0.25
            for tid, prev_box in self._prev_fallback_tracks:
                if tid in used_prev:
                    continue
                iou = self._bbox_iou(box, prev_box)
                if iou > best_iou:
                    best_iou = iou
                    best_tid = tid

            if best_tid is None:
                best_tid = self._next_fallback_id
                self._next_fallback_id += 1
            else:
                used_prev.add(best_tid)

            new_tracks.append((best_tid, box))
            assigned.append((best_tid, cls_id, conf, box, area_ratio))

        self._prev_fallback_tracks = new_tracks
        return assigned

    def _select_target(self, candidates):
        if not candidates:
            self.missing_frames += 1
            if self.missing_frames >= self.lost_reset_frames:
                self.active_track_id = None
            return None

        self.missing_frames = 0
        if self.active_track_id is not None:
            for cand in candidates:
                if cand[0] == self.active_track_id:
                    return cand

        # Pick largest bounding box (closest car) when acquiring a new target
        best = max(candidates, key=lambda c: c[4])
        if best[0] != self.active_track_id:
            self.active_track_id = best[0]
            self.get_logger().info(f'Acquired target track ID: {self.active_track_id}')
        return best


def main(args=None) -> None:
    rclpy.init(args=args)
    node = YoloCarDetector()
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
