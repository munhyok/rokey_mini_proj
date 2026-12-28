import math
from pathlib import Path
import struct
import time
from typing import Optional, Tuple

from car_tracker_msgs.msg import CarDetection
import cv2
from geometry_msgs.msg import PointStamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, PointCloud2, PointField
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


def extract_depth_meters_from_array(
    depth_m: np.ndarray, norm_x: float, norm_y: float
) -> Optional[float]:
    h, w = depth_m.shape[:2]
    if h <= 0 or w <= 0:
        return None
    u = int(np.clip(norm_x * w, 0, w - 1))
    v = int(np.clip(norm_y * h, 0, h - 1))
    patch = depth_m[max(0, v - 2) : min(h, v + 3), max(0, u - 2) : min(w, u + 3)]
    valid = patch[np.isfinite(patch) & (patch > 0.05) & (patch < 15.0)]
    if valid.size == 0:
        return None
    return float(np.median(valid))


def extract_depth_meters(msg: Image, norm_x: float, norm_y: float) -> Optional[float]:
    """Read median valid depth (meters) around normalized (norm_x, norm_y) in a depth image."""
    h, w = int(msg.height), int(msg.width)
    if h <= 0 or w <= 0:
        return None

    enc = msg.encoding.lower()
    if enc in ('16uc1', 'mono16'):
        raw = np.frombuffer(msg.data, dtype=np.uint16)
        step_elems = max(int(msg.step) // 2, w)
        if raw.size < h * step_elems:
            return None
        depth = raw[: h * step_elems].reshape((h, step_elems))[:, :w].astype(np.float32) / 1000.0
    elif enc == '32fc1':
        raw = np.frombuffer(msg.data, dtype=np.float32)
        step_elems = max(int(msg.step) // 4, w)
        if raw.size < h * step_elems:
            return None
        depth = raw[: h * step_elems].reshape((h, step_elems))[:, :w]
    else:
        return None

    return extract_depth_meters_from_array(depth, norm_x, norm_y)


def decode_compressed_depth_meters(msg: CompressedImage) -> Optional[np.ndarray]:
    """Decode ROS compressedDepth (12-byte header + 16-bit PNG mm) into float32 meters."""
    raw = bytes(msg.data)
    if len(raw) <= 12:
        return None
    png_sig = b'\x89PNG\r\n\x1a\n'
    idx = raw.find(png_sig)
    payload = raw[idx:] if idx >= 0 else raw[12:]
    arr = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if arr is None or arr.ndim != 2:
        return None
    if arr.dtype == np.uint16:
        return arr.astype(np.float32) / 1000.0
    if arr.dtype == np.float32:
        return arr
    return None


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
        super().__init__('yolo_car_detector', enable_rosout=False)

        default_model = str(Path(__file__).resolve().parent / 'best.pt')
        self.declare_parameter('rgb_topic', '/webcam/image_raw')
        self.declare_parameter('depth_topic', '/robot4/oakd/stereo/image_raw')
        self.declare_parameter('camera_info_topic', '/robot4/oakd/rgb/camera_info')
        self.declare_parameter('use_depth', True)
        self.declare_parameter('use_compressed_depth', False)
        self.declare_parameter('depth_timeout_sec', 0.5)
        self.declare_parameter('use_compressed', False)
        self.declare_parameter('model_path', default_model)
        self.declare_parameter('target_class', 'rc_car')
        self.declare_parameter('conf_threshold', 0.40)
        self.declare_parameter('dummy_conf_threshold', 0.20)
        self.declare_parameter('imgsz', 640)
        self.declare_parameter('tracker_cfg', 'bytetrack.yaml')
        self.declare_parameter('lost_reset_frames', 15)
        self.declare_parameter('disable_cudnn', False)
        self.declare_parameter('device', '')

        rgb_topic = str(self.get_parameter('rgb_topic').value)
        depth_topic = str(self.get_parameter('depth_topic').value)
        camera_info_topic = str(self.get_parameter('camera_info_topic').value)
        self.use_depth = bool(self.get_parameter('use_depth').value)
        use_compressed_depth = bool(
            self.get_parameter('use_compressed_depth').value
        ) or depth_topic.endswith('/compressedDepth')
        self.depth_timeout_sec = float(self.get_parameter('depth_timeout_sec').value)
        use_compressed = bool(self.get_parameter('use_compressed').value) or rgb_topic.endswith(
            '/compressed'
        )
        model_path = str(self.get_parameter('model_path').value)
        self.target_class = str(self.get_parameter('target_class').value).strip().lower()
        self.conf_threshold = float(self.get_parameter('conf_threshold').value)
        self.dummy_conf_threshold = float(self.get_parameter('dummy_conf_threshold').value)
        self.imgsz = int(self.get_parameter('imgsz').value)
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
        self.latest_depth_msg: Optional[Image] = None
        self.latest_depth_array: Optional[np.ndarray] = None
        self.latest_depth_time = 0.0
        self.camera_k: Optional[np.ndarray] = None
        self.camera_info_wh: Optional[Tuple[int, int]] = None
        self.camera_frame_id: Optional[str] = None
        self._last_dummy_cloud_time = 0.0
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
        if self.use_depth:
            if use_compressed_depth:
                self.depth_sub = self.create_subscription(
                    CompressedImage, depth_topic, self.compressed_depth_callback, qos
                )
            else:
                self.depth_sub = self.create_subscription(
                    Image, depth_topic, self.depth_callback, qos
                )
        self.info_sub = self.create_subscription(
            CameraInfo, camera_info_topic, self.camera_info_callback, qos
        )
        self.target_pub = self.create_publisher(PointStamped, '/car_tracker/target', qos)
        self.detection_pub = self.create_publisher(CarDetection, '/rc_car/detection', qos)
        self.dummy_pub = self.create_publisher(CarDetection, '/rc_car/dummy_detection', qos)
        self.dummy_cloud_pub = self.create_publisher(PointCloud2, '/dummy/obstacles_amr', 1)
        self.debug_pub = self.create_publisher(Image, '/car_tracker/debug_image', qos)
        self.debug_compressed_pub = self.create_publisher(
            CompressedImage, '/car_tracker/debug_image/compressed', qos
        )

        self.get_logger().info(
            f'Listening on {rgb_topic} (compressed={use_compressed}, use_depth={self.use_depth}, '
            f'compressed_depth={use_compressed_depth}, imgsz={self.imgsz}, cudnn={not disable_cudnn}) | '
            f'target_class="{self.target_class}" | conf={self.conf_threshold}'
        )

    def _matches_target_class(self, cls_id: int) -> bool:
        if self.target_class in ('', 'all', '*'):
            return True
        names = self.model.names
        cls_name = str(names.get(cls_id, cls_id)).lower()
        return cls_name == self.target_class or str(cls_id) == self.target_class

    def camera_info_callback(self, msg: CameraInfo) -> None:
        if self.camera_k is None:
            self.camera_k = np.array(msg.k, dtype=np.float64).reshape((3, 3))
            if msg.width > 0 and msg.height > 0:
                self.camera_info_wh = (int(msg.width), int(msg.height))
            self.camera_frame_id = msg.header.frame_id or None

    def _project_pixel_to_3d(
        self, u: float, v: float, depth_m: float, img_w: int, img_h: int
    ) -> Tuple[float, float, float]:
        if self.camera_k is not None and self.camera_k[0, 0] > 0.0 and self.camera_k[1, 1] > 0.0:
            sx = (img_w / float(self.camera_info_wh[0])) if self.camera_info_wh else 1.0
            sy = (img_h / float(self.camera_info_wh[1])) if self.camera_info_wh else 1.0
            fx = float(self.camera_k[0, 0]) * sx
            fy = float(self.camera_k[1, 1]) * sy
            cx = float(self.camera_k[0, 2]) * sx
            cy = float(self.camera_k[1, 2]) * sy
        else:
            # Fallback to ~70 deg HFOV OAK-D intrinsics
            fx = fy = float(img_w) / (2.0 * math.tan(math.radians(35.0)))
            cx = img_w * 0.5
            cy = img_h * 0.5
        x = (u - cx) * depth_m / fx
        y = (v - cy) * depth_m / fy
        return float(x), float(y), float(depth_m)

    @staticmethod
    def _build_dummy_pointcloud(
        points_xyz: list[Tuple[float, float, float]],
        stamp,
        frame_id: str,
        radius: float = 0.20,
    ) -> PointCloud2:
        pts_bytes = bytearray()
        count = 0
        for x, y, z in points_xyz:
            for k in range(8):
                ang = (2.0 * math.pi * k) / 8.0
                px = x + radius * math.cos(ang)
                pz = z + radius * math.sin(ang)
                pts_bytes.extend(struct.pack('<fff', px, y, pz))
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

    def depth_callback(self, msg: Image) -> None:
        self.latest_depth_msg = msg
        self.latest_depth_array = None
        self.latest_depth_time = time.monotonic()

    def compressed_depth_callback(self, msg: CompressedImage) -> None:
        arr = decode_compressed_depth_meters(msg)
        if arr is not None:
            self.latest_depth_array = arr
            self.latest_depth_msg = None
            self.latest_depth_time = time.monotonic()

    def _get_depth_at(self, norm_x: float, norm_y: float) -> float:
        if (
            not self.use_depth
            or (time.monotonic() - self.latest_depth_time) > self.depth_timeout_sec
        ):
            return 0.0
        if self.latest_depth_array is not None:
            dist = extract_depth_meters_from_array(self.latest_depth_array, norm_x, norm_y)
            return float(dist) if dist is not None else 0.0
        if self.latest_depth_msg is not None:
            dist = extract_depth_meters(self.latest_depth_msg, norm_x, norm_y)
            return float(dist) if dist is not None else 0.0
        return 0.0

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
        infer_conf = min(self.conf_threshold, self.dummy_conf_threshold)
        if self.use_bytetrack:
            results = self.model.track(
                frame,
                persist=True,
                tracker=self.tracker_cfg,
                conf=infer_conf,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )
        else:
            results = self.model.predict(
                frame,
                conf=infer_conf,
                imgsz=self.imgsz,
                device=self.device,
                verbose=False,
            )

        candidates = []
        dummy_candidates = []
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
                x1, y1, x2, y2 = [float(v) for v in xyxy]
                area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / float(w * h)
                cls_name = str(self.model.names.get(cls_id, cls_id)).lower()
                if cls_name == 'dummy':
                    if conf >= self.dummy_conf_threshold:
                        dummy_candidates.append(
                            (track_id, cls_id, conf, (x1, y1, x2, y2), area_ratio)
                        )
                    continue
                if conf < self.conf_threshold or not self._matches_target_class(cls_id):
                    continue
                candidates.append((track_id, cls_id, conf, (x1, y1, x2, y2), area_ratio))

        if not self.use_bytetrack:
            candidates = self._assign_fallback_ids(candidates)

        selected = self._select_target(candidates)
        debug_frame = frame.copy()

        # Draw center crosshair
        cv2.line(debug_frame, (w // 2, 0), (w // 2, h), (100, 100, 100), 1)

        det_msg = CarDetection()
        det_msg.header.stamp = stamp
        det_msg.header.frame_id = frame_id
        det_msg.img_width = float(w)
        det_msg.img_height = float(h)

        if selected is not None:
            track_id, cls_id, conf, (x1, y1, x2, y2), area_ratio = selected
            cx_box = 0.5 * (x1 + x2)
            cy_box = 0.5 * (y1 + y2)

            err_x = (cx_box - (w * 0.5)) / (w * 0.5)
            norm_y = cy_box / float(h)
            depth_m = self._get_depth_at(cx_box / float(w), norm_y)

            det_msg.detected = True
            det_msg.class_name = str(self.model.names.get(cls_id, cls_id))
            det_msg.track_id = int(track_id) if track_id is not None else -1
            det_msg.confidence = float(conf)
            det_msg.x1 = float(x1)
            det_msg.y1 = float(y1)
            det_msg.x2 = float(x2)
            det_msg.y2 = float(y2)
            det_msg.err_x = float(err_x)
            det_msg.depth_m = depth_m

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
            depth_str = f' d:{depth_m:.2f}m' if depth_m > 0.0 else ''
            label = f'TRACK ID:{track_id} ({conf:.2f}) err_x:{err_x:+.2f} area:{area_ratio:.2f}{depth_str}'
            cv2.putText(
                debug_frame,
                label,
                (int(x1), max(20, int(y1) - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2,
            )

        self.detection_pub.publish(det_msg)

        # Publish largest dummy obstacle detection for local avoidance
        dummy_msg = CarDetection()
        dummy_msg.header.stamp = stamp
        dummy_msg.header.frame_id = frame_id
        dummy_msg.img_width = float(w)
        dummy_msg.img_height = float(h)
        if dummy_candidates:
            d_best = max(dummy_candidates, key=lambda c: c[4])
            _, _, d_conf, (dx1, dy1, dx2, dy2), _ = d_best
            dcx = 0.5 * (dx1 + dx2)
            dcy = 0.5 * (dy1 + dy2)
            d_depth_m = self._get_depth_at(dcx / float(w), dcy / float(h))
            dummy_msg.detected = True
            dummy_msg.class_name = 'dummy'
            dummy_msg.track_id = -1
            dummy_msg.confidence = float(d_conf)
            dummy_msg.x1 = float(dx1)
            dummy_msg.y1 = float(dy1)
            dummy_msg.x2 = float(dx2)
            dummy_msg.y2 = float(dy2)
            dummy_msg.err_x = float((dcx - (w * 0.5)) / (w * 0.5))
            dummy_msg.depth_m = d_depth_m
            cv2.rectangle(debug_frame, (int(dx1), int(dy1)), (int(dx2), int(dy2)), (0, 140, 255), 2)
            d_str = f' d:{d_depth_m:.2f}m' if d_depth_m > 0.0 else ''
            cv2.putText(
                debug_frame,
                f'DUMMY ({d_conf:.2f}) err_x:{dummy_msg.err_x:+.2f}{d_str}',
                (int(dx1), max(18, int(dy1) - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 140, 255),
                2,
            )
        self.dummy_pub.publish(dummy_msg)

        # Publish AMR-detected dummy 3D ring PointCloud2 (2 Hz) for Nav2 costmap dummy_layer
        if dummy_candidates:
            now_mono = time.monotonic()
            if (now_mono - self._last_dummy_cloud_time) >= 0.5:
                pts_xyz = []
                for _, _, _, (dx1, dy1, dx2, dy2), _ in dummy_candidates:
                    dcx = 0.5 * (dx1 + dx2)
                    dcy = 0.5 * (dy1 + dy2)
                    d_z = self._get_depth_at(dcx / float(w), dcy / float(h))
                    if 0.15 < d_z < 4.0:
                        pts_xyz.append(self._project_pixel_to_3d(dcx, dcy, d_z, w, h))
                if pts_xyz:
                    self._last_dummy_cloud_time = now_mono
                    cam_frame = frame_id or self.camera_frame_id or 'oakd_rgb_camera_optical_frame'
                    self.dummy_cloud_pub.publish(
                        self._build_dummy_pointcloud(pts_xyz, stamp, cam_frame)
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
