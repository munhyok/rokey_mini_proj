"""Shared vision geometry, YOLO wrapper, and message conversion helpers."""

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Protocol, Tuple

import cv2
import numpy as np
from vision_msgs.msg import (
    Detection2D,
    Detection2DArray,
    Detection3D,
    Detection3DArray,
    ObjectHypothesisWithPose,
)


@dataclass(frozen=True)
class Detection2DItem:
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    track_id: Optional[int] = None

    @property
    def center_x(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def center_y(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


@dataclass(frozen=True)
class Detection3DItem:
    detection_2d: Detection2DItem
    x: float
    y: float
    z: float
    size_x: float
    size_y: float
    size_z: float


class DetectorBackend(Protocol):
    def detect(self, bgr_image: np.ndarray, conf_threshold: float) -> List[Detection2DItem]:
        ...


class UltralyticsDetector:
    """Ultralytics YOLO wrapper with ByteTrack fallback to predict()."""

    def __init__(
        self,
        model_path: str,
        tracker_cfg: str = 'bytetrack.yaml',
        imgsz: int = 640,
        device: Optional[str] = None,
        disable_cudnn: bool = False,
    ) -> None:
        import torch
        from ultralytics import YOLO

        if disable_cudnn:
            torch.backends.cudnn.enabled = False

        self.model = YOLO(model_path)
        self.tracker_cfg = tracker_cfg
        self.imgsz = imgsz
        self.device = device or None
        self.use_half = torch.cuda.is_available() and (self.device != 'cpu')
        try:
            import lap  # noqa: F401
            self.use_tracker = bool(tracker_cfg)
        except ImportError:
            self.use_tracker = False

    def detect(self, bgr_image: np.ndarray, conf_threshold: float) -> List[Detection2DItem]:
        kwargs = {
            'source': bgr_image,
            'imgsz': self.imgsz,
            'conf': conf_threshold,
            'verbose': False,
        }
        if self.use_half:
            kwargs['quantize'] = 'fp16'
        if self.device is not None:
            kwargs['device'] = self.device

        if self.use_tracker:
            results = self.model.track(persist=True, tracker=self.tracker_cfg, **kwargs)
        else:
            results = self.model.predict(**kwargs)

        if not results:
            return []

        boxes = getattr(results[0], 'boxes', None)
        if boxes is None or len(boxes) == 0:
            return []

        names = getattr(results[0], 'names', None) or getattr(self.model, 'names', {}) or {}
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

        items: List[Detection2DItem] = []
        for idx in range(len(xyxy)):
            cls_name = str(names.get(int(clss[idx]), int(clss[idx]))).strip()
            x1, y1, x2, y2 = (float(v) for v in xyxy[idx])
            track_id = int(ids[idx]) if ids is not None else None
            items.append(
                Detection2DItem(
                    class_name=cls_name,
                    confidence=float(confs[idx]),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    track_id=track_id,
                )
            )
        return items


def resolve_weight_path(filename: str) -> str:
    source_candidate = Path(__file__).resolve().parent.parent / 'weights' / filename
    if source_candidate.exists():
        return str(source_candidate)
    try:
        from ament_index_python.packages import get_package_share_directory

        share_candidate = Path(get_package_share_directory('amr_vision')) / 'weights' / filename
        if share_candidate.exists():
            return str(share_candidate)
    except Exception:
        pass
    return str(source_candidate)


def select_target_detections(
    detections: Iterable[Detection2DItem],
    target_classes: Iterable[str] = ('rc_car', 'car'),
    ignore_classes: Iterable[str] = ('dummy',),
    active_track_id: Optional[int] = None,
) -> Tuple[List[Detection2DItem], Optional[Detection2DItem], Optional[int]]:
    allowed = {c.strip().lower() for c in target_classes}
    ignored = {c.strip().lower() for c in ignore_classes}

    filtered = [
        d
        for d in detections
        if d.class_name.strip().lower() not in ignored
        and (not allowed or d.class_name.strip().lower() in allowed)
    ]
    if not filtered:
        return [], None, None

    if active_track_id is not None:
        for det in filtered:
            if det.track_id == active_track_id:
                return filtered, det, active_track_id

    primary = max(filtered, key=lambda d: (d.confidence, d.area))
    return filtered, primary, primary.track_id


def box_iou(a: Detection2DItem, b: Detection2DItem) -> float:
    w = min(a.x2, b.x2) - max(a.x1, b.x1)
    h = min(a.y2, b.y2) - max(a.y1, b.y1)
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / (a.width * a.height + b.width * b.height - w * h)


def inside_roi(
    det: Detection2DItem,
    roi: Tuple[float, float, float, float],
    rgb_shape: Tuple[int, int],
) -> bool:
    """bbox 하단 중앙(바닥 접점)이 ROI 안인지. roi = 영상 크기에 대한 비율 (왼쪽, 위, 오른쪽, 아래)."""
    h, w = rgb_shape
    return roi[0] * w <= det.center_x <= roi[2] * w and roi[1] * h <= det.y2 <= roi[3] * h + 1.0


def extract_center_patch_depth(
    depth_image: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    patch_ratio: float = 0.4,
    min_depth_m: float = 0.15,
    max_depth_m: float = 8.0,
    rgb_shape: Optional[Tuple[int, int]] = None,
) -> Optional[float]:
    if depth_image is None or depth_image.ndim < 2:
        return None
    dh, dw = depth_image.shape[:2]
    if dh <= 0 or dw <= 0:
        return None

    if rgb_shape is not None and rgb_shape[0] > 0 and rgb_shape[1] > 0:
        rh, rw = rgb_shape
        if rh != dh or rw != dw:
            x1, x2 = x1 * (dw / float(rw)), x2 * (dw / float(rw))
            y1, y2 = y1 * (dh / float(rh)), y2 * (dh / float(rh))

    bx1 = max(0, min(dw - 1, int(round(min(x1, x2)))))
    bx2 = max(0, min(dw, int(round(max(x1, x2)))))
    by1 = max(0, min(dh - 1, int(round(min(y1, y2)))))
    by2 = max(0, min(dh, int(round(max(y1, y2)))))
    if bx2 <= bx1 or by2 <= by1:
        return None

    ratio = max(0.1, min(1.0, float(patch_ratio)))
    cx, cy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
    half_w = max(1.0, 0.5 * (bx2 - bx1) * ratio)
    half_h = max(1.0, 0.5 * (by2 - by1) * ratio)

    px1 = max(0, int(np.floor(cx - half_w)))
    px2 = min(dw, int(np.ceil(cx + half_w)))
    py1 = max(0, int(np.floor(cy - half_h)))
    py2 = min(dh, int(np.ceil(cy + half_h)))
    patch = depth_image[py1:py2, px1:px2]
    if patch.size == 0:
        return None

    patch_m = (
        patch.astype(np.float32) * 0.001
        if np.issubdtype(patch.dtype, np.integer)
        else patch.astype(np.float32)
    )
    valid = patch_m[np.isfinite(patch_m) & (patch_m >= min_depth_m) & (patch_m <= max_depth_m)]
    return float(np.median(valid)) if valid.size > 0 else None


def localize_detection_3d(
    det: Detection2DItem,
    depth_image: np.ndarray,
    K: np.ndarray,
    patch_ratio: float = 0.4,
    min_depth_m: float = 0.15,
    max_depth_m: float = 8.0,
    rgb_shape: Optional[Tuple[int, int]] = None,
) -> Optional[Detection3DItem]:
    if K is None or K.shape != (3, 3):
        return None
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        return None

    depth_m = extract_center_patch_depth(
        depth_image,
        det.x1,
        det.y1,
        det.x2,
        det.y2,
        patch_ratio=patch_ratio,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        rgb_shape=rgb_shape,
    )
    if depth_m is None:
        return None

    x = (det.center_x - cx) * depth_m / fx
    y = (det.center_y - cy) * depth_m / fy
    sx = max(0.05, det.width * depth_m / fx)
    sy = max(0.05, det.height * depth_m / fy)
    return Detection3DItem(
        detection_2d=det,
        x=float(x),
        y=float(y),
        z=float(depth_m),
        size_x=float(sx),
        size_y=float(sy),
        size_z=float(min(sx, sy)),
    )


def build_detection_2d_array(
    detections: Iterable[Detection2DItem], stamp, frame_id: str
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


def build_detection_3d_array(
    detections: Iterable[Detection3DItem], stamp, frame_id: str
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


def decode_compressed_bgr(data: bytes) -> Optional[np.ndarray]:
    buf = np.frombuffer(data, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size > 0 else None
