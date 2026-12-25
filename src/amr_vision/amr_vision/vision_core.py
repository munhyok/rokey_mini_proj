"""Pure vision geometry, depth extraction, target filtering, and YOLO wrapper for amr_vision."""

from dataclasses import dataclass
from typing import Iterable, List, Optional, Protocol, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection2DItem:
    """Single 2D object detection in pixel coordinates."""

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
    """3D object localization in the camera optical frame (meters)."""

    detection_2d: Detection2DItem
    x: float
    y: float
    z: float
    size_x: float
    size_y: float
    size_z: float


class DetectorBackend(Protocol):
    """Protocol for pluggable object detectors (YOLO or test mocks)."""

    def detect(self, bgr_image: np.ndarray, conf_threshold: float) -> List[Detection2DItem]:
        """Run detection/tracking on a BGR image and return 2D detections."""
        ...


class UltralyticsDetector:
    """Ultralytics YOLO detector with optional ByteTrack ID persistence."""

    def __init__(
        self,
        model_path: str,
        tracker_cfg: str = 'bytetrack.yaml',
        imgsz: int = 640,
        device: Optional[str] = None,
        disable_cudnn: bool = True,
    ) -> None:
        import torch
        from ultralytics import YOLO

        if disable_cudnn:
            torch.backends.cudnn.enabled = False

        self.model = YOLO(model_path)
        self.tracker_cfg = tracker_cfg
        self.imgsz = imgsz
        self.device = device or None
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
        if self.device is not None:
            kwargs['device'] = self.device

        if self.use_tracker:
            results = self.model.track(persist=True, tracker=self.tracker_cfg, **kwargs)
        else:
            results = self.model.predict(**kwargs)

        if not results:
            return []

        result = results[0]
        boxes = getattr(result, 'boxes', None)
        if boxes is None or len(boxes) == 0:
            return []

        names = getattr(result, 'names', None) or getattr(self.model, 'names', {}) or {}
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

        items: List[Detection2DItem] = []
        for idx in range(len(xyxy)):
            cls_idx = int(clss[idx])
            cls_name = str(names.get(cls_idx, cls_idx)).strip()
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


def select_target_detections(
    detections: Iterable[Detection2DItem],
    target_class: str = 'rc_car',
    ignore_classes: Iterable[str] = ('dummy',),
    active_track_id: Optional[int] = None,
) -> Tuple[List[Detection2DItem], Optional[Detection2DItem], Optional[int]]:
    """Filter target detections (ignoring dummy) and pick the primary tracked target.

    Returns:
        (filtered_targets, primary_target, next_active_track_id)
    """
    target_norm = target_class.strip().lower()
    ignore_set = {c.strip().lower() for c in ignore_classes}

    filtered = [
        d
        for d in detections
        if d.class_name.strip().lower() not in ignore_set
        and d.class_name.strip().lower() == target_norm
    ]
    if not filtered:
        return [], None, None

    if active_track_id is not None:
        for det in filtered:
            if det.track_id == active_track_id:
                return filtered, det, active_track_id

    primary = max(filtered, key=lambda d: (d.confidence, d.area))
    return filtered, primary, primary.track_id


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
    """Extract median depth (meters) from the center patch of a 2D bounding box.

    Supports uint16 (millimeters) and float32/float64 (meters) depth images.
    If rgb_shape=(h, w) is provided and differs from depth_image.shape[:2], bbox
    coordinates are scaled proportionally into depth image space.
    """
    if depth_image is None or depth_image.ndim < 2:
        return None

    dh, dw = depth_image.shape[:2]
    if dh <= 0 or dw <= 0:
        return None

    if rgb_shape is not None and len(rgb_shape) >= 2:
        rh, rw = int(rgb_shape[0]), int(rgb_shape[1])
        if rh > 0 and rw > 0 and (rh != dh or rw != dw):
            sx = dw / float(rw)
            sy = dh / float(rh)
            x1, x2 = x1 * sx, x2 * sx
            y1, y2 = y1 * sy, y2 * sy

    bx1 = max(0, min(dw - 1, int(round(min(x1, x2)))))
    bx2 = max(0, min(dw, int(round(max(x1, x2)))))
    by1 = max(0, min(dh - 1, int(round(min(y1, y2)))))
    by2 = max(0, min(dh, int(round(max(y1, y2)))))
    if bx2 <= bx1 or by2 <= by1:
        return None

    ratio = max(0.1, min(1.0, float(patch_ratio)))
    cx = 0.5 * (bx1 + bx2)
    cy = 0.5 * (by1 + by2)
    half_w = max(1.0, 0.5 * (bx2 - bx1) * ratio)
    half_h = max(1.0, 0.5 * (by2 - by1) * ratio)

    px1 = max(0, int(np.floor(cx - half_w)))
    px2 = min(dw, int(np.ceil(cx + half_w)))
    py1 = max(0, int(np.floor(cy - half_h)))
    py2 = min(dh, int(np.ceil(cy + half_h)))
    if px2 <= px1 or py2 <= py1:
        return None

    patch = depth_image[py1:py2, px1:px2]
    if np.issubdtype(patch.dtype, np.integer):
        patch_m = patch.astype(np.float32) * 0.001
    else:
        patch_m = patch.astype(np.float32)

    valid = patch_m[np.isfinite(patch_m) & (patch_m >= min_depth_m) & (patch_m <= max_depth_m)]
    if valid.size == 0:
        return None

    return float(np.median(valid))


def deproject_pixel_to_3d(
    u: float,
    v: float,
    depth_m: float,
    K: np.ndarray,
    rgb_shape: Optional[Tuple[int, int]] = None,
    camera_info_shape: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[float, float, float]]:
    """Deproject pixel (u, v) + depth_m to camera optical frame (X, Y, Z) in meters."""
    if K is None or K.shape != (3, 3) or depth_m <= 0.0 or not np.isfinite(depth_m):
        return None

    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        return None

    if (
        rgb_shape is not None
        and camera_info_shape is not None
        and rgb_shape[0] > 0
        and rgb_shape[1] > 0
        and camera_info_shape[0] > 0
        and camera_info_shape[1] > 0
        and (rgb_shape[0] != camera_info_shape[0] or rgb_shape[1] != camera_info_shape[1])
    ):
        u = u * (camera_info_shape[1] / float(rgb_shape[1]))
        v = v * (camera_info_shape[0] / float(rgb_shape[0]))

    x = (u - cx) * depth_m / fx
    y = (v - cy) * depth_m / fy
    return (float(x), float(y), float(depth_m))


def estimate_3d_bbox_size(
    det: Detection2DItem,
    depth_m: float,
    K: np.ndarray,
    rgb_shape: Optional[Tuple[int, int]] = None,
    camera_info_shape: Optional[Tuple[int, int]] = None,
) -> Tuple[float, float, float]:
    """Estimate physical 3D bounding box size (size_x, size_y, size_z) in meters."""
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    w_px = det.width
    h_px = det.height

    if (
        rgb_shape is not None
        and camera_info_shape is not None
        and rgb_shape[0] > 0
        and rgb_shape[1] > 0
        and camera_info_shape[0] > 0
        and camera_info_shape[1] > 0
        and (rgb_shape[0] != camera_info_shape[0] or rgb_shape[1] != camera_info_shape[1])
    ):
        w_px *= camera_info_shape[1] / float(rgb_shape[1])
        h_px *= camera_info_shape[0] / float(rgb_shape[0])

    size_x = max(0.05, w_px * depth_m / fx) if fx > 0.0 else 0.2
    size_y = max(0.05, h_px * depth_m / fy) if fy > 0.0 else 0.2
    size_z = min(size_x, size_y)
    return (float(size_x), float(size_y), float(size_z))


def localize_detection_3d(
    det: Detection2DItem,
    depth_image: np.ndarray,
    K: np.ndarray,
    patch_ratio: float = 0.4,
    min_depth_m: float = 0.15,
    max_depth_m: float = 8.0,
    rgb_shape: Optional[Tuple[int, int]] = None,
    camera_info_shape: Optional[Tuple[int, int]] = None,
) -> Optional[Detection3DItem]:
    """Compute 3D position and size for a 2D detection using aligned/stereo depth and K."""
    depth_m = extract_center_patch_depth(
        depth_image=depth_image,
        x1=det.x1,
        y1=det.y1,
        x2=det.x2,
        y2=det.y2,
        patch_ratio=patch_ratio,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
        rgb_shape=rgb_shape,
    )
    if depth_m is None:
        return None

    xyz = deproject_pixel_to_3d(
        u=det.center_x,
        v=det.center_y,
        depth_m=depth_m,
        K=K,
        rgb_shape=rgb_shape,
        camera_info_shape=camera_info_shape,
    )
    if xyz is None:
        return None

    sx, sy, sz = estimate_3d_bbox_size(
        det=det,
        depth_m=depth_m,
        K=K,
        rgb_shape=rgb_shape,
        camera_info_shape=camera_info_shape,
    )
    return Detection3DItem(
        detection_2d=det,
        x=xyz[0],
        y=xyz[1],
        z=xyz[2],
        size_x=sx,
        size_y=sy,
        size_z=sz,
    )


def decode_compressed_bgr(data: bytes) -> Optional[np.ndarray]:
    """Decode JPEG/PNG compressed image bytes into a BGR uint8 array."""
    buf = np.frombuffer(data, dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def draw_debug_overlay(
    bgr_image: np.ndarray,
    detections_2d: Iterable[Detection2DItem],
    detections_3d: Iterable[Detection3DItem],
    primary_det: Optional[Detection2DItem] = None,
) -> np.ndarray:
    """Draw 2D bounding boxes and 3D (X, Y, Z) distance labels onto a debug frame."""
    vis = bgr_image.copy()
    det3d_by_box = {
        (round(d.detection_2d.x1, 1), round(d.detection_2d.y1, 1), round(d.detection_2d.x2, 1), round(d.detection_2d.y2, 1)): d
        for d in detections_3d
    }

    for det in detections_2d:
        key = (round(det.x1, 1), round(det.y1, 1), round(det.x2, 1), round(det.y2, 1))
        is_primary = primary_det is not None and det == primary_det
        color = (0, 255, 0) if is_primary else (0, 200, 255)
        x1, y1, x2, y2 = int(round(det.x1)), int(round(det.y1)), int(round(det.x2)), int(round(det.y2))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        tid_str = f'#{det.track_id} ' if det.track_id is not None else ''
        label = f'{tid_str}{det.class_name} {det.confidence:.2f}'
        d3 = det3d_by_box.get(key)
        if d3 is not None:
            label += f' | Z={d3.z:.2f}m ({d3.x:+.2f},{d3.y:+.2f})'

        ty = max(18, y1 - 8)
        cv2.putText(vis, label, (x1, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)

    return vis
