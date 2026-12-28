"""웹캠에서 RC카를 감지해 감지 상태를 ROS 2 토픽으로 내보내는 노드.

발행 토픽
  /webcam/car_detected       std_msgs/Bool                감지 상태 (약 5 Hz로 계속 발행)
  /webcam/image/compressed   sensor_msgs/CompressedImage  상자가 그려진 확인용 영상 (끌 수 있음)
  /rc_car/webcam_point       geometry_msgs/PointStamped   RC카의 지도 좌표 (frame_id: map, 미터)
                             Reliable, depth 1. 이름은 point_topic 파라미터로 바꿀 수 있다.

지도 좌표
  calibration/homography.json 이 있을 때만 발행한다. 이 파일은 calibrate_webcam_map.py로 만든다.
  파일이 없으면 좌표만 안 나가고 나머지는 그대로 동작한다.
  감지 상태가 True이고 그 프레임에 차가 보일 때만 발행한다.
  좌표는 상자 아랫변 가운데(바닥에 닿은 쪽)를 지도에 옮긴 값이라, 차 중심보다
  카메라 쪽으로 차 길이의 절반쯤 가깝게 나온다.

잘못된 좌표 거르기
  ../maps/map.yaml (로봇 지도)이 있으면, 지도 밖이거나 주변 map_margin(기본 0.15 m) 안에
  빈 바닥이 하나도 없는 좌표는 발행하지 않는다. 벽에 붙은 차는 좌표가 벽 칸에 걸쳐도
  바로 옆이 빈 바닥이라 버려지지 않는다. 지도 파일이 없으면 거르지 않고 그대로 발행한다.

판정
  ON_FRAMES(기본 5) 프레임 연속으로 보이면 True,
  OFF_FRAMES(기본 15) 프레임 연속으로 안 보이면 False.

실행
  source /opt/ros/jazzy/setup.bash      # ROS 2 환경
  source ~/yolo/bin/activate            # YOLO 가상환경 (각자 만든 이름)
  python webcam/webcam_detector.py      # 저장소 맨 위 폴더에서

값 바꾸기 (예)
  python webcam/webcam_detector.py --ros-args -p camera:=0 -p conf:=0.4 -p show:=false

기본으로 읽는 파일 (저장소 기준)
  models/yolo26n.pt                     감지 모델   (model 파라미터)
  webcam/calibration/homography.json    지도 보정   (calibration 파라미터)
  maps/map.yaml                         로봇 지도   (map_yaml 파라미터)
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Bool
import torch
from ultralytics import YOLO

torch.backends.cudnn.enabled = False

# 기본 경로는 이 파일의 위치를 기준으로 잡는다. 저장소를 어디에 받아도 그대로 동작한다.
HERE = Path(__file__).resolve().parent   # <저장소>/webcam
REPO = HERE.parent                        # <저장소>
DEFAULT_MODEL = str(REPO / "models" / "webcam_yolo26n.pt")
DEFAULT_CALIB = str(HERE / "calibration" / "homography.json")
DEFAULT_ROI = str(HERE / "calibration" / "roi.json")
DEFAULT_MAP = str(REPO / "maps" / "map.yaml")


class FloorMap:
    """로봇 지도(map.yaml + pgm)에서 '차가 있을 수 있는 자리'인지 알려준다."""

    def __init__(self, yaml_path, margin):
        import yaml
        ypath = Path(yaml_path)
        info = yaml.safe_load(ypath.read_text(encoding="utf-8"))
        img = cv2.imread(str(ypath.parent / info["image"]), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"지도 그림을 못 읽었어요: {info['image']}")
        self.res = float(info["resolution"])
        self.ox, self.oy, yaw = (float(v) for v in info["origin"][:3])
        if abs(yaw) > 1e-6:
            raise ValueError("origin의 회전이 0이 아닌 지도는 지원하지 않아요")
        # nav2 map_server와 같은 방식으로 빈 바닥을 고른다
        occ = img.astype(np.float32) / 255.0
        if not int(info.get("negate", 0)):
            occ = 1.0 - occ
        free = (occ < float(info.get("free_thresh", 0.196))).astype(np.uint8)
        # 빈 바닥에서 margin 안에 있는 칸까지 허용 (지도 한 칸의 오차와 벽에 붙은 차를 위해)
        r = int(round(max(margin, 0.0) / self.res))
        if r > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            free = cv2.dilate(free, k)
        self.ok = free.astype(bool)
        self.h, self.w = self.ok.shape

    def allows(self, x, y):
        col = int(np.floor((x - self.ox) / self.res))
        row = self.h - 1 - int(np.floor((y - self.oy) / self.res))
        if not (0 <= col < self.w and 0 <= row < self.h):
            return False
        return bool(self.ok[row, col])


def load_calibration(path):
    """보정 파일에서 (H, 보정할 때의 영상 크기)를 읽는다. 쓸 수 없으면 (None, 이유)."""
    p = Path(path)
    if not p.is_file():
        return None, "파일이 없어요"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        H = np.array(data["H"], dtype=np.float64)
        size = data.get("image_size")
    except (ValueError, KeyError, TypeError) as e:
        return None, f"읽지 못했어요 ({e})"
    if H.shape != (3, 3) or not np.all(np.isfinite(H)):
        return None, "변환 행렬이 아직 없어요 (점이 4개 미만이거나 한 줄로 늘어섬)"
    return H, size


def load_roi(path):
    """ROI JSON에서 (points, image_size)를 읽는다. 없거나 비어 있으면 (None, None)."""
    p = Path(path)
    if not p.is_file():
        return None, None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        pts = data.get("points") or []
        size = data.get("image_size")
        if len(pts) < 3:
            return None, None
        return [(float(pt[0]), float(pt[1])) for pt in pts], size
    except (ValueError, KeyError, TypeError, IndexError):
        return None, None


def save_roi(path, points, frame_shape):
    """ROI 다각형 꼭짓점을 JSON으로 저장한다."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    h, w = frame_shape[:2]
    data = {
        "image_size": [int(w), int(h)],
        "points": [[round(float(x), 1), round(float(y), 1)] for x, y in (points or [])],
    }
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")


def pixel_to_map(H, u, v):
    """픽셀 (u, v)를 지도 (x, y)로. 계산할 수 없는 자리면 None."""
    x, y, w = H @ np.array([u, v, 1.0])
    if abs(w) < 1e-9:
        return None
    x, y = x / w, y / w
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    return float(x), float(y)


class Debounce:
    """연속 프레임 판정. 켜는 기준과 끄는 기준이 달라 신호가 깜빡이지 않는다."""

    def __init__(self, on_frames, off_frames):
        self.on_frames = max(1, on_frames)
        self.off_frames = max(1, off_frames)
        self.hits = 0      # 연속으로 보인 프레임 수
        self.misses = 0    # 연속으로 안 보인 프레임 수
        self.state = False

    def update(self, seen):
        """이번 프레임에서 보였는지를 넣는다. 상태가 바뀌었으면 True를 돌려준다."""
        if seen:
            self.hits += 1
            self.misses = 0
        else:
            self.misses += 1
            self.hits = 0
        before = self.state
        if not self.state and self.hits >= self.on_frames:
            self.state = True
        elif self.state and self.misses >= self.off_frames:
            self.state = False
        return self.state != before

    def reset(self):
        """카메라가 끊겼을 때처럼 판단할 근거가 없어지면 처음으로 돌린다."""
        before = self.state
        self.hits = self.misses = 0
        self.state = False
        return before


class WebcamDetector(Node):
    def __init__(self):
        super().__init__("webcam_detector", enable_rosout=False)
        p = self.declare_parameter
        self.model_path = p("model", DEFAULT_MODEL).value
        self.camera = p("camera", 2).value
        self.width = p("width", 1280).value
        self.height = p("height", 720).value
        self.conf = p("conf", 0.25).value
        self.imgsz = p("imgsz", 0).value                # 0이면 모델 기본값
        self.class_name = p("class_name", "Car").value.lower()
        self.publish_hz = p("publish_hz", 5.0).value
        self.publish_image = p("publish_image", True).value
        self.image_width = p("image_width", 640).value  # 확인용 영상 가로 크기
        self.show = p("show", True).value               # PC 화면에 창 띄우기
        self.debounce = Debounce(p("on_frames", 5).value, p("off_frames", 15).value)
        self.calib_path = p("calibration", DEFAULT_CALIB).value
        self.roi_path = p("roi_path", DEFAULT_ROI).value
        self.roi_enabled = bool(p("use_roi", True).value)
        self.armed = bool(p("start_armed", not self.show).value)
        # 상자의 어느 높이를 차 위치로 볼지. 1.0은 아랫변(바닥), 0.5는 상자 가운데
        self.box_anchor = min(max(float(p("box_anchor", 1.0).value), 0.0), 1.0)

        self.pub_state = self.create_publisher(Bool, "/webcam/car_detected", 10)
        self.pub_image = self.create_publisher(
            CompressedImage, "/webcam/image/compressed", 1)

        self.point_topic = p("point_topic", "/rc_car/webcam_point").value
        self.map_yaml = p("map_yaml", DEFAULT_MAP).value
        self.map_margin = float(p("map_margin", 0.15).value)
        # Reliable, 최신 1개만 (depth 1)
        self.pub_point = self.create_publisher(PointStamped, self.point_topic, 1)

        self.floor = None
        try:
            self.floor = FloorMap(self.map_yaml, self.map_margin)
            self.get_logger().info(f"지도를 읽었어요. 지도 밖 좌표는 버려요: {self.map_yaml}")
        except Exception as e:  # 지도가 없거나 못 읽어도 노드는 돌아야 한다
            self.get_logger().warn(
                f"지도를 쓸 수 없어서 좌표를 거르지 않아요: {e} [{self.map_yaml}]")
        self.last_reject_log = 0.0

        self.H, info = load_calibration(self.calib_path)
        self.calib_size = info if self.H is not None else None
        if self.H is None:
            self.get_logger().warn(
                f"지도 보정을 쓸 수 없어서 좌표는 발행하지 않아요: {info} [{self.calib_path}]")
        else:
            self.get_logger().info(f"지도 보정을 읽었어요: {self.calib_path}")
        self.size_warned = False
        self.roi_points, self.roi_size = load_roi(self.roi_path)
        if self.roi_points:
            status_txt = "ON" if self.roi_enabled else "OFF"
            self.get_logger().info(
                f"ROI를 읽었어요 ({len(self.roi_points)}개 꼭짓점, {status_txt}): {self.roi_path}")
        else:
            self.get_logger().info(
                "ROI 미설정 (전체 화면 감지). 창에서 r(사각형) / p(다각형) / o(ROI 온오프) 키 사용 가능")
        if not self.armed:
            self.get_logger().info(
                "대기 모드(STANDBY)로 시작합니다. ROI 확인/지정 후 [s] 또는 [Space] 키로 탐지를 시작하세요.")

        self.model = YOLO(self.model_path)
        names = [str(n).lower() for n in self.model.names.values()]
        self.get_logger().info(f"모델 클래스: {self.model.names}")
        if self.class_name not in names:
            self.get_logger().error(
                f"모델에 '{self.class_name}' 클래스가 없어요. class_name 값을 확인하세요.")

        self.cap = None
        self.period = 1.0 / max(self.publish_hz, 0.1)
        self.last_pub = 0.0
        self.last_frame = time.monotonic()
        self.fps = 0.0

    # ---------- 카메라 ----------
    def open_camera(self):
        if self.cap is not None:
            self.cap.release()
        cap = cv2.VideoCapture(self.camera, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap = cap
        if cap.isOpened():
            self.get_logger().info(
                f"카메라 {self.camera}번 열림: "
                f"{int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
                f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}")
        return cap.isOpened()

    # ---------- 발행 ----------
    def publish_state(self):
        self.pub_state.publish(Bool(data=self.debounce.state))

    def publish_view(self, view):
        if self.pub_image.get_subscription_count() == 0:
            return  # 보는 사람이 없으면 압축하지 않는다
        h, w = view.shape[:2]
        if 0 < self.image_width < w:
            view = cv2.resize(view, (self.image_width, h * self.image_width // w))
        ok, jpg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ok:
            return
        msg = CompressedImage()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "webcam"
        msg.format = "jpeg"
        msg.data = jpg.tobytes()
        self.pub_image.publish(msg)

    # ---------- ROI ----------
    def _scaled_roi_polygon(self, frame_shape):
        """현재 프레임 크기에 맞게 스케일된 ROI 다각형(int32 ndarray) 반환. 비활성/미설정 시 None."""
        if not self.roi_enabled or not self.roi_points or len(self.roi_points) < 3:
            return None
        fh, fw = frame_shape[:2]
        if self.roi_size and len(self.roi_size) == 2 and self.roi_size[0] > 0 and self.roi_size[1] > 0:
            sx = fw / float(self.roi_size[0])
            sy = fh / float(self.roi_size[1])
        else:
            sx, sy = 1.0, 1.0
        pts = np.array([[int(round(x * sx)), int(round(y * sy))] for x, y in self.roi_points],
                       dtype=np.int32)
        return pts

    def _in_roi(self, u, v, frame_shape):
        poly = self._scaled_roi_polygon(frame_shape)
        if poly is None:
            return True
        return cv2.pointPolygonTest(poly, (float(u), float(v)), False) >= 0

    def _select_polygon_roi(self, frame):
        """마우스 클릭으로 다각형 ROI 꼭짓점 지정 (Enter/Space 확정, 우클릭 취소, Esc 중단)."""
        pts = []
        win = "Select Polygon ROI (Click: add | Right-click: undo | Enter: save | Esc: cancel)"

        def on_mouse(event, x, y, _flags, _param):
            if event == cv2.EVENT_LBUTTONDOWN:
                pts.append((float(x), float(y)))
            elif event == cv2.EVENT_RBUTTONDOWN and pts:
                pts.pop()

        cv2.namedWindow(win)
        cv2.setMouseCallback(win, on_mouse)
        confirmed = False
        while True:
            canvas = frame.copy()
            if pts:
                arr = np.array([[int(x), int(y)] for x, y in pts], dtype=np.int32)
                cv2.polylines(canvas, [arr], len(pts) >= 3, (0, 255, 255), 2)
                for i, (px, py) in enumerate(pts):
                    cv2.circle(canvas, (int(px), int(py)), 5, (0, 255, 0), -1)
                    cv2.putText(canvas, str(i + 1), (int(px) + 6, int(py) - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(
                canvas,
                f"Points: {len(pts)} | Left-click: add, Right-click: undo, Enter: save, Esc: cancel",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2,
            )
            cv2.imshow(win, canvas)
            key = cv2.waitKey(30) & 0xFF
            if key in (13, 32):  # Enter or Space
                if len(pts) >= 3:
                    confirmed = True
                    break
            elif key == 27:  # Esc
                break
            elif key in (8, ord("z")) and pts:  # Backspace or z
                pts.pop()
        cv2.destroyWindow(win)
        if confirmed:
            self.roi_points = pts
            self.roi_size = [int(frame.shape[1]), int(frame.shape[0])]
            self.roi_enabled = True
            save_roi(self.roi_path, self.roi_points, frame.shape)
            self.get_logger().info(f"다각형 ROI 저장 완료 ({len(pts)}점): {self.roi_path}")

    # ---------- 지도 좌표 ----------
    def best_car_pixel(self, result, frame_shape):
        """ROI 안에서 가장 확실한 차 상자의 기준점 픽셀 (u, v). 차가 없으면 None."""
        boxes = result.boxes
        best = None
        for cls, conf, xyxy in zip(
                boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()):
            if str(self.model.names[int(cls)]).lower() != self.class_name:
                continue
            x1, y1, x2, y2 = xyxy
            u = (x1 + x2) / 2.0
            v = y1 + (y2 - y1) * self.box_anchor
            if not self._in_roi(u, v, frame_shape):
                continue
            if best is None or conf > best[0]:
                best = (conf, (u, v))
        if best is None:
            return None
        return best[1]

    def car_map_point(self, pixel, frame_shape):
        """차의 픽셀을 지도 좌표로. 보정이 없거나 계산이 안 되면 None."""
        if self.H is None or pixel is None:
            return None
        u, v = pixel
        if self.calib_size:
            # 보정할 때와 영상 크기가 다르면 보정 때의 크기로 맞춘다
            cw, ch = self.calib_size
            fh, fw = frame_shape[:2]
            if (cw, ch) != (fw, fh):
                if not self.size_warned:
                    self.get_logger().warn(
                        f"영상 크기({fw}x{fh})가 보정할 때({cw}x{ch})와 달라서 비율로 맞춰요.")
                    self.size_warned = True
                u, v = u * cw / fw, v * ch / fh
        return pixel_to_map(self.H, u, v)

    def publish_point(self, xy):
        msg = PointStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "map"
        msg.point.x, msg.point.y, msg.point.z = xy[0], xy[1], 0.0
        self.pub_point.publish(msg)

    # ---------- 한 프레임 처리 ----------
    def step(self):
        """프레임 하나를 처리한다. 창에서 q를 누르면 False를 돌려준다."""
        ok, frame = (False, None)
        if self.cap is not None and self.cap.isOpened():
            ok, frame = self.cap.read()
        if not ok:
            # 카메라가 없으면 '안 보임'으로 발행하고 1초 뒤 다시 연다
            if self.debounce.reset():
                self.get_logger().warn("카메라가 끊겨서 감지 상태를 False로 내렸어요")
            self.publish_state()
            self.get_logger().warn("영상을 못 받았어요. 1초 뒤 카메라를 다시 열어요.")
            time.sleep(1.0)
            self.open_camera()
            return True

        if self.armed:
            kwargs = {"conf": self.conf, "verbose": False}
            if self.imgsz > 0:
                kwargs["imgsz"] = self.imgsz
            result = self.model(frame, **kwargs)[0]
            pixel = self.best_car_pixel(result, frame.shape)
            seen = pixel is not None
            changed = self.debounce.update(seen)
            xy = self.car_map_point(pixel, frame.shape)
            rejected = (xy is not None and self.floor is not None
                        and not self.floor.allows(*xy))
            if xy is not None and self.debounce.state:
                if not rejected:
                    self.publish_point(xy)
                elif time.monotonic() - self.last_reject_log > 2.0:
                    self.last_reject_log = time.monotonic()
                    self.get_logger().warn(
                        f"좌표 ({xy[0]:.2f}, {xy[1]:.2f})가 지도의 바닥 밖이라 버렸어요")
        else:
            result = None
            pixel = None
            xy = None
            rejected = False
            changed = self.debounce.reset()

        now = time.monotonic()
        dt = now - self.last_frame
        self.last_frame = now
        if dt > 0:
            self.fps = 0.9 * self.fps + 0.1 / dt if self.fps else 1.0 / dt

        if changed:
            if self.debounce.state:
                self.get_logger().info("RC카 감지됨 -> True")
            else:
                self.get_logger().info("RC카 사라짐 -> False")

        # 상태가 바뀌면 바로, 아니면 publish_hz 주기로 발행
        due = now - self.last_pub >= self.period
        if changed or due:
            self.publish_state()
        want_view = self.show or (self.publish_image and due)
        if want_view:
            d = self.debounce
            view = result.plot() if result is not None else frame.copy()
            poly = self._scaled_roi_polygon(view.shape)
            if poly is not None:
                overlay = view.copy()
                mask = np.zeros(view.shape[:2], dtype=np.uint8)
                cv2.fillPoly(mask, [poly], 255)
                overlay[mask == 0] = (overlay[mask == 0] * 0.45).astype(np.uint8)
                view = overlay
                cv2.polylines(view, [poly], True, (0, 255, 255), 2)
            has_roi_pts = bool(self.roi_points and len(self.roi_points) >= 3)
            roi_tag = "[ROI ON]" if poly is not None else ("[ROI OFF]" if has_roi_pts else "[NO ROI]")
            if self.armed:
                text = f"FPS {self.fps:.0f}  Car {min(d.hits, d.on_frames)}/{d.on_frames}"
                if d.state:
                    text += "  DETECTED"
                text += f"  {roi_tag}"
                cv2.putText(view, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (0, 0, 255), 2)
            else:
                cv2.putText(
                    view,
                    f"STANDBY {roi_tag} - Press [s] or [Space] to START",
                    (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (0, 255, 255),
                    2,
                )
            cv2.putText(
                view,
                "Keys: [s/Space]Start [o]ROI On/Off [r]Rect [p]Poly [c]Clear [q]Quit",
                (10, view.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (220, 220, 220),
                1,
            )
            if pixel is not None:
                c = (int(pixel[0]), int(pixel[1]))
                cv2.circle(view, c, 6, (0, 255, 0), -1)
                if xy is not None:
                    label = f"map ({xy[0]:.2f}, {xy[1]:.2f})"
                    color = (0, 255, 0)
                    if rejected:
                        label += " OUT"
                        color = (0, 0, 255)
                    cv2.putText(view, label, (c[0] + 10, c[1] + 25),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            if self.publish_image and due:
                self.publish_view(view)
            if self.show:
                cv2.imshow("webcam_detector", view)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    return False
                elif key in (ord("s"), 32):  # s or Space
                    self.armed = not self.armed
                    if not self.armed:
                        self.debounce.reset()
                        self.publish_state()
                    self.get_logger().info(
                        "탐지 시작 (ARMED)" if self.armed else "탐지 일시정지 (STANDBY)"
                    )
                elif key == ord("o"):
                    if self.roi_points and len(self.roi_points) >= 3:
                        self.roi_enabled = not self.roi_enabled
                        self.get_logger().info(
                            "ROI 활성화 (ON)" if self.roi_enabled else "ROI 비활성화 (OFF - 전체 화면 감지)"
                        )
                    else:
                        self.get_logger().warn("저장된 ROI가 없습니다. [r] 또는 [p]로 먼저 지정하세요.")
                elif key == ord("r"):
                    x, y, rw, rh = cv2.selectROI(
                        "webcam_detector", frame, showCrosshair=True, fromCenter=False
                    )
                    if rw > 5 and rh > 5:
                        self.roi_points = [
                            (float(x), float(y)),
                            (float(x + rw), float(y)),
                            (float(x + rw), float(y + rh)),
                            (float(x), float(y + rh)),
                        ]
                        self.roi_size = [int(frame.shape[1]), int(frame.shape[0])]
                        self.roi_enabled = True
                        save_roi(self.roi_path, self.roi_points, frame.shape)
                        self.get_logger().info(f"사각형 ROI 저장 완료: {self.roi_path}")
                elif key == ord("p"):
                    self._select_polygon_roi(frame)
                elif key == ord("c"):
                    self.roi_points = None
                    self.roi_size = None
                    save_roi(self.roi_path, [], frame.shape)
                    self.get_logger().info("ROI 해제됨 (전체 화면 감지)")
        if due:
            self.last_pub = now
        return True

    def close(self):
        if self.cap is not None:
            self.cap.release()
        if self.show:
            cv2.destroyAllWindows()


def main():
    rclpy.init()
    node = WebcamDetector()
    try:
        node.open_camera()
        while rclpy.ok() and node.step():
            rclpy.spin_once(node, timeout_sec=0.0)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
