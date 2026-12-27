"""webcam_vision_node: 고정 웹캠 영상에서 RC카를 감지해 결과를 ROS 2 토픽으로 내보내는 노드.

카메라를 직접 열지 않는다. usb_cam(또는 v4l2_camera)이 내보내는 영상 토픽을 구독한다.

구독
  /webcam/image_raw          sensor_msgs/Image            웹캠 RGB 영상 (image_topic 파라미터)

발행
  /webcam/detections         vision_msgs/Detection2DArray 영상마다 rc_car, dummy 상자와 신뢰도
  /webcam/car_detected       std_msgs/Bool                RC카 감지 상태 (약 5 Hz로 계속 발행)
  /rc_car/webcam_point       geometry_msgs/PointStamped   RC카의 지도 좌표 (frame_id: map, 미터)
                             publish_point:=false 로 끌 수 있다 (다른 노드가 이 토픽을 낼 때)
  /webcam/detection_image/compressed  sensor_msgs/CompressedImage
                             상자가 그려진 확인용 영상. 기본은 꺼져 있다 (publish_image)
                             이름은 image_out_topic 파라미터로 바꾼다

알고리즘
  YOLO 2클래스(Car, dummy)를 agnostic NMS로 추론한다. 한 물체에 두 클래스 상자가 겹치지 않는다.
  /webcam/detections 에는 둘 다 넣되, 모델의 Car는 rc_car라는 이름으로 내보낸다.
  판정에는 rc_car만 쓴다. ON_FRAMES(기본 5) 프레임 연속으로 보이면 True,
  OFF_FRAMES(기본 15) 프레임 연속으로 안 보이면 False.

영상 끊김
  영상이 1초(stale_sec) 넘게 안 오면 감지 횟수를 초기화하고 상태를 False로 내리며 경고한다.
  영상이 다시 오면 처음부터 다시 센다.

지도 좌표
  calibration/homography.json 이 있을 때만 발행한다. 이 파일은 calibrate_webcam_map.py로 만든다.
  감지 상태가 True이고 그 프레임에 rc_car가 보일 때만 발행한다.
  좌표는 상자 아랫변 가운데(바닥에 닿은 쪽)를 지도에 옮긴 값이라, 차 중심보다
  카메라 쪽으로 차 길이의 절반쯤 가깝게 나온다.
  지도(map_yaml)가 있으면 지도 밖이거나 주변 map_margin(기본 0.15 m) 안에
  빈 바닥이 없는 좌표는 버린다.

실행 (저장소 맨 위 폴더에서, 터미널 두 개)
  # 1) 카메라 드라이버
  source /opt/ros/jazzy/setup.bash
  ros2 run usb_cam usb_cam_node_exe --ros-args -r __ns:=/webcam \
      -p video_device:=/dev/video2 -p image_width:=1280 -p image_height:=720 \
      -p pixel_format:=mjpeg2rgb -p framerate:=30.0
  # 2) 감지 노드
  source /opt/ros/jazzy/setup.bash
  source ~/yolo/bin/activate            # ultralytics가 가상환경에 있을 때
  source install/setup.bash
  ros2 run webcam_vision webcam_vision_node

값 바꾸기 (예)
  ros2 run webcam_vision webcam_vision_node --ros-args -p conf:=0.4 -p show:=false

기본으로 읽는 파일 (webcam_vision/paths.py가 소스 폴더, 설치 폴더 순서로 찾는다)
  weights/webcam_detect.pt              감지 모델   (model 파라미터)
  calibration/homography.json           지도 보정   (calibration 파라미터)
  <저장소>/maps/map.yaml                로봇 지도   (map_yaml 파라미터. 못 찾으면 거르지 않는다)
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
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Bool
from ultralytics import YOLO

try:  # sudo apt install ros-jazzy-vision-msgs
    from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
except ImportError:
    Detection2DArray = None

try:  # ros2 run, python -m webcam_vision.webcam_vision_node
    from webcam_vision import paths
except ImportError:  # python webcam_vision/webcam_vision_node.py 로 바로 실행할 때
    import paths

# 기본 경로는 paths.py가 소스 폴더, 설치 폴더 순서로 찾는다.
DEFAULT_MODEL = str(paths.weight("webcam_detect.pt"))
DEFAULT_CALIB = str(paths.calibration())
DEFAULT_MAP = paths.find_map()   # 못 찾으면 빈 문자열. 그때는 좌표를 거르지 않는다


def image_to_bgr(msg):
    """sensor_msgs/Image를 OpenCV BGR 배열로. 모르는 형식이면 None. (cv_bridge를 쓰지 않는다)"""
    enc = msg.encoding.lower()
    h, w, step = msg.height, msg.width, msg.step
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1,
                "yuv422_yuy2": 2, "yuyv": 2, "yuv422": 2, "uyvy": 2}.get(enc)
    if channels is None or h * step > buf.size or step < w * channels:
        return None
    img = buf[:h * step].reshape(h, step)[:, :w * channels].reshape(h, w, channels)
    if enc == "bgr8":
        return np.ascontiguousarray(img)
    code = {"rgb8": cv2.COLOR_RGB2BGR, "rgba8": cv2.COLOR_RGBA2BGR,
            "bgra8": cv2.COLOR_BGRA2BGR, "mono8": cv2.COLOR_GRAY2BGR,
            "yuv422_yuy2": cv2.COLOR_YUV2BGR_YUY2, "yuyv": cv2.COLOR_YUV2BGR_YUY2,
            "yuv422": cv2.COLOR_YUV2BGR_UYVY, "uyvy": cv2.COLOR_YUV2BGR_UYVY}[enc]
    return cv2.cvtColor(img, code)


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


class WebcamVisionNode(Node):
    def __init__(self):
        super().__init__("webcam_vision_node")
        p = self.declare_parameter
        self.model_path = p("model", DEFAULT_MODEL).value
        self.image_topic = p("image_topic", "/webcam/image_raw").value
        # true면 <image_topic>/compressed (CompressedImage)를 구독한다. 원본 영상이 느릴 때 쓴다
        self.use_compressed = p("compressed", False).value
        self.conf = p("conf", 0.25).value
        self.imgsz = p("imgsz", 0).value                # 0이면 모델 기본값
        self.agnostic_nms = p("agnostic_nms", True).value
        self.class_name = p("class_name", "Car").value.lower()   # 모델 안의 이름
        self.out_class_name = p("out_class_name", "rc_car").value  # 내보낼 때의 이름
        self.stale_sec = float(p("stale_sec", 1.0).value)
        self.publish_hz = p("publish_hz", 5.0).value
        self.publish_image = p("publish_image", False).value
        self.image_width = p("image_width", 640).value  # 확인용 영상 가로 크기
        self.show = p("show", True).value               # PC 화면에 창 띄우기
        self.debounce = Debounce(p("on_frames", 5).value, p("off_frames", 15).value)
        self.calib_path = p("calibration", DEFAULT_CALIB).value
        # 상자의 어느 높이를 차 위치로 볼지. 1.0은 아랫변(바닥), 0.5는 상자 가운데
        self.box_anchor = min(max(float(p("box_anchor", 1.0).value), 0.0), 1.0)
        self.point_topic = p("point_topic", "/rc_car/webcam_point").value
        # false면 지도 좌표를 내지 않는다. 다른 노드(map_webcam_sync_node)가 같은 토픽을 낼 때 끈다
        self.publish_point_on = p("publish_point", True).value
        self.image_out_topic = p(
            "image_out_topic", "/webcam/detection_image/compressed").value
        self.detections_topic = p("detections_topic", "/webcam/detections").value
        self.map_yaml = p("map_yaml", DEFAULT_MAP).value
        self.map_margin = float(p("map_margin", 0.15).value)

        self.pub_state = self.create_publisher(Bool, "/webcam/car_detected", 10)
        # Reliable, 최신 1개만 (depth 1)
        self.pub_point = self.create_publisher(PointStamped, self.point_topic, 1)
        self.pub_image = self.create_publisher(
            CompressedImage, self.image_out_topic, 1)
        self.pub_det = None
        if Detection2DArray is None:
            self.get_logger().error(
                "vision_msgs가 없어서 /webcam/detections 는 발행하지 않아요. "
                "설치: sudo apt install ros-jazzy-vision-msgs")
        else:
            self.pub_det = self.create_publisher(Detection2DArray, self.detections_topic, 1)

        self.floor = None
        if not self.map_yaml:
            self.get_logger().warn(
                "지도(maps/map.yaml)를 못 찾아서 좌표를 거르지 않아요. "
                "-p map_yaml:=<경로> 로 알려 주세요.")
        else:
            try:
                self.floor = FloorMap(self.map_yaml, self.map_margin)
                self.get_logger().info(
                    f"지도를 읽었어요. 지도 밖 좌표는 버려요: {self.map_yaml}")
            except Exception as e:  # 지도가 없거나 못 읽어도 노드는 돌아야 한다
                self.get_logger().warn(
                    f"지도를 쓸 수 없어서 좌표를 거르지 않아요: {e} [{self.map_yaml}]")
        if not self.publish_point_on:
            self.get_logger().info(
                f"publish_point가 false라서 {self.point_topic} 은 발행하지 않아요.")
        self.last_reject_log = 0.0

        self.H, info = load_calibration(self.calib_path)
        self.calib_size = info if self.H is not None else None
        if self.H is None:
            self.get_logger().warn(
                f"지도 보정을 쓸 수 없어서 좌표는 발행하지 않아요: {info} [{self.calib_path}]")
        else:
            self.get_logger().info(f"지도 보정을 읽었어요: {self.calib_path}")
        self.size_warned = False
        self.enc_warned = False

        self.model = YOLO(self.model_path)
        names = [str(n).lower() for n in self.model.names.values()]
        self.get_logger().info(f"모델 클래스: {self.model.names}")
        if self.class_name not in names:
            self.get_logger().error(
                f"모델에 '{self.class_name}' 클래스가 없어요. class_name 값을 확인하세요.")

        self.quit = False
        self.started = time.monotonic()
        self.last_image = None       # 마지막 영상을 받은 시각. 아직 못 받았으면 None
        self.stale = False           # 영상 끊김 상태
        self.last_stale_log = 0.0
        self.last_view_pub = 0.0
        self.last_frame = time.monotonic()
        self.fps = 0.0

        # 최신 1장만 받는다 (밀린 영상은 버린다)
        if self.use_compressed:
            topic = self.image_topic.rstrip("/") + "/compressed"
            self.create_subscription(
                CompressedImage, topic, self.on_compressed, qos_profile_sensor_data)
        else:
            topic = self.image_topic
            self.create_subscription(Image, topic, self.on_image, qos_profile_sensor_data)
        self.get_logger().info(f"영상 토픽을 기다려요: {topic}")

        self.create_timer(1.0 / max(self.publish_hz, 0.1), self.publish_state)
        self.create_timer(0.2, self.check_stale)

    # ---------- 영상 받기 ----------
    def on_image(self, msg):
        frame = image_to_bgr(msg)
        if frame is None:
            if not self.enc_warned:
                self.get_logger().error(
                    f"모르는 영상 형식이에요: {msg.encoding} {msg.width}x{msg.height}")
                self.enc_warned = True
            return
        self.process(frame, msg.header)

    def on_compressed(self, msg):
        frame = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:
            self.process(frame, msg.header)

    def check_stale(self):
        """영상이 stale_sec 넘게 안 오면 감지 횟수를 초기화하고 경고한다."""
        now = time.monotonic()
        since = now - (self.last_image if self.last_image is not None else self.started)
        if since < self.stale_sec:
            return
        if not self.stale:
            self.stale = True
            was_on = self.debounce.reset()
            self.publish_state()
            if self.last_image is not None:
                self.get_logger().warn(
                    f"영상이 {self.stale_sec:.1f}초 넘게 안 와서 감지 횟수를 초기화했어요"
                    + (" (감지 상태 True -> False)" if was_on else ""))
            self.last_stale_log = now
        if now - self.last_stale_log >= 5.0:
            self.last_stale_log = now
            self.get_logger().warn(
                f"영상이 {since:.0f}초째 안 와요. 카메라 드라이버(usb_cam)가 켜져 있는지, "
                "토픽 이름이 맞는지 확인하세요.")

    # ---------- 발행 ----------
    def publish_state(self):
        self.pub_state.publish(Bool(data=self.debounce.state))

    def publish_detections(self, result, header):
        """이 영상의 모든 상자를 내보낸다. 상자가 없으면 빈 배열."""
        out = Detection2DArray()
        out.header = header
        boxes = result.boxes
        for cls, conf, (x1, y1, x2, y2) in zip(
                boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()):
            det = Detection2D()
            det.header = header
            det.bbox.center.position.x = (x1 + x2) / 2.0
            det.bbox.center.position.y = (y1 + y2) / 2.0
            det.bbox.size_x = float(x2 - x1)
            det.bbox.size_y = float(y2 - y1)
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = self.out_name(cls)
            hyp.hypothesis.score = float(conf)
            det.results.append(hyp)
            out.detections.append(det)
        self.pub_det.publish(out)

    def out_name(self, cls):
        """모델의 클래스 번호를 내보낼 이름으로. Car는 rc_car, 나머지는 소문자 그대로."""
        name = str(self.model.names[int(cls)]).lower()
        return self.out_class_name if name == self.class_name else name

    def publish_view(self, view, header):
        if self.pub_image.get_subscription_count() == 0:
            return  # 보는 사람이 없으면 압축하지 않는다
        h, w = view.shape[:2]
        if 0 < self.image_width < w:
            view = cv2.resize(view, (self.image_width, h * self.image_width // w))
        ok, jpg = cv2.imencode(".jpg", view, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ok:
            return
        msg = CompressedImage()
        msg.header = header
        msg.format = "jpeg"
        msg.data = jpg.tobytes()
        self.pub_image.publish(msg)

    # ---------- 지도 좌표 ----------
    def best_car_pixel(self, result):
        """가장 확실한 rc_car 상자의 기준점 픽셀 (u, v). 없으면 None."""
        boxes = result.boxes
        best = None
        for cls, conf, xyxy in zip(
                boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()):
            if str(self.model.names[int(cls)]).lower() != self.class_name:
                continue
            if best is None or conf > best[0]:
                best = (conf, xyxy)
        if best is None:
            return None
        x1, y1, x2, y2 = best[1]
        return (x1 + x2) / 2.0, y1 + (y2 - y1) * self.box_anchor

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

    def publish_point(self, xy, stamp):
        msg = PointStamped()
        msg.header.stamp = stamp
        msg.header.frame_id = "map"
        msg.point.x, msg.point.y, msg.point.z = xy[0], xy[1], 0.0
        self.pub_point.publish(msg)

    # ---------- 영상 한 장 처리 ----------
    def process(self, frame, header):
        now = time.monotonic()
        if self.stale:
            self.get_logger().info("영상이 다시 와요. 감지 횟수를 처음부터 세요.")
            self.stale = False
        elif self.last_image is None:
            self.get_logger().info(f"첫 영상을 받았어요: {frame.shape[1]}x{frame.shape[0]}")
        self.last_image = now

        kwargs = {"conf": self.conf, "verbose": False, "agnostic_nms": self.agnostic_nms}
        if self.imgsz > 0:
            kwargs["imgsz"] = self.imgsz
        result = self.model(frame, **kwargs)[0]

        # 추론이 오래 걸린 것을 영상 끊김으로 잘못 보지 않게, 끝난 시각으로 다시 적는다
        now = self.last_image = time.monotonic()

        if self.pub_det is not None:
            self.publish_detections(result, header)

        pixel = self.best_car_pixel(result)
        changed = self.debounce.update(pixel is not None)
        if changed:
            self.publish_state()   # 바뀌면 바로 알린다. 평소에는 타이머가 publish_hz로 보낸다
            if self.debounce.state:
                self.get_logger().info("RC카 감지됨 -> True")
            else:
                self.get_logger().info("RC카 사라짐 -> False")

        xy = self.car_map_point(pixel, frame.shape)
        rejected = (xy is not None and self.floor is not None
                    and not self.floor.allows(*xy))
        if xy is not None and self.debounce.state:
            if not rejected:
                if self.publish_point_on:
                    self.publish_point(xy, header.stamp)
            elif now - self.last_reject_log > 2.0:
                self.last_reject_log = now
                self.get_logger().warn(
                    f"좌표 ({xy[0]:.2f}, {xy[1]:.2f})가 지도의 바닥 밖이라 버렸어요")

        dt = now - self.last_frame
        self.last_frame = now
        if dt > 0:
            self.fps = 0.9 * self.fps + 0.1 / dt if self.fps else 1.0 / dt

        view_due = self.publish_image and now - self.last_view_pub >= 1.0 / max(self.publish_hz, 0.1)
        if not (self.show or view_due):
            return
        d = self.debounce
        view = result.plot()
        text = f"FPS {self.fps:.0f}  rc_car {min(d.hits, d.on_frames)}/{d.on_frames}"
        if d.state:
            text += "  DETECTED"
        cv2.putText(view, text, (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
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
        if view_due:
            self.last_view_pub = now
            self.publish_view(view, header)
        if self.show:
            cv2.imshow("webcam_vision_node", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                self.quit = True

    def close(self):
        if self.show:
            cv2.destroyAllWindows()


def main():
    rclpy.init()
    node = WebcamVisionNode()
    try:
        while rclpy.ok() and not node.quit:
            rclpy.spin_once(node, timeout_sec=0.1)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
