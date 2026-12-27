"""담당 A: 고정 웹캠 영상 → /webcam/detections (YOLO11n)."""

from pathlib import Path

import cv2
import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
import torch
from ultralytics import YOLO
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from rc_car_system.util import IMAGE_QOS, run, TARGET

# 모델의 클래스 이름을 토픽 약속(rc_car / dummy)에 맞춤
CLASS_ALIAS = {'rc': 'rc_car'}


class WebcamVision(Node):
    def __init__(self):
        super().__init__('webcam_vision_node')
        self.declare_parameter('image_topic', '/webcam/image_raw/compressed')
        self.declare_parameter('model_path', str(Path(__file__).parent / 'webcam_11n.pt'))
        self.declare_parameter('conf_threshold', 0.4)
        self.declare_parameter('device', '')  # 비우면 자동 (GPU 있으면 GPU)
        self.conf = float(self.get_parameter('conf_threshold').value)
        self.device = self.get_parameter('device').value or None

        path = str(Path(self.get_parameter('model_path').value).expanduser())
        torch.backends.cudnn.enabled = False  # cuDNN 버전 충돌 회피 (car_tracker 와 같은 설정)
        self.model = YOLO(path)
        self.names = {i: CLASS_ALIAS.get(n, n) for i, n in self.model.names.items()}
        self.get_logger().info(f'YOLO: {path} {self.names}')
        if TARGET not in self.names.values():
            raise RuntimeError(f'모델에 {TARGET} 클래스가 없음: {self.model.names}')

        self.pub = self.create_publisher(Detection2DArray, '/webcam/detections', 10)
        self.create_subscription(
            CompressedImage, self.get_parameter('image_topic').value, self.on_image, IMAGE_QOS)

    def on_image(self, msg):
        """원본 해상도 픽셀 기준 bbox. 미검출이면 빈 배열. header(촬영 시각)는 그대로 전달."""
        if not msg.data:
            return
        frame = cv2.imdecode(np.frombuffer(msg.data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return
        result = self.model.predict(
            frame, conf=self.conf, device=self.device, agnostic_nms=True, verbose=False)[0]
        out = Detection2DArray(header=msg.header)
        for box in result.boxes:
            cx, cy, w, h = (float(v) for v in box.xywh[0])
            det = Detection2D(header=msg.header)
            det.bbox.center.position.x = cx
            det.bbox.center.position.y = cy
            det.bbox.size_x = w
            det.bbox.size_y = h
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = self.names[int(box.cls)]
            hyp.hypothesis.score = float(box.conf)
            det.results.append(hyp)
            out.detections.append(det)
        self.pub.publish(out)


def main():
    run(WebcamVision)


if __name__ == '__main__':
    main()
