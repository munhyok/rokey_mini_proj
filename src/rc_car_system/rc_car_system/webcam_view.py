"""웹캠 영상에 인식 결과를 그려 창으로 보여 준다: ros2 run rc_car_system webcam_view  (q = 끝내기)"""

import time

import cv2
from geometry_msgs.msg import PointStamped
import numpy as np
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from vision_msgs.msg import Detection2DArray

from rc_car_system.util import IMAGE_QOS, run, TARGET

COLORS = {TARGET: (0, 200, 0)}  # RC카 초록, 나머지(더미) 주황


class WebcamView(Node):
    def __init__(self):
        super().__init__('webcam_view')
        self.declare_parameter('save', '')  # 파일 이름을 주면 창 대신 한 장 저장하고 끝냄
        self.save = self.get_parameter('save').value
        self.found = None   # (받은 시각, [(이름, 신뢰도, bbox)])
        self.point = None   # (받은 시각, x, y)
        self.create_subscription(Detection2DArray, '/webcam/detections', self.on_found, IMAGE_QOS)
        self.create_subscription(PointStamped, '/rc_car/webcam_point', self.on_point, IMAGE_QOS)
        self.create_subscription(
            CompressedImage, '/webcam/image_raw/compressed', self.on_image, IMAGE_QOS)

    def on_found(self, msg):
        self.found = (time.monotonic(), [
            (d.results[0].hypothesis.class_id, d.results[0].hypothesis.score, d.bbox)
            for d in msg.detections if d.results])

    def on_point(self, msg):
        self.point = (time.monotonic(), msg.point.x, msg.point.y)

    def on_image(self, msg):
        frame = cv2.imdecode(np.frombuffer(msg.data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return
        now = time.monotonic()
        if self.found is None or now - self.found[0] > 1.0:
            text = 'NO DETECTION MESSAGE'  # webcam_vision_node 가 꺼졌거나 멈춤
        else:
            for name, score, box in self.found[1]:
                x, y = box.center.position.x, box.center.position.y
                p1 = int(x - box.size_x / 2), int(y - box.size_y / 2)
                p2 = int(x + box.size_x / 2), int(y + box.size_y / 2)
                color = COLORS.get(name, (0, 140, 255))
                cv2.rectangle(frame, p1, p2, color, 2)
                cv2.putText(frame, f'{name} {score:.2f}', (p1[0], max(20, p1[1] - 7)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            text = f'rc_car: {sum(n == TARGET for n, _, _ in self.found[1])}'
            if self.point and now - self.point[0] < 1.0:
                text += f'   map ({self.point[1]:.2f}, {self.point[2]:.2f}) m'
        cv2.putText(frame, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
        cv2.putText(frame, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        if self.save:
            if self.found:
                cv2.imwrite(self.save, frame)
                raise KeyboardInterrupt
            return
        cv2.imshow('webcam (q = quit)', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            raise KeyboardInterrupt


def main():
    run(WebcamView)


if __name__ == '__main__':
    main()
