"""확률 지도, 로봇, RC카, 더미를 지도 위에 그려 보여 준다: ros2 run rc_car_system map_view  (q = 끝내기)"""

import math
import time

import cv2
from geometry_msgs.msg import PointStamped, PoseArray
from nav_msgs.msg import OccupancyGrid
import numpy as np
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

from rc_car_system.logic import HALF_FOV
from rc_car_system.util import run

NS = '/robot4'
SCALE = 3  # 지도 한 칸(5cm)을 화면 3픽셀로


class MapView(Node):
    def __init__(self):
        super().__init__('map_view', cli_args=[
            '--ros-args', '-r', f'/tf:={NS}/tf', '-r', f'/tf_static:={NS}/tf_static'])
        self.declare_parameter('save', '')  # 파일 이름을 주면 창 대신 계속 그 파일에 저장
        self.save = self.get_parameter('save').value
        self.base = self.info = None
        self.state = '?'
        self.got = {}  # 이름: (받은 시각, [(x, y)])
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, f'{NS}/map', self.on_map, latched)
        self.create_subscription(String, '/mission/state', self.on_state, latched)
        self.create_subscription(
            PoseArray, '/dummy/positions', lambda m: self.keep('dummy', m), latched)
        self.create_subscription(
            PoseArray, '/rc_car/particles', lambda m: self.keep('particles', m), 1)
        for name in ('webcam_point', 'target_point', 'predicted_point'):
            self.create_subscription(PointStamped, f'/rc_car/{name}',
                                     lambda m, n=name: self.keep(n, m), 1)
        self.create_timer(0.1, self.draw)

    def on_state(self, msg):
        self.state = msg.data

    def keep(self, name, msg):
        points = [p.position for p in msg.poses] if isinstance(msg, PoseArray) else [msg.point]
        self.got[name] = time.monotonic(), [(p.x, p.y) for p in points]

    def fresh(self, name, sec=1.0):
        when, points = self.got.get(name, (-math.inf, []))
        return points if time.monotonic() - when < sec else []

    def on_map(self, msg):
        self.info = msg.info
        grid = np.array(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        gray = np.where(grid > 50, 0, np.where(grid >= 0, 255, 170)).astype(np.uint8)
        gray = cv2.resize(gray[::-1], None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
        self.base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def px(self, x, y):
        k = SCALE / self.info.resolution
        return (int((x - self.info.origin.position.x) * k),
                int(self.base.shape[0] - (y - self.info.origin.position.y) * k))

    def draw(self):
        if self.base is None:
            view = np.full((120, 460, 3), 255, np.uint8)
            cv2.putText(view, 'waiting for map...', (15, 65), 0, 0.8, (0, 0, 0), 2)
            return self.show(view)
        view = self.base.copy()
        particles = self.fresh('particles')
        if particles:  # 점이 몰린 곳일수록 진한 빨강
            heat = np.zeros(view.shape[:2], np.float32)
            for x, y in (self.px(*p) for p in particles):
                if 0 <= x < heat.shape[1] and 0 <= y < heat.shape[0]:
                    heat[y, x] += 1
            heat = cv2.GaussianBlur(heat, (0, 0), 0.25 / self.info.resolution * SCALE)
            a = (np.sqrt(heat / max(heat.max(), 1e-9)) * 0.85)[..., None]
            free = (self.base[..., :1] == 255)
            view = np.where(free, view * (1 - a) + np.array([40, 40, 230]) * a, view).astype(np.uint8)
            for p in particles:
                cv2.circle(view, self.px(*p), 1, (0, 0, 120), -1)
        for p in self.got.get('dummy', (0, []))[1]:
            x, y = self.px(*p)
            cv2.rectangle(view, (x - 7, y - 7), (x + 7, y + 7), (0, 140, 255), -1)
        for p in self.fresh('webcam_point'):
            cv2.circle(view, self.px(*p), 7, (0, 180, 0), -1)
        for p in self.fresh('target_point'):
            cv2.circle(view, self.px(*p), 7, (0, 180, 0), 2)
        for p in self.fresh('predicted_point'):
            cv2.drawMarker(view, self.px(*p), (200, 0, 200), cv2.MARKER_CROSS, 22, 2)
        try:
            t = self.tf.lookup_transform('map', 'base_link', Time()).transform
            yaw = 2 * math.atan2(t.rotation.z, t.rotation.w)
            x, y = self.px(t.translation.x, t.translation.y)
            r = int(2.5 / self.info.resolution * SCALE)
            for side in (-HALF_FOV, HALF_FOV):
                cv2.line(view, (x, y), (int(x + r * math.cos(yaw + side)),
                                        int(y - r * math.sin(yaw + side))), (230, 120, 0), 1)
            cv2.circle(view, (x, y), 10, (230, 120, 0), -1)
        except TransformException:
            pass
        mode = 'PARTICLES' if particles else (
            'SEEN / IMM' if self.fresh('predicted_point') else 'NO CAR DATA')
        panel = np.full((150, view.shape[1], 3), 255, np.uint8)
        for k, (text, color) in enumerate((
                (f'{self.state}  |  {mode}', (0, 0, 0)), ('blue: robot + view 2.5m', (230, 120, 0)),
                ('green: car (fill=webcam, ring=robot)', (0, 150, 0)),
                ('red: where the car may be', (40, 40, 230)),
                ('purple +: predicted   orange: dummy', (200, 0, 200)))):
            cv2.putText(panel, text, (8, 24 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
                        cv2.LINE_AA)
        self.show(np.vstack([panel, view]))

    def show(self, view):
        if self.save:
            cv2.imwrite(self.save, view)
            return
        cv2.imshow('map (q = quit)', view)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            raise KeyboardInterrupt


def main():
    run(MapView)


if __name__ == '__main__':
    main()
