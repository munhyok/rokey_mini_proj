"""담당 B: 웹캠 픽셀 → map 좌표, 로봇 3D 검출 → 칼만 필터 위치·속도, 놓친 RC카의 위치 예측, 더미 지도."""

import math
from pathlib import Path
from threading import Lock

import cv2
from geometry_msgs.msg import PointStamped, Pose, PoseArray
from nav_msgs.msg import OccupancyGrid, Odometry
import numpy as np
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
import tf2_geometry_msgs  # noqa: F401  (PointStamped 변환 등록)
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection2DArray, Detection3DArray
import yaml

from rc_car_system.logic import clamp_to_free, DummyMemory, ImmKalman, ParticleSearch, pixel_to_map
from rc_car_system.util import (
    best_target, BUNDLED_CALIB, DUMMY, load_homography, run, stamp_sec, USER_CALIB, USER_LENS)


class FreeSpace:
    """사전 지도에서 빈 바닥인지 확인 (맵 밖·장애물·미탐색 좌표 폐기용)."""

    def __init__(self, yaml_path, margin=0.15):
        path = Path(yaml_path).expanduser()
        cfg = yaml.safe_load(path.read_text())
        img = cv2.imread(str(path.parent / cfg['image']), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise RuntimeError(f'지도 이미지를 읽을 수 없음: {cfg["image"]}')
        occ = img / 255.0 if cfg['negate'] else (255 - img.astype(float)) / 255.0
        self.res = cfg['resolution']
        free = (occ < cfg['free_thresh']).astype(np.uint8)
        # 벽에 붙은 차를 버리지 않도록 빈 바닥에서 margin 안까지 허용
        r = round(margin / self.res)
        free = cv2.dilate(free, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        self.free = np.flipud(free)  # 0번 행 = 지도 아래쪽
        self.origin = cfg['origin']

    def __call__(self, x, y):
        col = int(np.floor((x - self.origin[0]) / self.res))
        row = int(np.floor((y - self.origin[1]) / self.res))
        h, w = self.free.shape
        return 0 <= row < h and 0 <= col < w and bool(self.free[row, col])


class MapWebcamSync(Node):
    def __init__(self):
        super().__init__('map_webcam_sync_node')
        self.declare_parameter('homography_file', '')  # 비우면 util.USER_CALIB → BUNDLED_CALIB
        self.declare_parameter('map_yaml', '')  # 비우면 맵 밖 좌표 검사를 하지 않음
        self.declare_parameter('odom_frame', 'odom')
        self.odom = self.get_parameter('odom_frame').value

        h_file = self.get_parameter('homography_file').value
        if h_file:
            h_file = Path(h_file).expanduser()
        else:
            h_file = USER_CALIB if USER_CALIB.is_file() else BUNDLED_CALIB
        self.H, self.undistort = load_homography(h_file, USER_LENS)
        if self.H is None:
            self.get_logger().error(
                f'보정값 없음: {h_file} → 웹캠 좌표를 발행하지 않음. '
                'calibrate_homography 를 실행하세요.')
        else:
            self.get_logger().info(f'웹캠 보정: {h_file} (웹캠을 움직였으면 다시 보정)'
                                   + (' + 렌즈 왜곡 보정' if self.undistort else ''))
        map_yaml = self.get_parameter('map_yaml').value
        self.is_free = FreeSpace(map_yaml) if map_yaml else None
        if self.is_free is None:
            self.get_logger().warning('map_yaml 이 없어 맵 밖 좌표를 거르지 않음')

        self.declare_parameter('webcam_std', 0.10)       # 웹캠 좌표 오차 (m): bbox 하단이 차 중심과 달라 로봇보다 큼
        self.declare_parameter('predict_tau_sec', 1.5)   # 놓친 차의 속도가 줄어드는 시간상수
        self.declare_parameter('predict_horizon_sec', 5.0)  # 마지막 측정 뒤 예측을 내보내는 시간
        self.declare_parameter('particle_delay_sec', 1.0)  # 이 시간 넘게 못 보면 확률 지도로 찾음
        self.particle_delay = float(self.get_parameter('particle_delay_sec').value)
        self.webcam_std = float(self.get_parameter('webcam_std').value)
        self.tau = float(self.get_parameter('predict_tau_sec').value)
        self.horizon = float(self.get_parameter('predict_horizon_sec').value)

        self.kf = ImmKalman()         # 추적용: 로봇 측정만, odom 좌표
        self.search_kf = ImmKalman()  # 탐색용: 웹캠 + 로봇 측정, map 좌표
        self.search_lock = Lock()     # 웹캠·로봇 콜백이 동시에 씀
        self.particles = ParticleSearch(self.is_free) if self.is_free else None
        self.particle_start = None    # 점을 뿌린 측정의 시각
        self.empty_view = None        # 차가 없는 로봇 영상의 (받은 시각, 카메라 위치, 방향)
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)

        self.webcam_pub = self.create_publisher(PointStamped, '/rc_car/webcam_point', 1)
        self.state_pub = self.create_publisher(Odometry, '/rc_car/target_state', 10)
        self.point_pub = self.create_publisher(PointStamped, '/rc_car/target_point', 1)
        self.predict_pub = self.create_publisher(PointStamped, '/rc_car/predicted_point', 1)
        self.particle_pub = self.create_publisher(PoseArray, '/rc_car/particles', 1)  # 보기용
        self.create_timer(0.2, self.on_predict)
        # TF를 기다리는 동안 웹캠 처리가 막히지 않도록 그룹을 나눔
        self.create_subscription(Detection2DArray, '/webcam/detections', self.on_webcam, 1,
                                 callback_group=MutuallyExclusiveCallbackGroup())
        self.create_subscription(Detection3DArray, '/rc_car/detection_3d', self.on_robot, 1,
                                 callback_group=MutuallyExclusiveCallbackGroup())

        self.declare_parameter('robot_ns', '/robot4')
        self.declare_parameter('dummy_radius', 0.17)     # 지도에 그릴 반지름 (m)
        self.declare_parameter('dummy_min_score', 0.5)
        self.dummy_radius = float(self.get_parameter('dummy_radius').value)
        self.dummy_score = float(self.get_parameter('dummy_min_score').value)
        self.dummies = DummyMemory()
        self.sent_dummies = None   # 마지막으로 발행한 위치
        self.map = None            # 원래 지도 (OccupancyGrid)
        ns = self.get_parameter('robot_ns').value
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        group = MutuallyExclusiveCallbackGroup()
        self.dummy_pub = self.create_publisher(PoseArray, '/dummy/positions', latched)
        self.dummy_map_pub = self.create_publisher(OccupancyGrid, f'{ns}/dummy_map', latched)
        self.create_subscription(OccupancyGrid, f'{ns}/map', self.on_map, latched,
                                 callback_group=group)
        self.create_subscription(Detection3DArray, '/dummy/detection_3d', self.on_dummies, 1,
                                 callback_group=group)

    # ---------- 더미 ----------
    def on_map(self, msg):
        self.map = msg
        self.publish_dummies()  # 더미가 없어도 빈 지도를 보내야 Nav2 가 시작함

    def to_map(self, header, *points):
        """카메라 좌표의 점들 → map. 촬영 시각의 odom 과 최신 map→odom 을 쓴다."""
        out = []
        for x, y, z in points:
            p = PointStamped(header=header)
            p.point.x, p.point.y, p.point.z = x, y, z
            p = self.tf.transform(p, self.odom, timeout=Duration(seconds=0.1))
            p.header.stamp = Time().to_msg()
            q = self.tf.transform(p, 'map').point
            out.append((q.x, q.y))
        return out

    def on_dummies(self, msg):
        points = []
        for d in msg.detections:
            if any(r.hypothesis.class_id == DUMMY and r.hypothesis.score >= self.dummy_score
                   for r in d.results):
                p = d.bbox.center.position
                far = 1 + 0.06 / max(math.hypot(p.x, p.z), 0.1)  # 잰 곳은 앞면 → 6cm 뒤가 중심
                points.append((p.x * far, p.y, p.z * far))
        try:
            cam, ahead, *seen = self.to_map(msg.header, (0., 0., 0.), (0., 0., 1.), *points)
        except TransformException as e:
            self.get_logger().warning(f'TF 실패, 더미 버림: {e}', throttle_duration_sec=5.0)
            return
        with self.search_lock:
            fresh = (self.search_kf.x is not None
                     and abs(stamp_sec(msg.header.stamp) - self.search_kf.t) < 1.0)
            car = tuple(float(v) for v in self.search_kf.x[:2]) if fresh else None
        yaw = math.atan2(ahead[1] - cam[1], ahead[0] - cam[0])
        self.empty_view = None if fresh else (self.get_clock().now().nanoseconds * 1e-9, cam, yaw)
        self.dummies.update(seen, cam, yaw, car)
        now, old = self.dummies.positions(), self.sent_dummies
        # 조금 흔들리는 것은 다시 보내지 않음
        if old is None or len(now) != len(old) or any(
                math.dist(a, b) > 0.05 for a, b in zip(now, old)):
            self.publish_dummies()

    def publish_dummies(self):
        points = self.dummies.positions()
        if points != (self.sent_dummies or []):
            self.get_logger().info(
                '더미: ' + (', '.join(f'({x:.2f}, {y:.2f})' for x, y in points) or '없음'))
        self.sent_dummies = points
        msg = PoseArray()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in points:
            pose = Pose()
            pose.position.x, pose.position.y = x, y
            msg.poses.append(pose)
        self.dummy_pub.publish(msg)
        if self.map is None:
            return
        info = self.map.info
        grid = np.array(self.map.data, dtype=np.int8).reshape(info.height, info.width)
        rows, cols = np.mgrid[:info.height, :info.width]
        gx = info.origin.position.x + (cols + 0.5) * info.resolution
        gy = info.origin.position.y + (rows + 0.5) * info.resolution
        for x, y in points:
            grid[np.hypot(gx - x, gy - y) <= self.dummy_radius] = 100
        out = OccupancyGrid(info=info)
        out.header.frame_id = self.map.header.frame_id
        out.header.stamp = msg.header.stamp
        out.data = grid.ravel().tolist()
        self.dummy_map_pub.publish(out)

    def on_webcam(self, msg):
        car = best_target(msg)
        if car is None or self.H is None:
            return
        box = car.bbox
        pixel = box.center.position.x, box.center.position.y + box.size_y / 2  # 바닥 접점
        if self.undistort:
            pixel = self.undistort([pixel])[0]
        point = pixel_to_map(self.H, *pixel)
        if point is None or (self.is_free and not self.is_free(*point)):
            self.get_logger().warning(f'맵 밖 좌표 폐기: {point}', throttle_duration_sec=5.0)
            return
        out = PointStamped()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = 'map'
        out.point.x, out.point.y = point
        self.webcam_pub.publish(out)
        with self.search_lock:
            self.search_kf.update(*point, stamp_sec(msg.header.stamp), self.webcam_std)

    def on_predict(self):
        """RC카의 현재 예상 위치. 로봇 시야 밖이어도 웹캠이 보면 실제 위치, 둘 다 못 보면 예측."""
        now = self.get_clock().now()
        t = now.nanoseconds * 1e-9
        with self.search_lock:
            if self.search_kf.x is None or t - self.search_kf.t > self.horizon:
                return
            start = tuple(float(v) for v in self.search_kf.x[:2])
            point = self.search_kf.predict_ahead(t, self.tau)
            lost = t - self.search_kf.t > self.particle_delay
            if self.particles and lost and self.particle_start != self.search_kf.t:
                self.particles.start(self.search_kf)
                self.particle_start = self.search_kf.t
        if self.particles and lost:
            self.particles.step(t)
            view = self.empty_view
            if view and t - view[0] < 0.5:
                self.particles.clear(*view[1:])
            point = self.particles.best()
            self.publish_particles(now)
        elif self.is_free:
            point = clamp_to_free(self.is_free, start, point)
        out = PointStamped()
        out.header.stamp = now.to_msg()
        out.header.frame_id = 'map'
        out.point.x, out.point.y = point
        self.predict_pub.publish(out)

    def publish_particles(self, now):
        """확률 지도의 점들. map_view 나 RViz 의 PoseArray 로 본다."""
        if self.particle_pub.get_subscription_count() == 0:
            return
        msg = PoseArray()
        msg.header.frame_id = 'map'
        msg.header.stamp = now.to_msg()
        for x, y, yaw in self.particles.p[:, :3]:
            pose = Pose()
            pose.position.x, pose.position.y = float(x), float(y)
            pose.orientation.z, pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
            msg.poses.append(pose)
        self.particle_pub.publish(msg)

    def on_robot(self, msg):
        """측정이 없으면 발행하지 않는다. 짧은 공백은 D가 속도로 예측한다."""
        car = best_target(msg)
        if car is None:
            return
        cam = PointStamped(header=msg.header, point=car.bbox.center.position)
        try:
            p = self.tf.transform(cam, self.odom, timeout=Duration(seconds=0.1)).point
        except TransformException as e:
            self.get_logger().warning(f'TF 실패, 측정 버림: {e}', throttle_duration_sec=5.0)
            return
        if not self.kf.update(p.x, p.y, stamp_sec(msg.header.stamp)):
            return
        x, y, vx, vy = (float(v) for v in self.kf.x)

        state = Odometry()
        state.header.stamp = msg.header.stamp
        state.header.frame_id = self.odom
        state.child_frame_id = self.odom  # 속도도 odom 축 기준
        state.pose.pose.position.x = x
        state.pose.pose.position.y = y
        state.pose.pose.orientation.w = 1.0
        state.twist.twist.linear.x = vx
        state.twist.twist.linear.y = vy
        self.state_pub.publish(state)

        point = PointStamped(header=state.header, point=state.pose.pose.position)
        try:
            # map→odom 은 천천히 바뀌므로 최신값을 써서 AMCL 주기를 기다리지 않음
            point.header.stamp = Time().to_msg()
            in_map = self.tf.transform(point, 'map')
        except TransformException as e:
            self.get_logger().warning(f'map TF 실패: {e}', throttle_duration_sec=5.0)
            return
        in_map.header.stamp = msg.header.stamp
        in_map.point.z = 0.0
        self.point_pub.publish(in_map)
        with self.search_lock:
            self.search_kf.update(in_map.point.x, in_map.point.y, stamp_sec(msg.header.stamp))


def main():
    run(MapWebcamSync, MultiThreadedExecutor)


if __name__ == '__main__':
    main()
