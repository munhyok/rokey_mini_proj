"""담당 D: /mission/state 지시대로 Nav2·도킹·추적 속도를 실행한다.

로봇을 움직이는 명령은 이 노드에서만 나간다. 액션은 한 번에 하나만 실행하고,
새 지시가 오면 이전 액션이 완전히 끝난 뒤 시작한다 (Nav2와 직접 속도 제어의 충돌 방지).
"""

import math

from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseArray, PoseStamped, TwistStamped
from irobot_create_msgs.action import Dock, Undock
from irobot_create_msgs.msg import DockStatus
from nav2_msgs.action import NavigateToPose, Spin
from nav_msgs.msg import OccupancyGrid, Odometry
import numpy as np
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection2DArray

from rc_car_system.logic import (
    follow_command, HALF_FOV, PATH_WIDTH, path_blocked, size_position, StandoffPlanner)
from rc_car_system.util import best_target, run, SENSOR_QOS, stamp_sec

# 추적 제어 기본값. 실측 전 임시값은 config/params.yaml 참고
FOLLOW = {
    'target_distance': 1.0,
    'distance_tolerance': 0.1,
    'size_px_m': 0.0,       # bbox 높이(px) x 거리(m). 0 = 크기로 거리를 계산하지 않음
    'size_weight': 0.15,
    'size_mismatch': 0.35,
    'v_max': 0.15,
    'w_max': 0.6,
    'kv': 0.5,
    'kw': 1.0,
    'near_turn_ratio': 0.6,
    'roi_ratio': 0.3,
}


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2))


class AmrController(Node):
    def __init__(self):
        super().__init__('amr_controller_node')
        self.declare_parameter('robot_ns', '/robot4')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('input_timeout_sec', 0.5)  # 입력이 이 시간 끊기면 속도 0
        self.declare_parameter('ready_timeout_sec', 30.0)  # 지도·로봇 위치를 기다리는 최대 시간
        self.declare_parameter('search_standoff', 1.0)  # 탐색·복구 때 RC카에서 떨어져 멈출 거리
        for name, value in FOLLOW.items():
            self.declare_parameter(name, value)
        ns = self.get_parameter('robot_ns').value
        self.base = self.get_parameter('base_frame').value
        self.timeout = float(self.get_parameter('input_timeout_sec').value)
        self.standoff = float(self.get_parameter('search_standoff').value)
        self.ready_timeout = float(self.get_parameter('ready_timeout_sec').value)
        self.ready_deadline = 0.0
        self.planner = None       # 지도를 받으면 생김
        self.follow = {k: float(self.get_parameter(k).value) for k in FOLLOW}

        self.state = None
        self.goal = None          # 아직 쓰지 않은 /mission/goal
        self.pending = False      # goal·도킹 상태를 기다리는 지시가 있음
        self.active = None        # 실행 중인 액션 {'handle', 'cancel'}
        self.next = None          # 실행 중인 액션이 끝나면 할 일
        self.dock_deadline = None  # 도크 앞에서 dock_visible 을 기다리는 기한
        self.is_docked = None
        self.dock_visible = False
        self.target = None        # (받은 시각, Odometry)
        self.car = None           # (촬영 시각, rc_car Detection2D)
        self.image_size = None
        self.dummies = []         # 더미 위치 [(x, y)] (map)
        self.costmap = None       # Nav2 가 만든 로봇 주변 장애물 지도 (받은 시각, msg)
        self.detour = None        # 더미를 돌아가는 중이면 출발할 때의 RC카 위치 (map)
        self.detour_after = 0.0   # 이 시각 전에는 다시 돌아가지 않음

        self.nav = ActionClient(self, NavigateToPose, f'{ns}/navigate_to_pose')
        self.spin = ActionClient(self, Spin, f'{ns}/spin')
        self.dock = ActionClient(self, Dock, f'{ns}/dock')
        self.undock = ActionClient(self, Undock, f'{ns}/undock')
        self.result_pub = self.create_publisher(String, '/mission/nav_result', 10)
        self.cmd_pub = self.create_publisher(TwistStamped, f'{ns}/cmd_vel_nav', 10)

        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(PoseStamped, '/mission/goal', self.on_goal, latched)
        self.create_subscription(String, '/mission/state', self.on_state, latched)
        self.create_subscription(OccupancyGrid, f'{ns}/map', self.on_map, latched)
        self.create_subscription(Odometry, '/rc_car/target_state', self.on_target, 1)
        self.create_subscription(Detection2DArray, '/rc_car/detection_2d', self.on_detection, 1)
        self.create_subscription(OccupancyGrid, f'{ns}/local_costmap/costmap', self.on_costmap,
                                 latched)
        self.create_subscription(PoseArray, '/dummy/positions', self.on_dummies, latched)
        self.create_subscription(DockStatus, f'{ns}/dock_status', self.on_dock, SENSOR_QOS)
        self.create_subscription(CameraInfo, f'{ns}/oakd/rgb/camera_info', self.on_info, SENSOR_QOS)
        self.create_timer(0.05, self.on_timer)

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    # ---------- 입력 ----------
    def on_target(self, msg):
        self.target = (self.now(), msg)

    def on_detection(self, msg):
        car = best_target(msg)
        if car is not None:
            self.car = (min(self.now(), stamp_sec(msg.header.stamp)), car)

    def on_dummies(self, msg):
        self.dummies = [(p.position.x, p.position.y) for p in msg.poses]

    def on_costmap(self, msg):
        self.costmap = (self.now(), msg)

    def on_info(self, msg):
        self.image_size = (msg.width, msg.height)

    def on_dock(self, msg):
        self.is_docked = msg.is_docked
        self.dock_visible = msg.dock_visible
        self.try_goal()

    def on_map(self, msg):
        info = msg.info
        grid = np.array(msg.data, dtype=np.int8).reshape(info.height, info.width)
        self.planner = StandoffPlanner(
            grid, info.resolution, (info.origin.position.x, info.origin.position.y))

    def not_ready(self):
        """이동을 시작할 수 없는 이유. 준비됐으면 None.

        도킹 중에는 라이다가 꺼져 위치 추정이 멈추므로, 언도킹 직후에는 새 위치가 올 때까지 기다려야 한다.
        """
        if self.planner is None and self.state != 'DOCK':
            return '지도(/map)를 아직 못 받음'
        if not self.nav.server_is_ready():
            return 'Nav2 가 아직 보이지 않음 (nav_activate 확인)'
        try:
            tf = self.tf.lookup_transform('map', self.base, Time())
        except TransformException:
            return '로봇 위치를 모름 (RViz 에서 초기 위치를 지정했는지 확인)'
        age = self.now() - stamp_sec(tf.header.stamp)
        if age > 1.0:
            return f'로봇 위치가 {age:.0f}초 전 것임 (라이다·AMCL 확인)'
        self.robot_xy = tf.transform.translation.x, tf.transform.translation.y
        self.robot_yaw = yaw_of(tf.transform.rotation)
        return None

    def bearing_to(self, point):
        """로봇이 지금 보는 방향에서 map 위의 점까지 돌아야 하는 각 (-pi ~ pi)."""
        a = math.atan2(point.y - self.robot_xy[1], point.x - self.robot_xy[0]) - self.robot_yaw
        return math.atan2(math.sin(a), math.cos(a))

    def obstacle_points(self):
        """코스트맵의 장애물 중 지도에 없는 것(상자, 사람)의 위치 [(x, y)] (map). 20cm 에 하나만."""
        if self.costmap is None or self.now() - self.costmap[0] > 2.0:
            return []
        msg = self.costmap[1]
        try:
            tf = self.tf.lookup_transform('map', msg.header.frame_id, Time()).transform
        except TransformException:
            return []
        info, a = msg.info, yaw_of(tf.rotation)
        grid = np.array(msg.data, dtype=np.int8).reshape(info.height, info.width)
        rows, cols = np.nonzero(grid == 100)
        ox = info.origin.position.x + (cols + 0.5) * info.resolution
        oy = info.origin.position.y + (rows + 0.5) * info.resolution
        xs = tf.translation.x + math.cos(a) * ox - math.sin(a) * oy
        ys = tf.translation.y + math.sin(a) * ox + math.cos(a) * oy
        found = {(round(x / 0.2), round(y / 0.2)): (float(x), float(y))
                 for x, y in zip(xs, ys) if not self.planner.near_wall(x, y)}
        return list(found.values())

    def near_car(self, goal):
        """RC카 좌표인 goal 을, 차에서 떨어져 차를 바라보는 자리로 바꾼다. 못 정하면 None."""
        car = goal.pose.position
        spot = self.planner.plan(self.robot_xy, (car.x, car.y), self.standoff,
                                 self.dummies + self.obstacle_points())
        if spot is None:
            self.get_logger().error(f'RC카({car.x:.2f}, {car.y:.2f}) 근처에 설 자리가 없음')
            return None
        out = PoseStamped(header=goal.header)
        out.pose.position.x, out.pose.position.y = spot[:2]
        out.pose.orientation.z = math.sin(spot[2] / 2)
        out.pose.orientation.w = math.cos(spot[2] / 2)
        self.get_logger().info(f'RC카({car.x:.2f}, {car.y:.2f}) → 목표({spot[0]:.2f}, {spot[1]:.2f})')
        return out

    def on_goal(self, msg):
        self.goal = msg
        self.try_goal()

    def on_state(self, msg):
        """같은 상태를 다시 받아도 새 지시(재시도)로 본다."""
        if self.state == 'TRACK_AND_APPROACH':
            self.publish_cmd(0.0, 0.0)
        self.state = msg.data
        self.pending = False
        self.ready_deadline = self.now() + self.ready_timeout
        self.dock_deadline = None
        self.get_logger().info(f'지시: {self.state}')
        if self.state in ('SEARCH', 'LOST_RECOVERY', 'DOCK'):
            self.stop_then(None)
            self.pending = True
            self.try_goal()
        elif self.state == 'UNDOCK':
            self.stop_then(lambda: self.run_action(self.undock, Undock.Goal(), self.undock_done))
        elif self.state == 'CANCEL':
            self.stop_then(lambda: self.report('CANCELED'))
        elif self.state == 'STOP':
            self.publish_cmd(0.0, 0.0)
            self.stop_then(lambda: self.publish_cmd(0.0, 0.0))
        else:  # WAIT_WEBCAM, TRACK_AND_APPROACH
            self.stop_then(None)

    # ---------- 이동이 필요한 지시 ----------
    def try_goal(self):
        """goal과 state는 다른 토픽이라 도착 순서가 바뀔 수 있어 둘 다 온 뒤 시작한다."""
        if not self.pending or self.goal is None:
            return
        if self.state == 'DOCK' and self.is_docked is None:
            return
        if self.state != 'DOCK' or not self.is_docked:
            reason = self.not_ready()
            if reason and self.now() < self.ready_deadline:
                self.get_logger().warning(f'이동 대기: {reason}', throttle_duration_sec=3.0)
                return  # on_timer 가 다시 부름
            if reason:
                self.get_logger().error(f'이동 불가: {reason}')
                self.pending, self.goal = False, None
                self.stop_then(lambda: self.report('FAILED'))
                return
        self.pending = False
        goal, self.goal = self.goal, None
        bearing = 0.0
        if self.state != 'DOCK':
            bearing = self.bearing_to(goal.pose.position)  # RC카(예상 위치) 방향
            goal = self.near_car(goal)
            if goal is None:
                self.stop_then(lambda: self.report('FAILED'))
                return
        move = NavigateToPose.Goal(pose=goal)

        if self.state == 'SEARCH':
            self.stop_then(lambda: self.run_action(self.nav, move, self.search_arrived))
        elif self.state == 'LOST_RECOVERY':
            def go(_=None):
                self.run_action(self.nav, move, self.recovery_arrived)
            if abs(bearing) > HALF_FOV:  # 화면 밖이면 그쪽으로 먼저 회전
                self.stop_then(lambda: self.run_action(
                    self.spin, self.spin_goal(bearing), go))
            else:
                self.stop_then(go)
        elif self.is_docked:
            self.report('SUCCEEDED')
        else:
            self.stop_then(lambda: self.run_action(self.nav, move, self.dock_arrived))

    def search_arrived(self, ok):
        self.report_ok(ok)
        if ok:
            self.run_action(self.spin, self.spin_goal(2 * math.pi), self.report_ok)

    def recovery_arrived(self, ok):
        """예상 위치 앞에 도착했는데 안 보이면 한 바퀴 돌며 찾는다. 발견·시간 초과는 C가 판단."""
        self.report_ok(ok)
        if ok and self.state == 'LOST_RECOVERY':
            self.run_action(self.spin, self.spin_goal(2 * math.pi), lambda _ok: None)

    def dock_arrived(self, ok):
        if ok:
            self.dock_deadline = self.now() + 3.0  # on_timer 가 도크를 확인
        else:
            self.report('FAILED')

    def undock_done(self, ok):
        # 결과가 실패여도 이미 도크에서 나와 있으면 성공으로 본다
        self.report_ok(ok or self.is_docked is False)

    @staticmethod
    def spin_goal(yaw):
        return Spin.Goal(target_yaw=float(yaw),
                         time_allowance=Duration(seconds=40).to_msg())

    # ---------- 액션 실행: 한 번에 하나 ----------
    def run_action(self, client, goal, on_done):
        if not client.wait_for_server(timeout_sec=1.0):
            self.get_logger().error(f'액션 서버 없음: {client._action_name}')
            on_done(False)
            return
        active = {'handle': None, 'cancel': False}
        self.active = active

        def finish(ok):
            self.active = None
            if active['cancel']:  # 새 지시로 취소된 액션의 결과는 알리지 않음
                fn, self.next = self.next, None
                if fn:
                    fn()
            else:
                on_done(ok)

        def accepted(future):
            handle = future.result()
            if not handle.accepted:
                finish(False)
                return
            active['handle'] = handle
            handle.get_result_async().add_done_callback(
                lambda f: finish(f.result().status == GoalStatus.STATUS_SUCCEEDED))
            if active['cancel']:  # 수락을 기다리는 사이 취소 지시가 왔음
                handle.cancel_goal_async()

        client.send_goal_async(goal).add_done_callback(accepted)

    def stop_then(self, fn):
        """실행 중인 액션을 취소하고 끝난 뒤 fn 실행. 실행 중인 것이 없으면 바로 실행."""
        if self.active is None:
            if fn:
                fn()
            return
        self.next = fn
        if not self.active['cancel']:
            self.active['cancel'] = True
            if self.active['handle']:
                self.active['handle'].cancel_goal_async()

    def report_ok(self, ok):
        self.report('SUCCEEDED' if ok else 'FAILED')

    def report(self, result):
        self.get_logger().info(f'결과: {result}')
        self.result_pub.publish(String(data=result))

    # ---------- 주기 실행 (20Hz) ----------
    def on_timer(self):
        self.try_goal()
        if self.dock_deadline is not None:
            if self.dock_visible:
                self.dock_deadline = None
                self.run_action(self.dock, Dock.Goal(), self.report_ok)
            elif self.now() > self.dock_deadline:
                self.dock_deadline = None
                self.report('FAILED')
        if self.state == 'TRACK_AND_APPROACH':
            self.follow_car()

    # ---------- 추적 ----------
    def follow_car(self):
        v, w, car = self.track()
        obstacle = car is not None and self.obstacle_ahead(car)
        car_map = self.car_on_map(car) if car and (
            self.dummies or obstacle or self.detour) else None
        if self.active is None:
            self.detour = None
            if v > 0 and (obstacle or self.dummies and (
                    car_map is None or path_blocked(self.robot_xy, car_map, self.dummies))):
                v = 0.0  # 길이 막힘 (또는 로봇 위치를 몰라 더미를 확인할 수 없음)
                if car_map and self.now() >= self.detour_after and self.start_detour(car_map):
                    w = 0.0
            self.publish_cmd(v, w)
        elif self.detour and car_map and not self.active['cancel']:
            if not obstacle and not path_blocked(
                    self.robot_xy, car_map, self.dummies, PATH_WIDTH + 0.1):
                self.get_logger().info('길이 트임 → 직접 추적')
                self.stop_then(None)
            elif math.dist(car_map, self.detour) > 0.5 and self.now() >= self.detour_after:
                self.stop_then(None)  # 차가 옮겨 감 → 멈춘 뒤 새 자리로 다시 돌아감

    def obstacle_ahead(self, car):
        """차 앞 0.6m 까지 곧장 갈 때 Nav2 코스트맵의 장애물(벽, 사람, 상자, 더미)에 닿는지."""
        if self.costmap is None or self.now() - self.costmap[0] > 2.0:
            return False
        msg = self.costmap[1]
        try:
            tf = self.tf.lookup_transform(msg.header.frame_id, self.base, Time()).transform
        except TransformException:
            return False
        info, dist = msg.info, math.hypot(*car)
        a = yaw_of(tf.rotation) + math.atan2(car[1], car[0])
        for d in np.arange(0.15, max(0.15, dist - 0.6), info.resolution):
            col = int((tf.translation.x + d * math.cos(a) - info.origin.position.x) / info.resolution)
            row = int((tf.translation.y + d * math.sin(a) - info.origin.position.y) / info.resolution)
            if 0 <= col < info.width and 0 <= row < info.height \
                    and msg.data[row * info.width + col] >= 99:  # 로봇 중심이 있으면 부딪히는 칸
                return True
        return False

    def car_on_map(self, car):
        """로봇 기준 (x, y) → map. 로봇 위치가 오래됐으면 None."""
        if self.not_ready():
            return None
        c, s = math.cos(self.robot_yaw), math.sin(self.robot_yaw)
        return (self.robot_xy[0] + c * car[0] - s * car[1],
                self.robot_xy[1] + s * car[0] + c * car[1])

    def start_detour(self, car_map):
        """Nav2 로 장애물을 돌아 차가 보이는 자리로 간다. 상태는 추적 그대로다."""
        self.detour_after = self.now() + 2.0
        goal = PoseStamped()
        goal.header.frame_id = 'map'
        goal.pose.position.x, goal.pose.position.y = car_map
        goal = self.near_car(goal)
        if goal is None:
            return False
        p = goal.pose.position
        if math.dist((p.x, p.y), self.robot_xy) < 0.3:
            return False  # 이미 가장 좋은 자리: 제자리에서 차를 바라봄
        self.get_logger().info('길이 막힘 → 돌아감')
        self.detour = car_map
        self.publish_cmd(0.0, 0.0)
        self.run_action(self.nav, NavigateToPose.Goal(pose=goal), lambda _ok: None)
        return True

    def track(self):
        """RC카를 따라갈 (v, w, 로봇 기준 RC카 위치). Depth 위치가 오래되면 bbox 크기만으로, 그것도 없으면 정지."""
        now = self.now()
        box = None
        if self.car and now - self.car[0] <= self.timeout and self.image_size:
            b = self.car[1].bbox
            box = (b.center.position.x, b.center.position.y, b.size_y, *self.image_size)
        size_only = (*follow_command(None, None, 0.0, 0.0, box, self.follow),
                     size_position(box, self.follow['size_px_m']) if box else None)
        if self.target is None:
            return size_only
        received, msg = self.target
        age = max(now - received, now - stamp_sec(msg.header.stamp))
        if age > self.timeout:
            self.get_logger().warning(
                f'target_state 가 {age:.1f}초 지남 → bbox 크기로만 추적 (계속되면 PC-로봇 시계 확인)',
                throttle_duration_sec=2.0)
            return size_only
        try:
            tf = self.tf.lookup_transform(self.base, msg.header.frame_id, Time())
        except TransformException:
            return 0.0, 0.0, None
        if now - stamp_sec(tf.header.stamp) > self.timeout:
            return 0.0, 0.0, None

        # odom 기준 현재 위치 예측 → base_link (평면 회전 + 이동)
        vel = msg.twist.twist.linear
        px = msg.pose.pose.position.x + vel.x * age
        py = msg.pose.pose.position.y + vel.y * age
        yaw = yaw_of(tf.transform.rotation)
        c, s = math.cos(yaw), math.sin(yaw)
        x = c * px - s * py + tf.transform.translation.x
        y = s * px + c * py + tf.transform.translation.y

        return (*follow_command(x, y, c * vel.x - s * vel.y, s * vel.x + c * vel.y,
                                box, self.follow), (x, y))

    def publish_cmd(self, v, w):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base
        msg.twist.linear.x = float(v)
        msg.twist.angular.z = float(w)
        self.cmd_pub.publish(msg)


def main():
    run(AmrController)


if __name__ == '__main__':
    main()
