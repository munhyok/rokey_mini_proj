"""판단(C)·좌표(B)·주행(D) 노드를 함께 띄우고 로봇·Nav2·카메라만 가짜로 대신하는 시험.

실제 로봇에 명령이 가지 않도록 이 PC 안의 별도 도메인에서만 통신한다.
"""

import fcntl
import math
import os
import tempfile

for _name in ('ROS_DISCOVERY_SERVER', 'ROS_SUPER_CLIENT', 'ROS_STATIC_PEERS',
              'FASTRTPS_DEFAULT_PROFILES_FILE', 'FASTDDS_DEFAULT_PROFILES_FILE', 'CYCLONEDDS_URI'):
    os.environ.pop(_name, None)


def _free_domain():
    """동시에 도는 다른 시험이 쓰지 않는 도메인. 잠금은 이 프로세스가 끝나면 풀린다."""
    for n in range(60, 100):
        lock = open(os.path.join(tempfile.gettempdir(), f'rc_car_test_domain_{n}.lock'), 'w')
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return n, lock
        except OSError:
            lock.close()
    raise RuntimeError('빈 도메인이 없음')


_domain, _domain_lock = _free_domain()
os.environ['ROS_DOMAIN_ID'] = str(_domain)
os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'

import signal  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

from geometry_msgs.msg import TransformStamped, TwistStamped  # noqa: E402
from irobot_create_msgs.action import Dock, Undock  # noqa: E402
from irobot_create_msgs.msg import DockStatus  # noqa: E402
from mission_manager.mission_manager_node import MissionManager  # noqa: E402
from nav2_msgs.action import NavigateToPose, Spin  # noqa: E402
from nav_msgs.msg import OccupancyGrid  # noqa: E402
import pytest  # noqa: E402
import rclpy  # noqa: E402
from rclpy.action import ActionServer, CancelResponse  # noqa: E402
from rclpy.callback_groups import ReentrantCallbackGroup  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from rclpy.qos import (  # noqa: E402
    DurabilityPolicy, qos_profile_sensor_data, QoSProfile)
from sensor_msgs.msg import CameraInfo  # noqa: E402
from std_msgs.msg import String  # noqa: E402
from std_srvs.srv import Trigger  # noqa: E402
from tf2_ros import TransformBroadcaster  # noqa: E402
from vision_msgs.msg import (  # noqa: E402
    Detection2D, Detection2DArray, Detection3D, Detection3DArray, ObjectHypothesisWithPose)

from rc_car_system.amr_controller_node import AmrController  # noqa: E402


class FakeWorld(Node):
    """로봇은 map (0,0)에 서 있고 RC카는 정면 2m. 액션은 시간만 보내고 성공한다."""

    def __init__(self):
        super().__init__('fake_world')
        self.webcam_sees = self.robot_sees = False
        self.depth_ok = True          # False = 로봇이 2D 로만 봄 (Depth 가 빔)
        self.webcam_px = (320., 240.)  # 웹캠 bbox 중심. 바닥 접점 = map (x/100, (y+20)/100)
        self.docked = True
        self.lidar_on_at = math.inf  # 도킹 중 라이다가 꺼지고, 언도킹 2초 뒤 위치 추정 재개
        self.running = 0
        self.log, self.states, self.nav_goals, self.cmds = [], [], [], []
        self.overlap = False
        self.spins = []
        g = ReentrantCallbackGroup()
        self.servers = [
            ActionServer(self, t, f'/robot4/{n}', cb, callback_group=g,
                         cancel_callback=lambda _: CancelResponse.ACCEPT)
            for t, n, cb in (
                (Spin, 'spin', self.do_spin),
                (Dock, 'dock', self.do_dock), (Undock, 'undock', self.do_undock))]
        self.nav_group = g
        self.nav_ready_at = math.inf  # Nav2 서버가 늦게 보이는 상황
        self.tf = TransformBroadcaster(self)
        self.map_pub = self.create_publisher(OccupancyGrid, '/robot4/map', QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        grid = OccupancyGrid()  # 벽 없는 20m x 20m
        grid.info.resolution, grid.info.width, grid.info.height = 0.1, 200, 200
        grid.info.origin.position.x = grid.info.origin.position.y = -10.0
        grid.data = [0] * 40000
        self.grid = grid
        self.web_pub = self.create_publisher(Detection2DArray, '/webcam/detections', 10)
        self.d2_pub = self.create_publisher(Detection2DArray, '/rc_car/detection_2d', 10)
        self.d3_pub = self.create_publisher(Detection3DArray, '/rc_car/detection_3d', 10)
        self.info_pub = self.create_publisher(CameraInfo, '/robot4/oakd/rgb/camera_info', 10)
        self.dock_pub = self.create_publisher(
            DockStatus, '/robot4/dock_status', qos_profile_sensor_data)
        self.create_subscription(String, '/mission/state', self.on_state, 10)
        self.create_subscription(TwistStamped, '/robot4/cmd_vel_nav', self.on_cmd, 10)
        self.stop_cli = self.create_client(Trigger, '/mission/stop')
        self.create_timer(0.05, self.tick, callback_group=g)

    def on_state(self, msg):
        self.states.append(msg.data)

    def on_cmd(self, msg):
        t = msg.twist
        self.cmds.append((time.monotonic(), t.linear.x, t.angular.z))
        if self.running and (t.linear.x or t.angular.z):
            self.overlap = True

    def act(self, handle, name, sec, result):
        self.log.append(name)
        self.running += 1
        end = time.monotonic() + sec
        while time.monotonic() < end:
            if handle.is_cancel_requested:
                self.log.append(name + ':canceled')
                self.running -= 1
                handle.canceled()
                return result
            time.sleep(0.01)
        self.running -= 1
        handle.succeed()
        return result

    def do_nav(self, h):
        p = h.request.pose.pose.position
        self.nav_goals.append((p.x, p.y))
        return self.act(h, 'nav', 0.3, NavigateToPose.Result())

    def do_spin(self, h):
        self.spins.append(h.request.target_yaw)
        return self.act(h, 'spin', 2.0, Spin.Result())

    def do_dock(self, h):
        result = self.act(h, 'dock', 0.3, Dock.Result(is_docked=True))
        self.docked = True
        self.lidar_on_at = math.inf
        return result

    def do_undock(self, h):
        result = self.act(h, 'undock', 0.3, Undock.Result())
        self.docked = False
        self.lidar_on_at = time.monotonic() + 2.0
        self.nav_ready_at = time.monotonic() + 7.0
        return result

    def tick(self):
        if time.monotonic() > self.nav_ready_at:
            self.nav_ready_at = math.inf
            if len(self.servers) == 3:
                self.servers.append(ActionServer(
                    self, NavigateToPose, '/robot4/navigate_to_pose', self.do_nav,
                    callback_group=self.nav_group,
                    cancel_callback=lambda _: CancelResponse.ACCEPT))
        now = self.get_clock().now().to_msg()
        tfs = []
        for parent, child, q in (('map', 'odom', (0., 0., 0., 1.)),
                                 ('odom', 'base_link', (0., 0., 0., 1.)),
                                 ('base_link', 'cam', (-.5, .5, -.5, .5))):
            if parent == 'map' and time.monotonic() < self.lidar_on_at:
                continue
            t = TransformStamped()
            t.header.stamp, t.header.frame_id, t.child_frame_id = now, parent, child
            r = t.transform.rotation
            r.x, r.y, r.z, r.w = q
            tfs.append(t)
        self.tf.sendTransform(tfs)
        if self.grid and time.monotonic() > self.lidar_on_at:  # 지도도 늦게 도착
            self.map_pub.publish(self.grid)
            self.grid = None
        self.info_pub.publish(CameraInfo(width=640, height=480))
        self.dock_pub.publish(DockStatus(is_docked=self.docked, dock_visible=True))

        hyp = ObjectHypothesisWithPose()
        hyp.hypothesis.class_id, hyp.hypothesis.score = 'rc_car', 0.9
        d2 = Detection2D(results=[hyp])
        d2.bbox.center.position.x, d2.bbox.center.position.y = 320., 240.
        d2.bbox.size_x, d2.bbox.size_y = 60., 40.
        web = Detection2D(results=[hyp])
        web.bbox.center.position.x, web.bbox.center.position.y = self.webcam_px
        web.bbox.size_x, web.bbox.size_y = 60., 40.
        d3 = Detection3D(results=[hyp])
        d3.bbox.center.position.z = 2.0  # optical z = 정면
        for pub, cls, det, seen in ((self.web_pub, Detection2DArray, web, self.webcam_sees),
                                    (self.d2_pub, Detection2DArray, d2, self.robot_sees),
                                    (self.d3_pub, Detection3DArray, d3,
                                     self.robot_sees and self.depth_ok)):
            msg = cls(detections=[det] if seen else [])
            msg.header.stamp, msg.header.frame_id = now, 'cam'
            pub.publish(msg)


def wait(cond, sec=10.0):
    end = time.monotonic() + sec
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture
def world(tmp_path, request):
    """세 노드는 실제 실행처럼 각각 별도 프로세스로 띄운다 (한 프로세스면 GIL 때문에 서로 멈춤)."""
    h_file = tmp_path / 'h.yaml'
    h_file.write_text('H: [0.01, 0, 0, 0, 0.01, 0, 0, 0, 1]')  # 픽셀 / 100 = map m
    procs = [subprocess.Popen([sys.executable, '-c', f'from {module} import main; main()',
                               '--ros-args', *args])
             for module, args in (
                 ('mission_manager.mission_manager_node', ['-p', f'lost_recovery_timeout_sec:={getattr(request, "param", 1.5)}']),
                 ('rc_car_system.map_webcam_sync_node', ['-p', f'homography_file:={h_file}']),
                 ('rc_car_system.amr_controller_node', ['-p', 'size_px_m:=67.5']))]
    rclpy.init()
    w = FakeWorld()
    executor = MultiThreadedExecutor(8)
    executor.add_node(w)
    threading.Thread(target=executor.spin, daemon=True).start()
    try:
        assert wait(lambda: w.count_subscribers('/robot4/dock_status') == 2
                    and w.count_subscribers('/webcam/detections') == 2
                    and w.stop_cli.service_is_ready(), 15.0), '노드가 뜨지 않음'
        time.sleep(0.5)
        yield w
        assert all(p.poll() is None for p in procs), '시험 중 노드가 죽음'
    finally:
        for p in procs:
            p.send_signal(signal.SIGINT)
        for p in procs:
            try:
                p.wait(3.0)
            except subprocess.TimeoutExpired:
                p.kill()
        executor.shutdown()
        rclpy.shutdown()


def test_full_mission(world):
    w = world

    def state(name, sec=10.0):
        assert wait(lambda: w.states and w.states[-1] == name, sec), (name, w.states, w.log)

    time.sleep(0.5)
    assert w.log == []  # 차가 없으면 움직이지 않음

    # 웹캠 감지 → 언도킹 → 웹캠 좌표로 이동 → 회전
    w.webcam_sees = True
    assert wait(lambda: 'spin' in w.log), (w.states, w.log)
    assert w.log[:3] == ['undock', 'nav', 'spin']
    # bbox 하단 중앙 (320, 260) = map (3.2, 2.6). 차로 돌진하지 않고 1m 앞에 멈춤
    assert math.dist(w.nav_goals[0], (3.2, 2.6)) == pytest.approx(1.0, abs=0.01)
    assert math.hypot(*w.nav_goals[0]) < math.hypot(3.2, 2.6)

    # 회전 중 발견 → 취소 완료 뒤 추적. 웹캠은 못 보는 자리로 가정
    w.webcam_sees = False
    w.robot_sees = True
    state('TRACK_AND_APPROACH')
    assert 'CANCEL' in w.states and 'spin:canceled' in w.log
    assert wait(lambda: w.cmds and w.cmds[-1][1] > 0.1), w.cmds[-3:]

    # 소실 → 정지 후 예상 위치(서 있던 차라 마지막 위치)로 이동 → 재포착
    time.sleep(1.5)  # 탐색용 필터가 웹캠 위치에서 로봇 측정으로 넘어가는 시간
    w.robot_sees = False
    state('LOST_RECOVERY')
    # 상태와 속도는 다른 토픽이라 도착 순서가 바뀔 수 있음 → 0.2초 안에 멈추고 유지되는지 확인
    assert wait(lambda: w.cmds[-1][1:] == (0.0, 0.0), 0.2), w.cmds[-3:]
    time.sleep(0.2)
    assert w.cmds[-1][1:] == (0.0, 0.0)
    assert wait(lambda: len(w.nav_goals) == 2)
    assert math.dist(w.nav_goals[1], (2.0, 0.0)) == pytest.approx(1.0, abs=0.05)
    w.robot_sees = True
    state('TRACK_AND_APPROACH')

    # 다시 소실 → 3회 실패 → 도크 앞 이동 → 도킹
    w.robot_sees = False
    state('DOCK', 20.0)
    assert wait(lambda: w.docked), w.log
    assert w.log[-1] == 'dock' and w.nav_goals[-1] == pytest.approx((0.0, 0.0))

    # 도킹 후 차가 웹캠에서 사라지면 재대기
    w.webcam_sees = False
    state('WAIT_WEBCAM')

    assert not w.overlap, '액션 실행 중에 직접 속도 명령이 나감'
    assert all(v >= 0.0 for _, v, _ in w.cmds), '후진 명령'


def test_stop_cancels_motion(world):
    w = world
    w.docked = False
    w.nav_ready_at = 0.0
    w.lidar_on_at = 0.0  # 이미 도크 밖이라 라이다가 켜져 있음
    w.webcam_sees = True
    assert wait(lambda: 'spin' in w.log), (w.states, w.log)
    t0 = time.monotonic()
    w.stop_cli.call_async(Trigger.Request())
    assert wait(lambda: 'spin:canceled' in w.log, 1.0)
    assert time.monotonic() - t0 < 1.0
    n = len(w.log)
    time.sleep(1.0)
    assert len(w.log) == n and w.running == 0


@pytest.mark.parametrize('world', [20.0], indirect=True)
def test_chase_car_seen_only_by_webcam(world):
    """로봇 시야를 벗어난 차를 웹캠이 보고 있으면 그 위치로 가고, 차가 옮겨 가면 목표도 바뀐다."""
    w = world
    w.docked = False
    w.nav_ready_at = w.lidar_on_at = 0.0
    w.webcam_px = (200., -20.)  # map (2, 0) = 로봇이 보는 위치와 같음
    w.webcam_sees = True
    assert wait(lambda: 'spin' in w.log, 15.0), (w.states, w.log)
    w.robot_sees = True
    assert wait(lambda: w.states[-1] == 'TRACK_AND_APPROACH'), w.states

    # Depth 가 비어도 bbox 크기(40px = 1.7m)로 계속 따라감
    w.depth_ok = False
    time.sleep(1.2)  # input_timeout_sec 0.5 보다 길게
    n = len(w.cmds)
    assert wait(lambda: len(w.cmds) >= n + 5), 'cmd 가 끊김'
    assert w.states[-1] == 'TRACK_AND_APPROACH' and all(v > 0.1 for _, v, _ in w.cmds[n:n + 5])
    w.depth_ok = True
    time.sleep(1.0)

    # 로봇 왼쪽 뒤로 이동한 차: 로봇은 못 보고 웹캠만 봄
    w.robot_sees = False
    w.webcam_px = (-100., 180.)  # map (-1, 2)
    assert wait(lambda: w.states[-1] == 'LOST_RECOVERY'), w.states
    assert wait(lambda: math.dist(w.nav_goals[-1], (-1, 2)) < 1.05, 8.0), w.nav_goals
    # 도착해도 안 보이면 한 바퀴 돌며 찾고, 보이면 추적으로 돌아감
    assert wait(lambda: w.log[-1] == 'spin' and w.spins[-1] > 6.0, 8.0), (w.log, w.spins)
    assert any(1.5 < s < 2.6 for s in w.spins), w.spins  # 차가 있는 쪽(약 117도)으로 먼저 회전
    # 찾는 중에 차가 옮겨 가면 목표도 바뀜
    w.webcam_px = (-100., -220.)  # map (-1, -2)
    assert wait(lambda: w.states.count('LOST_RECOVERY') >= 2, 8.0), (w.states, w.nav_goals)
    assert wait(lambda: math.dist(w.nav_goals[-1], (-1, -2)) < 1.05, 8.0), w.nav_goals
    w.robot_sees = True
    assert wait(lambda: w.states[-1] == 'TRACK_AND_APPROACH'), w.states
    assert not w.overlap


def test_controller_parameter_overrides():
    """params.yaml 의 값이 노드에 선언된 이름과 맞는지 확인."""
    from pathlib import Path

    import yaml
    cfg = yaml.safe_load((Path(__file__).parents[1] / 'config/params.yaml').read_text())
    rclpy.init()
    try:
        for name, cls in (('amr_controller_node', AmrController),
                          ('mission_manager_node', MissionManager)):
            node = cls()
            for key, value in cfg[name]['ros__parameters'].items():
                assert node.has_parameter(key), (name, key)
                assert node.get_parameter(key).type_ == \
                    Parameter.Type.from_parameter_value(value), (name, key)
            node.destroy_node()
    finally:
        rclpy.shutdown()
