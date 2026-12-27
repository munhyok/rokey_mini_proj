import math

from geometry_msgs.msg import PointStamped, PoseStamped
from irobot_create_msgs.msg import DockStatus
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy, qos_profile_sensor_data, QoSProfile, ReliabilityPolicy)
from std_msgs.msg import String
from std_srvs.srv import Trigger
from vision_msgs.msg import Detection2DArray

from mission_manager.mission_fsm import DEFAULTS, MissionFsm


class MissionManager(Node):
    """판단만 한다: 검출·좌표·결과를 받아 /mission/state, /mission/goal 을 발행."""

    def __init__(self) -> None:
        super().__init__('mission_manager_node')

        # 노드 전용 파라미터
        self.declare_parameter('target_class', 'rc_car')  # 이 class_id만 RC카로 셈 (dummy 무시)
        self.declare_parameter('dock_status_topic', '/robot4/dock_status')
        self.declare_parameter('tick_hz', 10.0)  # 시간 조건 검사 주기
        # FSM 파라미터: mission_fsm.DEFAULTS 이름 그대로 선언 → ros2 param 으로 바꿀 수 있음
        for name, value in DEFAULTS.items():
            self.declare_parameter(name, value)

        self.target_class = str(self.get_parameter('target_class').value)
        self.fsm = MissionFsm(**{k: self.get_parameter(k).value for k in DEFAULTS})

        # 상태·목표는 바뀔 때만 발행 → 늦게 뜬 D도 마지막 값을 받도록 latched(TRANSIENT_LOCAL)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.state_pub = self.create_publisher(String, '/mission/state', latched)
        self.goal_pub = self.create_publisher(PoseStamped, '/mission/goal', latched)

        # 입력 (MD ④): 검출은 연속 프레임 판정용, 좌표는 최신 1개만 필요(depth 1)
        self.create_subscription(Detection2DArray, '/webcam/detections', self.on_webcam, 10)
        self.create_subscription(Detection2DArray, '/rc_car/detection_2d', self.on_robot, 10)
        self.create_subscription(PointStamped, '/rc_car/webcam_point', self.on_webcam_point, 1)
        self.create_subscription(PointStamped, '/rc_car/target_point', self.on_target_point, 1)
        self.create_subscription(
            PointStamped, '/rc_car/predicted_point', self.on_predicted_point, 1)
        # best effort 구독은 reliable / best effort 발행자 모두에게서 받을 수 있음
        self.create_subscription(
            DockStatus, str(self.get_parameter('dock_status_topic').value), self.on_dock,
            qos_profile_sensor_data)
        self.create_subscription(String, '/mission/nav_result', self.on_nav_result, 10)
        self.create_service(Trigger, '/mission/stop', self.on_stop)
        self.create_service(Trigger, '/mission/restart', self.on_restart)

        # 소실·제한시간처럼 메시지가 안 와도 판단해야 하는 조건용 타이머
        self.create_timer(1.0 / float(self.get_parameter('tick_hz').value), self.on_tick)
        self.flush()  # 시작 상태 WAIT_WEBCAM 발행

    def now(self) -> float:
        """ROS 시계(초). use_sim_time 이면 rosbag 시각을 따름."""
        return self.get_clock().now().nanoseconds * 1e-9

    def has_target(self, msg: Detection2DArray) -> bool:
        """이 프레임에 rc_car 가 하나라도 있으면 True (빈 배열 = 미검출 프레임)."""
        return any(r.hypothesis.class_id == self.target_class
                   for d in msg.detections for r in d.results)

    def flush(self) -> None:
        """FSM이 바꾼 goal → state 순서로 발행 (D가 새 상태를 받을 때 goal이 이미 있도록)."""
        if self.fsm.goal is not None:
            x, y, yaw = self.fsm.goal
            msg = PoseStamped()
            msg.header.frame_id = 'map'
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.pose.position.x = float(x)
            msg.pose.position.y = float(y)
            # yaw → 쿼터니언 (z축 회전만)
            msg.pose.orientation.z = math.sin(yaw / 2.0)
            msg.pose.orientation.w = math.cos(yaw / 2.0)
            self.goal_pub.publish(msg)
            self.fsm.goal = None
        if self.fsm.state_dirty:
            self.state_pub.publish(String(data=self.fsm.state))
            self.fsm.state_dirty = False
            self.get_logger().info(
                f'state={self.fsm.state} fail={self.fsm.fail_count} rearm={self.fsm.rearm}')

    # ---------- 콜백: 메시지를 FSM 입력으로 바꾸고, 바뀐 결과를 바로 발행 ----------
    def on_webcam(self, msg: Detection2DArray) -> None:
        self.fsm.on_webcam(self.has_target(msg), self.now())
        self.flush()

    def on_robot(self, msg: Detection2DArray) -> None:
        self.fsm.on_robot(self.has_target(msg), self.now())
        self.flush()

    # 좌표는 저장만 함 (다음 goal 을 만들 때 사용)
    def on_webcam_point(self, msg: PointStamped) -> None:
        self.fsm.on_webcam_point(msg.point.x, msg.point.y)

    def on_target_point(self, msg: PointStamped) -> None:
        self.fsm.on_target_point(msg.point.x, msg.point.y)

    def on_predicted_point(self, msg: PointStamped) -> None:
        self.fsm.on_predicted_point(msg.point.x, msg.point.y, self.now())
        self.flush()

    def on_dock(self, msg: DockStatus) -> None:
        self.fsm.on_dock_status(bool(msg.is_docked), self.now())
        self.flush()

    def on_nav_result(self, msg: String) -> None:
        # 공백·대소문자 차이로 약속 문자열이 어긋나지 않게 정리
        self.fsm.on_nav_result(msg.data.strip().upper(), self.now())
        self.flush()

    def on_stop(self, request, response):
        """요청 후 1초 내 정지 지시: 타이머를 기다리지 않고 바로 STOP 발행."""
        self.fsm.stop()
        self.flush()
        response.success = True
        response.message = 'STOP'
        return response

    def on_restart(self, request, response):
        """도킹 완료·정지 후에만 성공. 임무 중에는 거부(success=False)."""
        response.success = self.fsm.restart()
        response.message = self.fsm.state if response.success else 'not in DOCK/STOP rearm'
        self.flush()
        return response

    def on_tick(self) -> None:
        self.fsm.tick(self.now())
        self.flush()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MissionManager()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
