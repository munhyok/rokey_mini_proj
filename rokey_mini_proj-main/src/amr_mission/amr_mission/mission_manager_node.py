"""ROS 2 Mission Manager Node: owns the mission FSM and publishes /mission/state and /mission/goal."""

import math

from typing import Optional, Tuple

from geometry_msgs.msg import PointStamped, PoseStamped
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger
from vision_msgs.msg import Detection2DArray

from amr_mission.state_machine import MissionConfig, MissionState, MissionStateMachine


def _yaw_to_quat(yaw: float):
    return (0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw))


class MissionManagerNode(Node):
    def __init__(self) -> None:
        super().__init__('mission_manager_node')

        self.declare_parameter('webcam_trigger_frames', 5)
        self.declare_parameter('amr_confirm_frames', 3)
        self.declare_parameter('max_search_failures', 3)
        self.declare_parameter('follow_timeout_sec', 600.0)
        self.declare_parameter('lost_timeout_sec', 3.0)
        self.declare_parameter('surveillance_goal_x', -2.5104)
        self.declare_parameter('surveillance_goal_y', 1.3341)
        self.declare_parameter('surveillance_goal_yaw', -1.37)
        self.declare_parameter('dock_goal_x', 0.0)
        self.declare_parameter('dock_goal_y', 0.0)
        self.declare_parameter('dock_goal_yaw', 0.0)

        cfg = MissionConfig(
            webcam_trigger_frames=int(self.get_parameter('webcam_trigger_frames').value),
            amr_confirm_frames=int(self.get_parameter('amr_confirm_frames').value),
            max_search_failures=int(self.get_parameter('max_search_failures').value),
            follow_timeout_sec=float(self.get_parameter('follow_timeout_sec').value),
            lost_timeout_sec=float(self.get_parameter('lost_timeout_sec').value),
        )
        self.fsm = MissionStateMachine(cfg)
        self._last_published_state: MissionState = self.fsm.state
        self.latest_webcam_point: Optional[Tuple[float, float]] = None

        self.pub_state = self.create_publisher(String, '/mission/state', 10)
        self.pub_goal = self.create_publisher(PoseStamped, '/mission/goal', 10)

        self.create_subscription(Detection2DArray, '/webcam/detections', self._on_webcam, 10)
        self.create_subscription(PointStamped, '/rc_car/webcam_point', self._on_webcam_point, 10)
        self.create_subscription(Detection2DArray, '/rc_car/detection_2d', self._on_amr_2d, 10)
        self.create_subscription(String, '/mission/action_result', self._on_action_result, 10)

        self.create_service(Trigger, '/mission/stop', self._on_stop_srv)
        self.create_service(Trigger, '/mission/restart', self._on_restart_srv)

        self.create_timer(0.1, self._on_tick)
        self._publish_state(force=True)
        self.get_logger().info(f'mission_manager_node started in state={self.fsm.state.value}')

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _publish_state(self, force: bool = False) -> None:
        if not force and self.fsm.state == self._last_published_state:
            return
        prev = self._last_published_state
        self._last_published_state = self.fsm.state

        if self.fsm.state == MissionState.NAV_TO_GOAL:
            if self.latest_webcam_point is not None:
                wx, wy = self.latest_webcam_point
                dist = math.hypot(wx, wy)
                standoff = 0.30
                if dist > standoff + 0.15:
                    scale = (dist - standoff) / dist
                    gx, gy = wx * scale, wy * scale
                else:
                    gx, gy = wx, wy
                gyaw = math.atan2(wy, wx)
                self.get_logger().info(
                    f'Using webcam map point ({wx:.2f}, {wy:.2f}) -> goal: ({gx:.2f}, {gy:.2f})'
                )
                self._publish_goal(gx, gy, gyaw)
            else:
                self._publish_goal(
                    float(self.get_parameter('surveillance_goal_x').value),
                    float(self.get_parameter('surveillance_goal_y').value),
                    float(self.get_parameter('surveillance_goal_yaw').value),
                )
        elif self.fsm.state == MissionState.RETURN_AND_DOCK:
            self._publish_goal(
                float(self.get_parameter('dock_goal_x').value),
                float(self.get_parameter('dock_goal_y').value),
                float(self.get_parameter('dock_goal_yaw').value),
            )

        msg = String()
        msg.data = self.fsm.state.value
        self.pub_state.publish(msg)
        self.get_logger().info(f'State transition: {prev.value} -> {self.fsm.state.value}')

    def _publish_goal(self, x: float, y: float, yaw: float) -> None:
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = 'map'
        pose.pose.position.x = x
        pose.pose.position.y = y
        qx, qy, qz, qw = _yaw_to_quat(yaw)
        pose.pose.orientation.x = qx
        pose.pose.orientation.y = qy
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw
        self.pub_goal.publish(pose)

    def _on_webcam_point(self, msg: PointStamped) -> None:
        self.latest_webcam_point = (float(msg.point.x), float(msg.point.y))

    def _on_webcam(self, msg: Detection2DArray) -> None:
        self.fsm.on_webcam_detection(len(msg.detections) > 0)
        self._publish_state()

    def _on_amr_2d(self, msg: Detection2DArray) -> None:
        self.fsm.on_amr_detection(len(msg.detections) > 0, self._now_sec())
        self._publish_state()

    def _on_action_result(self, msg: String) -> None:
        res = msg.data.strip().upper()
        if res == 'UNDOCK_OK':
            self.fsm.on_undock_result(True)
        elif res == 'UNDOCK_FAIL':
            self.fsm.on_undock_result(False)
        elif res == 'NAV_OK':
            self.fsm.on_nav_result(True)
        elif res == 'NAV_FAIL':
            self.fsm.on_nav_result(False)
        elif res == 'SEARCH_CYCLE_FAIL':
            self.fsm.on_search_cycle_failed()
        elif res == 'DOCK_OK':
            self.fsm.on_dock_result(True)
        elif res == 'DOCK_FAIL':
            self.fsm.on_dock_result(False)
        self._publish_state()

    def _on_tick(self) -> None:
        self.fsm.tick(self._now_sec())
        self._publish_state()

    def _on_stop_srv(self, _req: Trigger.Request, resp: Trigger.Response) -> Trigger.Response:
        new_state = self.fsm.request_stop()
        self._publish_state()
        resp.success = True
        resp.message = f'Mission state -> {new_state.value}'
        return resp

    def _on_restart_srv(self, _req: Trigger.Request, resp: Trigger.Response) -> Trigger.Response:
        new_state = self.fsm.request_restart()
        self._publish_state(force=True)
        resp.success = True
        resp.message = f'Mission restarted -> {new_state.value}'
        return resp


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MissionManagerNode()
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
