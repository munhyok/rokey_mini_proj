"""ROS 2 AMR Controller Node using TurtleBot4Navigator (Undock, Nav2, Step-Search, Follow, Dock)."""

import threading
from typing import Optional, Tuple

from geometry_msgs.msg import PoseStamped, TwistStamped
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from vision_msgs.msg import Detection3DArray

from amr_mission.follow_controller import (
    StepSearchController,
    compute_follow_cmd,
    smooth_velocity,
)
from amr_mission.state_machine import MissionState

try:
    from irobot_create_msgs.msg import AudioNote, AudioNoteVector

    HAS_IROBOT_MSGS = True
except ImportError:
    AudioNote = None
    AudioNoteVector = None
    HAS_IROBOT_MSGS = False

try:
    from nav2_simple_commander.robot_navigator import TaskResult
    from turtlebot4_navigation.turtlebot4_navigator import (
        TurtleBot4Directions,
        TurtleBot4Navigator,
    )

    HAS_TB4_NAV = True
except ImportError:
    TaskResult = None
    TurtleBot4Directions = None
    TurtleBot4Navigator = None
    HAS_TB4_NAV = False


class AmrControllerNode(Node):
    """Translates /mission/state into TurtleBot4Navigator actions and cmd_vel_nav."""

    def __init__(self, sim_mode: Optional[bool] = None) -> None:
        super().__init__('amr_controller_node')

        self.declare_parameter('robot_namespace', '/robot4')
        self.declare_parameter('sim_mode', False if sim_mode is None else bool(sim_mode))
        self.declare_parameter('init_pose_on_start', True)
        self.declare_parameter('initial_pose_x', 0.0)
        self.declare_parameter('initial_pose_y', 0.0)
        self.declare_parameter('desired_distance_m', 0.80)
        self.declare_parameter('target_lost_stop_sec', 0.50)
        self.declare_parameter('step_angle_deg', 30.0)
        self.declare_parameter('spin_speed_rad_s', 0.60)
        self.declare_parameter('observe_sec', 0.80)

        ns = str(self.get_parameter('robot_namespace').value).strip().rstrip('/')
        if ns and not ns.startswith('/'):
            ns = '/' + ns
        self.ns = ns
        self.sim_mode = bool(self.get_parameter('sim_mode').value) or (not HAS_TB4_NAV)

        self.init_pose_on_start = bool(self.get_parameter('init_pose_on_start').value)
        self.initial_pose_x = float(self.get_parameter('initial_pose_x').value)
        self.initial_pose_y = float(self.get_parameter('initial_pose_y').value)
        self.desired_distance_m = float(self.get_parameter('desired_distance_m').value)
        self.target_lost_stop_sec = float(self.get_parameter('target_lost_stop_sec').value)
        self.search_ctrl = StepSearchController(
            step_angle_deg=float(self.get_parameter('step_angle_deg').value),
            spin_speed_rad_s=float(self.get_parameter('spin_speed_rad_s').value),
            observe_sec=float(self.get_parameter('observe_sec').value),
        )

        self.state: MissionState = MissionState.WAIT_WEBCAM
        self.latest_goal: Optional[PoseStamped] = None
        self._goal_dispatched_for_state: bool = False
        self.last_target_xyz: Optional[Tuple[float, float, float]] = None
        self.last_target_time_sec: Optional[float] = None
        self.last_target_vel_xz: Tuple[float, float] = (0.0, 0.0)
        self._recovery_until_sec: float = 0.0
        self._smoothed_vx: float = 0.0
        self._smoothed_wz: float = 0.0
        self._pending_return_nav = False
        self._nav_lock = threading.Lock()
        self._nav2_ready = False

        self.pub_cmd = self.create_publisher(TwistStamped, f'{self.ns}/cmd_vel_nav', 10)
        self.pub_result = self.create_publisher(String, '/mission/action_result', 10)
        self.pub_sim_dock = self.create_publisher(String, '/sim/dock_cmd', 10)
        self.pub_sim_nav = self.create_publisher(PoseStamped, '/sim/nav_goal', 10)

        if HAS_IROBOT_MSGS and not self.sim_mode:
            self.pub_audio = self.create_publisher(AudioNoteVector, f'{self.ns}/cmd_audio', 10)
        else:
            self.pub_audio = None

        self.navigator: Optional[TurtleBot4Navigator] = None
        if not self.sim_mode and HAS_TB4_NAV:
            self.navigator = TurtleBot4Navigator(namespace=self.ns)
            if self.init_pose_on_start:
                threading.Thread(
                    target=self._initialize_navigator, daemon=True
                ).start()
            else:
                self._nav2_ready = True

        self.create_subscription(String, '/mission/state', self._on_state, 10)
        self.create_subscription(PoseStamped, '/mission/goal', self._on_goal, 10)
        self.create_subscription(Detection3DArray, '/rc_car/detection_3d', self._on_det_3d, 10)
        self.create_subscription(String, '/sim/nav_status', self._on_sim_nav_status, 10)
        self.create_subscription(String, '/sim/dock_status', self._on_sim_dock_status, 10)

        self.control_dt = 0.05  # 20 Hz for responsive smooth following (~1 KB/s)
        self.create_timer(self.control_dt, self._on_control_loop)
        self.get_logger().info(
            f'amr_controller_node ready (ns={self.ns}, sim_mode={self.sim_mode}, '
            f'tb4_nav={self.navigator is not None})'
        )

    def _initialize_navigator(self) -> None:
        if self.navigator is None:
            return
        with self._nav_lock:
            initial_pose = self.navigator.getPoseStamped(
                [self.initial_pose_x, self.initial_pose_y],
                TurtleBot4Directions.NORTH,
            )
            self.navigator.setInitialPose(initial_pose)
            self.get_logger().info(
                f'Initial pose set to ({self.initial_pose_x}, {self.initial_pose_y}); '
                'waiting for Nav2...'
            )
            self.navigator.waitUntilNav2Active()
            self._nav2_ready = True
            self.get_logger().info('Nav2 is active.')

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _emit_result(self, text: str) -> None:
        msg = String()
        msg.data = text
        self.pub_result.publish(msg)

    def _publish_cmd_vel(self, linear_x: float, angular_z: float) -> None:
        self._smoothed_vx = max(0.0, float(linear_x))
        self._smoothed_wz = float(angular_z)
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x = self._smoothed_vx  # No reverse safety constraint
        msg.twist.angular.z = self._smoothed_wz
        self.pub_cmd.publish(msg)

    def _play_beep(self) -> None:
        if self.pub_audio is None or AudioNote is None or AudioNoteVector is None:
            return
        vec = AudioNoteVector()
        vec.append = False
        note = AudioNote()
        note.frequency = 880
        note.max_runtime.nanosec = 250_000_000
        vec.notes.append(note)
        self.pub_audio.publish(vec)

    def _cancel_active_nav_if_needed(self) -> None:
        if self.navigator is not None and not self.sim_mode:
            try:
                if not self.navigator.isTaskComplete():
                    self.navigator.cancelTask()
            except Exception:
                pass

    def _on_state(self, msg: String) -> None:
        try:
            new_state = MissionState(msg.data.strip())
        except ValueError:
            return
        if new_state == self.state:
            return

        prev_state = self.state
        self.state = new_state
        self._goal_dispatched_for_state = False
        self.get_logger().info(f'Controller handling state: {self.state.value}')

        if prev_state in (MissionState.NAV_TO_GOAL, MissionState.RETURN_AND_DOCK) and new_state in (
            MissionState.STOP,
            MissionState.WAIT_WEBCAM,
            MissionState.FOLLOW,
        ):
            self._cancel_active_nav_if_needed()

        if self.state == MissionState.UNDOCK:
            self.latest_goal = None
            self._play_beep()
            self._start_undock()
        elif self.state == MissionState.NAV_TO_GOAL:
            if self.latest_goal is not None:
                self._goal_dispatched_for_state = True
                self._send_nav_goal(self.latest_goal)
        elif self.state == MissionState.SEARCH:
            self.latest_goal = None
            spin_dir = -1
            if prev_state == MissionState.FOLLOW and self.last_target_xyz is not None:
                pred_x = self.last_target_xyz[0] + self.last_target_vel_xz[0] * 0.5
                # +X is right -> clockwise (-1); -X is left -> counter-clockwise (+1)
                spin_dir = -1 if pred_x >= 0.0 else 1
                self._recovery_until_sec = self._now_sec() + 1.0
            else:
                self._recovery_until_sec = 0.0
            self.search_ctrl.reset(spin_dir=spin_dir)
            self._publish_cmd_vel(0.0, 0.0)
        elif self.state == MissionState.FOLLOW:
            self.latest_goal = None
            if prev_state == MissionState.NAV_TO_GOAL:
                # Keep forward momentum smoothly instead of stopping to 0 on transition
                self._smoothed_vx = max(self._smoothed_vx, 0.14)
        elif self.state == MissionState.RETURN_AND_DOCK:
            self._publish_cmd_vel(0.0, 0.0)
            self._pending_return_nav = True
            if self.latest_goal is not None:
                self._goal_dispatched_for_state = True
                self._send_nav_goal(self.latest_goal)
        elif self.state in (MissionState.WAIT_WEBCAM, MissionState.STOP):
            self.latest_goal = None
            self._publish_cmd_vel(0.0, 0.0)

    def _on_goal(self, msg: PoseStamped) -> None:
        self.latest_goal = msg
        if (
            self.state in (MissionState.NAV_TO_GOAL, MissionState.RETURN_AND_DOCK)
            and not self._goal_dispatched_for_state
        ):
            self._goal_dispatched_for_state = True
            self._send_nav_goal(msg)

    def _on_det_3d(self, msg: Detection3DArray) -> None:
        if not msg.detections:
            return
        pos = msg.detections[0].bbox.center.position
        nx, ny, nz = float(pos.x), float(pos.y), float(pos.z)
        now = self._now_sec()
        if self.last_target_xyz is not None and self.last_target_time_sec is not None:
            px, py, pz = self.last_target_xyz
            dt = now - self.last_target_time_sec
            if 0.02 <= dt <= 1.0:
                vx = max(-0.6, min(0.6, (nx - px) / dt))
                vz = max(-0.6, min(0.6, (nz - pz) / dt))
                pvx, pvz = self.last_target_vel_xz
                self.last_target_vel_xz = (0.4 * vx + 0.6 * pvx, 0.4 * vz + 0.6 * pvz)
            a = 0.7
            self.last_target_xyz = (
                a * nx + (1.0 - a) * px,
                a * ny + (1.0 - a) * py,
                a * nz + (1.0 - a) * pz,
            )
        else:
            self.last_target_xyz = (nx, ny, nz)
            self.last_target_vel_xz = (0.0, 0.0)
        self.last_target_time_sec = now

    def _start_undock(self) -> None:
        if self.sim_mode or self.navigator is None:
            m = String()
            m.data = 'UNDOCK'
            self.pub_sim_dock.publish(m)
            return
        threading.Thread(target=self._run_tb4_undock, daemon=True).start()

    def _run_tb4_undock(self) -> None:
        with self._nav_lock:
            try:
                if self.navigator.getDockedStatus():
                    self.navigator.undock()
                ok = not self.navigator.getDockedStatus()
                self._emit_result('UNDOCK_OK' if ok else 'UNDOCK_FAIL')
            except Exception as exc:
                self.get_logger().error(f'Undock failed: {exc}')
                self._emit_result('UNDOCK_FAIL')

    def _start_dock(self) -> None:
        if self.sim_mode or self.navigator is None:
            m = String()
            m.data = 'DOCK'
            self.pub_sim_dock.publish(m)
            return
        threading.Thread(target=self._run_tb4_dock, daemon=True).start()

    def _run_tb4_dock(self) -> None:
        with self._nav_lock:
            try:
                if not self.navigator.getDockedStatus():
                    self.navigator.dock()
                ok = self.navigator.getDockedStatus()
                self._emit_result('DOCK_OK' if ok else 'DOCK_FAIL')
            except Exception as exc:
                self.get_logger().error(f'Dock failed: {exc}')
                self._emit_result('DOCK_FAIL')

    def _send_nav_goal(self, pose: PoseStamped) -> None:
        if self.sim_mode or self.navigator is None:
            self.pub_sim_nav.publish(pose)
            return
        threading.Thread(target=self._run_tb4_nav, args=(pose,), daemon=True).start()

    def _run_tb4_nav(self, pose: PoseStamped) -> None:
        with self._nav_lock:
            try:
                if not self._nav2_ready:
                    self.navigator.waitUntilNav2Active()
                    self._nav2_ready = True
                self.navigator.startToPose(pose)
                result = self.navigator.getResult()
                succeeded = (result == TaskResult.SUCCEEDED) if TaskResult is not None else True
                if self.state == MissionState.RETURN_AND_DOCK and self._pending_return_nav:
                    self._pending_return_nav = False
                    if succeeded:
                        if not self.navigator.getDockedStatus():
                            self.navigator.dock()
                        self._emit_result(
                            'DOCK_OK' if self.navigator.getDockedStatus() else 'DOCK_FAIL'
                        )
                    else:
                        self._emit_result('DOCK_FAIL')
                elif self.state == MissionState.NAV_TO_GOAL:
                    self._emit_result('NAV_OK' if succeeded else 'NAV_FAIL')
            except Exception as exc:
                self.get_logger().error(f'Nav2 startToPose failed: {exc}')
                self._emit_result('NAV_FAIL')

    def _on_sim_nav_status(self, msg: String) -> None:
        status = msg.data.strip().upper()
        if self.state == MissionState.RETURN_AND_DOCK and self._pending_return_nav:
            self._pending_return_nav = False
            if status == 'NAV_OK':
                self._start_dock()
            else:
                self._emit_result('DOCK_FAIL')
        elif self.state == MissionState.NAV_TO_GOAL:
            self._emit_result(status)

    def _on_sim_dock_status(self, msg: String) -> None:
        self._emit_result(msg.data.strip().upper())

    def _on_control_loop(self) -> None:
        if self.state == MissionState.SEARCH:
            if self._now_sec() < self._recovery_until_sec and self.last_target_xyz is not None:
                # Only advance if target was >1.0m away and moving away; otherwise turn in place
                vx = (
                    0.15
                    if (self.last_target_xyz[2] > 1.0 and self.last_target_vel_xz[1] > 0.05)
                    else 0.0
                )
                wz = self.search_ctrl.spin_dir * self.search_ctrl.spin_speed
                self._publish_cmd_vel(vx, wz)
                return
            ang_z, cycle_failed = self.search_ctrl.step(self.control_dt)
            self._publish_cmd_vel(0.0, ang_z)
            if cycle_failed:
                self._emit_result('SEARCH_CYCLE_FAIL')
        elif self.state == MissionState.FOLLOW:
            now = self._now_sec()
            if (
                self.last_target_xyz is None
                or self.last_target_time_sec is None
                or (now - self.last_target_time_sec) > self.target_lost_stop_sec
            ):
                # Safety stop watchdog: zero velocity immediately if detection stream pauses >= 0.5s
                self._publish_cmd_vel(0.0, 0.0)
                return
            tx, _, tz = self.last_target_xyz
            target_vx, target_wz = compute_follow_cmd(
                tx, tz, desired_distance_m=self.desired_distance_m
            )
            vx, wz = smooth_velocity(
                target_vx, target_wz, self._smoothed_vx, self._smoothed_wz, alpha=0.45
            )
            self._publish_cmd_vel(vx, wz)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AmrControllerNode()
    # Use a dedicated executor so TurtleBot4Navigator can use the global executor
    # inside rclpy.spin_until_future_complete() without "Executor is already spinning".
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        if node.navigator is not None:
            node.navigator.destroyNode()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
