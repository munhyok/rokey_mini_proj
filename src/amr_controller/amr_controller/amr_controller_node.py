import math
import threading
import time
from typing import Optional

from car_tracker_msgs.action import ExecuteMission
from car_tracker_msgs.msg import CarDetection, MissionState, TargetState
from geometry_msgs.msg import TwistStamped
from irobot_create_msgs.action import Dock, Undock
from nav2_msgs.action import NavigateThroughPoses, NavigateToPose, Spin
import rclpy
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import LaserScan

try:
    from tf2_ros import Buffer, TransformListener
except ImportError:
    Buffer = None
    TransformListener = None


def clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


class AmrControllerNode(Node):
    """Executes Nav2/Docking actions and visual servoing cmd_vel_nav."""

    def __init__(self) -> None:
        super().__init__('amr_controller_node', enable_rosout=False)

        self.declare_parameter('robot_ns', 'robot4')
        self.declare_parameter('cmd_vel_topic', '/robot4/cmd_vel')
        self.declare_parameter('target_distance_m', 1.0)
        self.declare_parameter('dist_tolerance_m', 0.08)
        self.declare_parameter('roi_threshold', 0.95)
        self.declare_parameter('target_area', 0.06)
        self.declare_parameter('kp_lin_area', 2.0)
        self.declare_parameter('ref_bbox_height_px', 100.0)
        self.declare_parameter('kp_ang', 1.2)
        self.declare_parameter('kp_lin', 0.75)
        self.declare_parameter('max_ang', 1.0)
        self.declare_parameter('max_lin', 0.30)
        self.declare_parameter('ang_deadband', 0.06)
        self.declare_parameter('stop_ang_deadband', 0.12)
        self.declare_parameter('err_x_alpha', 0.7)
        self.declare_parameter('max_ang_step', 0.30)
        self.declare_parameter('signal_timeout_sec', 0.5)
        self.declare_parameter('dummy_avoid_enabled', True)
        self.declare_parameter('dummy_roi_threshold', 0.45)
        self.declare_parameter('dummy_avoid_depth_m', 0.95)
        self.declare_parameter('dummy_avoid_height_px', 55.0)
        self.declare_parameter('dummy_avoid_height_ratio', 0.15)
        self.declare_parameter('dummy_bottom_ratio', 0.82)
        self.declare_parameter('dummy_avoid_ang_vel', 0.65)
        self.declare_parameter('dummy_avoid_turn_sec', 1.5)
        self.declare_parameter('dummy_avoid_pass_sec', 2.0)
        self.declare_parameter('dummy_clear_lin_vel', 0.20)
        self.declare_parameter('wall_avoid_enabled', True)
        self.declare_parameter('wall_stop_dist_m', 0.30)
        self.declare_parameter('wall_front_angle_rad', 0.0)
        self.declare_parameter('spin_step_deg', 45.0)
        self.declare_parameter('spin_ang_vel', 0.45)
        self.declare_parameter('spin_pause_sec', 0.35)
        self.declare_parameter('avoid_turn_sec', 1.6)
        self.declare_parameter('avoid_turn_ang_vel', 0.65)
        self.declare_parameter('avoid_pass_sec', 2.5)
        self.declare_parameter('avoid_pass_lin_vel', 0.20)

        ns = str(self.get_parameter('robot_ns').value).strip('/')
        prefix = f'/{ns}' if ns else ''

        self.cmd_vel_topic = str(self.get_parameter('cmd_vel_topic').value)
        self.target_distance_m = float(self.get_parameter('target_distance_m').value)
        self.dist_tolerance_m = float(self.get_parameter('dist_tolerance_m').value)
        self.roi_threshold = float(self.get_parameter('roi_threshold').value)
        self.target_area = float(self.get_parameter('target_area').value)
        self.kp_lin_area = float(self.get_parameter('kp_lin_area').value)
        self.ref_bbox_height_px = float(self.get_parameter('ref_bbox_height_px').value)
        self.kp_ang = float(self.get_parameter('kp_ang').value)
        self.kp_lin = float(self.get_parameter('kp_lin').value)
        self.max_ang = float(self.get_parameter('max_ang').value)
        self.max_lin = float(self.get_parameter('max_lin').value)
        self.ang_deadband = float(self.get_parameter('ang_deadband').value)
        self.stop_ang_deadband = float(self.get_parameter('stop_ang_deadband').value)
        self.err_x_alpha = float(self.get_parameter('err_x_alpha').value)
        self.max_ang_step = float(self.get_parameter('max_ang_step').value)
        self.signal_timeout_sec = float(self.get_parameter('signal_timeout_sec').value)
        self.dummy_avoid_enabled = bool(self.get_parameter('dummy_avoid_enabled').value)
        self.dummy_roi_threshold = float(self.get_parameter('dummy_roi_threshold').value)
        self.dummy_avoid_depth_m = float(self.get_parameter('dummy_avoid_depth_m').value)
        self.dummy_avoid_height_px = float(self.get_parameter('dummy_avoid_height_px').value)
        self.dummy_avoid_height_ratio = float(
            self.get_parameter('dummy_avoid_height_ratio').value
        )
        self.dummy_bottom_ratio = float(self.get_parameter('dummy_bottom_ratio').value)
        self.dummy_avoid_ang_vel = float(self.get_parameter('dummy_avoid_ang_vel').value)
        self.dummy_avoid_turn_sec = float(self.get_parameter('dummy_avoid_turn_sec').value)
        self.dummy_avoid_pass_sec = float(self.get_parameter('dummy_avoid_pass_sec').value)
        self.dummy_clear_lin_vel = float(self.get_parameter('dummy_clear_lin_vel').value)
        self.wall_avoid_enabled = bool(self.get_parameter('wall_avoid_enabled').value)
        self.wall_stop_dist_m = float(self.get_parameter('wall_stop_dist_m').value)
        self.wall_front_angle_rad = float(self.get_parameter('wall_front_angle_rad').value)
        self.spin_step_deg = float(self.get_parameter('spin_step_deg').value)
        self.spin_ang_vel = float(self.get_parameter('spin_ang_vel').value)
        self.spin_pause_sec = float(self.get_parameter('spin_pause_sec').value)
        self.avoid_turn_sec = float(self.get_parameter('avoid_turn_sec').value)
        self.avoid_turn_ang_vel = float(self.get_parameter('avoid_turn_ang_vel').value)
        self.avoid_pass_sec = float(self.get_parameter('avoid_pass_sec').value)
        self.avoid_pass_lin_vel = float(self.get_parameter('avoid_pass_lin_vel').value)

        self.cb_group = ReentrantCallbackGroup()
        self.mission_state = 'WAIT_WEBCAM'
        self.latest_target_state: Optional[TargetState] = None
        self.latest_target_time = 0.0
        self.latest_detection: Optional[CarDetection] = None
        self.latest_det_time = 0.0
        self.latest_dummy: Optional[CarDetection] = None
        self.latest_dummy_time = 0.0
        self.latest_scan: Optional[LaserScan] = None
        self.latest_scan_time = 0.0
        self.scan_front_angle: Optional[float] = None
        self.avoid_phase = 0
        self.avoid_phase_start = 0.0
        self.avoid_phase_end = 0.0
        self.avoid_turn_dur = 1.0
        self.avoid_cooldown_until = 0.0
        self.avoid_dir = 0.0
        self.filtered_err_x: Optional[float] = None
        self.prev_ang_vel = 0.0
        self.active_sub_goal = None
        self.goal_lock = threading.Lock()
        self.state_lock = threading.Lock()

        # Publishers & Subscribers
        state_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.cmd_pub = self.create_publisher(TwistStamped, self.cmd_vel_topic, 10)
        self.state_sub = self.create_subscription(
            MissionState, '/mission/state', self._state_cb, state_qos, callback_group=self.cb_group
        )
        self.target_sub = self.create_subscription(
            TargetState, '/rc_car/target_state', self._target_cb, 10, callback_group=self.cb_group
        )
        self.det_sub = self.create_subscription(
            CarDetection, '/rc_car/detection', self._det_cb, state_qos, callback_group=self.cb_group
        )
        self.dummy_sub = self.create_subscription(
            CarDetection, '/rc_car/dummy_detection', self._dummy_cb, state_qos, callback_group=self.cb_group
        )
        scan_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.scan_sub = self.create_subscription(
            LaserScan, f'{prefix}/scan', self._scan_cb, scan_qos, callback_group=self.cb_group
        )
        self.tf_buffer = Buffer() if Buffer is not None else None
        self.tf_listener = (
            TransformListener(self.tf_buffer, self) if self.tf_buffer is not None else None
        )

        # Action Clients (Nav2 & Create3)
        self.nav_client = ActionClient(
            self, NavigateToPose, f'{prefix}/navigate_to_pose', callback_group=self.cb_group
        )
        self.nav_through_client = ActionClient(
            self,
            NavigateThroughPoses,
            f'{prefix}/navigate_through_poses',
            callback_group=self.cb_group,
        )
        self.spin_client = ActionClient(
            self, Spin, f'{prefix}/spin', callback_group=self.cb_group
        )
        self.undock_client = ActionClient(
            self, Undock, f'{prefix}/undock', callback_group=self.cb_group
        )
        self.dock_client = ActionClient(
            self, Dock, f'{prefix}/dock', callback_group=self.cb_group
        )

        # Action Server for mission_manager_node
        self.action_server = ActionServer(
            self,
            ExecuteMission,
            '/mission/execute',
            execute_callback=self._execute_mission_cb,
            goal_callback=self._goal_cb,
            cancel_callback=self._cancel_cb,
            callback_group=self.cb_group,
        )

        # 20 Hz control loop for TRACK_AND_APPROACH
        self.ctrl_timer = self.create_timer(0.05, self._control_loop, callback_group=self.cb_group)
        self.get_logger().info(
            f'AmrControllerNode ready | ns={prefix or "/"} | cmd_vel={self.cmd_vel_topic}'
        )

    def _state_cb(self, msg: MissionState) -> None:
        with self.state_lock:
            if self.mission_state == msg.state:
                return
            prev_state = self.mission_state
            self.mission_state = msg.state
        self.get_logger().info(f'Mission state: {prev_state} -> {msg.state}')
        if msg.state == 'TRACK_AND_APPROACH':
            # Cancel any active Nav2/spin goal asynchronously without braking to zero
            with self.goal_lock:
                if self.active_sub_goal is not None:
                    self.active_sub_goal.cancel_goal_async()
        elif msg.state in ('STOP', 'WAIT_WEBCAM', 'CANCEL_NAV', 'DETOUR_CANCEL'):
            self._publish_cmd(0.0, 0.0)

    def _target_cb(self, msg: TargetState) -> None:
        self.latest_target_state = msg
        self.latest_target_time = time.monotonic()

    def _det_cb(self, msg: CarDetection) -> None:
        self.latest_detection = msg
        self.latest_det_time = time.monotonic()

    def _dummy_cb(self, msg: CarDetection) -> None:
        self.latest_dummy = msg
        self.latest_dummy_time = time.monotonic()

    def _scan_cb(self, msg: LaserScan) -> None:
        self.latest_scan = msg
        self.latest_scan_time = time.monotonic()
        if self.scan_front_angle is None and self.tf_buffer is not None and msg.header.frame_id:
            try:
                tf = self.tf_buffer.lookup_transform(
                    'base_link', msg.header.frame_id, rclpy.time.Time()
                )
                q = tf.transform.rotation
                scan_yaw = math.atan2(
                    2.0 * (q.w * q.z + q.x * q.y),
                    1.0 - 2.0 * (q.y * q.y + q.z * q.z),
                )
                # Robot forward (+X in base_link) expressed in scan frame
                self.scan_front_angle = -scan_yaw
                self.get_logger().info(
                    f'Resolved LiDAR front angle from TF ({msg.header.frame_id}): '
                    f'{math.degrees(self.scan_front_angle):.1f} deg'
                )
            except Exception:
                pass

    @staticmethod
    def _angle_diff(a: float, b: float) -> float:
        return math.atan2(math.sin(a - b), math.cos(a - b))

    def _is_front_wall_too_close(self) -> bool:
        """Return True if front ±30 deg LiDAR sees a wall closer than wall_stop_dist_m."""
        if self.latest_scan is None:
            return False
        scan = self.latest_scan
        front_ang = (
            self.scan_front_angle
            if self.scan_front_angle is not None
            else self.wall_front_angle_rad
        )
        half_cone = math.radians(30.0)
        front_hits = []

        ang = float(scan.angle_min)
        inc = float(scan.angle_increment)
        r_min = max(0.08, float(scan.range_min))
        r_max = float(scan.range_max)

        for r in scan.ranges:
            if math.isfinite(r) and r_min < r < r_max:
                if abs(self._angle_diff(ang, front_ang)) <= half_cone:
                    front_hits.append(r)
            ang += inc

        if len(front_hits) < 3:
            return False
        front_hits.sort()
        return front_hits[2] < self.wall_stop_dist_m

    def _goal_cb(self, goal_request: ExecuteMission.Goal) -> GoalResponse:
        if goal_request.task_type not in (
            'navigate',
            'navigate_through',
            'spin',
            'avoid_dummy',
            'undock',
            'dock',
        ):
            self.get_logger().warning(f'Rejected unknown task_type: {goal_request.task_type}')
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _cancel_cb(self, goal_handle) -> CancelResponse:
        self.get_logger().info('Received cancel request for /mission/execute')
        # Only brake if we are NOT immediately transitioning into TRACK_AND_APPROACH
        if self.mission_state != 'TRACK_AND_APPROACH':
            self._publish_cmd(0.0, 0.0)
        return CancelResponse.ACCEPT

    def _execute_mission_cb(self, goal_handle) -> ExecuteMission.Result:
        req = goal_handle.request
        task = req.task_type
        self.get_logger().info(f'Executing task: {task}')

        if task == 'navigate':
            goal_msg = NavigateToPose.Goal()
            goal_msg.pose = req.goal_pose
            return self._run_sub_action(
                self.nav_client, goal_msg, goal_handle, 'navigate_to_pose'
            )
        if task == 'navigate_through':
            goal_msg = NavigateThroughPoses.Goal()
            goal_msg.poses = list(req.goal_poses)
            return self._run_sub_action(
                self.nav_through_client, goal_msg, goal_handle, 'navigate_through_poses'
            )
        if task == 'spin':
            angle = float(req.spin_angle_rad) if abs(req.spin_angle_rad) > 1e-3 else (2.0 * math.pi)
            return self._run_stepped_spin(angle, goal_handle)
        if task == 'avoid_dummy':
            side = 1.0 if float(req.spin_angle_rad) >= 0.0 else -1.0
            return self._run_avoid_dummy(side, goal_handle)
        if task == 'undock':
            return self._run_sub_action(self.undock_client, Undock.Goal(), goal_handle, 'undock')
        if task == 'dock':
            return self._run_sub_action(self.dock_client, Dock.Goal(), goal_handle, 'dock')

        res = ExecuteMission.Result()
        res.success = False
        res.status = 'failed'
        res.message = f'Unsupported task: {task}'
        goal_handle.abort()
        return res

    def _run_stepped_spin(
        self, target_angle_rad: float, parent_handle
    ) -> ExecuteMission.Result:
        """Rotate in small steps with brief pauses so YOLO can cleanly detect rc_car."""
        res = ExecuteMission.Result()
        direction = 1.0 if target_angle_rad >= 0.0 else -1.0
        total_rad = abs(target_angle_rad)
        step_rad = math.radians(max(10.0, self.spin_step_deg))
        ang_vel = min(max(0.15, self.spin_ang_vel), self.max_ang)
        num_steps = max(1, int(math.ceil(total_rad / step_rad)))
        per_step_rad = total_rad / num_steps
        turn_dur = per_step_rad / ang_vel
        pause_dur = max(0.0, self.spin_pause_sec)

        feedback = ExecuteMission.Feedback()
        feedback.current_state = 'stepped_spin'

        for step_idx in range(num_steps):
            # Phase 1: slow turn for one step
            turn_end = time.monotonic() + turn_dur
            while rclpy.ok() and time.monotonic() < turn_end:
                if parent_handle.is_cancel_requested:
                    self._publish_cmd(0.0, 0.0)
                    parent_handle.canceled()
                    res.success = False
                    res.status = 'canceled'
                    res.message = 'stepped_spin canceled'
                    return res
                self._publish_cmd(0.0, direction * ang_vel)
                time.sleep(0.02)

            # Phase 2: brief pause for sharp, blur-free camera frame
            pause_end = time.monotonic() + pause_dur
            while rclpy.ok() and time.monotonic() < pause_end:
                if parent_handle.is_cancel_requested:
                    self._publish_cmd(0.0, 0.0)
                    parent_handle.canceled()
                    res.success = False
                    res.status = 'canceled'
                    res.message = 'stepped_spin canceled'
                    return res
                self._publish_cmd(0.0, 0.0)
                time.sleep(0.02)

            parent_handle.publish_feedback(feedback)

        self._publish_cmd(0.0, 0.0)
        parent_handle.succeed()
        res.success = True
        res.status = 'succeeded'
        res.message = 'stepped_spin succeeded'
        return res

    def _run_avoid_dummy(self, side: float, parent_handle) -> ExecuteMission.Result:
        """Direct cmd_vel bypass: turn away in place until dummy clears, then advance past."""
        res = ExecuteMission.Result()
        ang_vel = min(max(0.2, self.avoid_turn_ang_vel), self.max_ang)
        lin_vel = min(max(0.08, self.avoid_pass_lin_vel), self.max_lin)
        feedback = ExecuteMission.Feedback()
        feedback.current_state = 'avoid_dummy'

        # Phase 1: rotate away in place (min avoid_turn_sec, up to +0.8s if dummy still centered)
        t_start = time.monotonic()
        min_turn_end = t_start + max(0.5, self.avoid_turn_sec)
        max_turn_end = t_start + max(2.4, self.avoid_turn_sec + 0.8)
        while rclpy.ok():
            now = time.monotonic()
            if parent_handle.is_cancel_requested:
                if self.mission_state != 'TRACK_AND_APPROACH':
                    self._publish_cmd(0.0, 0.0)
                parent_handle.canceled()
                res.success = False
                res.status = 'canceled'
                res.message = 'avoid_dummy canceled'
                return res
            if now >= max_turn_end:
                break
            if now >= min_turn_end:
                dummy_still_front = (
                    self.latest_dummy is not None
                    and (now - self.latest_dummy_time) <= self.signal_timeout_sec
                    and self.latest_dummy.detected
                    and abs(self.latest_dummy.err_x) < self.dummy_roi_threshold
                )
                if not dummy_still_front:
                    break
            self._publish_cmd(0.0, side * ang_vel)
            time.sleep(0.02)

        # Phase 2: drive forward past the dummy while watching front LiDAR for walls
        pass_end = time.monotonic() + max(0.5, self.avoid_pass_sec)
        while rclpy.ok() and time.monotonic() < pass_end:
            now = time.monotonic()
            if parent_handle.is_cancel_requested:
                if self.mission_state != 'TRACK_AND_APPROACH':
                    self._publish_cmd(0.0, 0.0)
                parent_handle.canceled()
                res.success = False
                res.status = 'canceled'
                res.message = 'avoid_dummy canceled'
                return res
            wall_ahead = (
                self.wall_avoid_enabled
                and self.latest_scan is not None
                and (now - self.latest_scan_time) <= self.signal_timeout_sec
                and self._is_front_wall_too_close()
            )
            if wall_ahead:
                self.get_logger().info('avoid_dummy: front wall close -> stopping advance early')
                break
            self._publish_cmd(lin_vel, 0.0)
            time.sleep(0.02)

        self._publish_cmd(0.0, 0.0)
        parent_handle.publish_feedback(feedback)
        parent_handle.succeed()
        res.success = True
        res.status = 'succeeded'
        res.message = 'avoid_dummy succeeded'
        return res

    def _run_sub_action(self, client: ActionClient, goal_msg, parent_handle, name: str):
        res = ExecuteMission.Result()
        if not client.wait_for_server(timeout_sec=3.0):
            res.success = False
            res.status = 'failed'
            res.message = f'{name} action server unavailable'
            self.get_logger().error(res.message)
            parent_handle.abort()
            return res

        send_future = client.send_goal_async(goal_msg)
        while rclpy.ok() and not send_future.done():
            if parent_handle.is_cancel_requested:
                parent_handle.canceled()
                res.success = False
                res.status = 'canceled'
                res.message = f'{name} canceled before acceptance'
                return res
            time.sleep(0.02)

        sub_handle = send_future.result()
        if sub_handle is None or not sub_handle.accepted:
            res.success = False
            res.status = 'failed'
            res.message = f'{name} goal rejected'
            self.get_logger().error(res.message)
            parent_handle.abort()
            return res

        with self.goal_lock:
            self.active_sub_goal = sub_handle

        result_future = sub_handle.get_result_async()
        feedback = ExecuteMission.Feedback()
        feedback.current_state = name
        last_fb_time = 0.0

        while rclpy.ok() and not result_future.done():
            if parent_handle.is_cancel_requested:
                cancel_future = sub_handle.cancel_goal_async()
                cancel_deadline = time.monotonic() + 0.5
                while rclpy.ok() and not cancel_future.done() and time.monotonic() < cancel_deadline:
                    time.sleep(0.02)
                with self.goal_lock:
                    self.active_sub_goal = None
                parent_handle.canceled()
                res.success = False
                res.status = 'canceled'
                res.message = f'{name} canceled'
                return res
            now_fb = time.monotonic()
            if (now_fb - last_fb_time) >= 0.2:
                last_fb_time = now_fb
                parent_handle.publish_feedback(feedback)
            time.sleep(0.02)

        with self.goal_lock:
            self.active_sub_goal = None

        wrapped = result_future.result()
        status_code = wrapped.status if wrapped is not None else -1
        # action_msgs/GoalStatus: SUCCEEDED=4, CANCELED=5, ABORTED=6
        if status_code == 4:
            parent_handle.succeed()
            res.success = True
            res.status = 'succeeded'
            res.message = f'{name} succeeded'
        elif status_code == 5:
            parent_handle.canceled()
            res.success = False
            res.status = 'canceled'
            res.message = f'{name} canceled'
        else:
            parent_handle.abort()
            res.success = False
            res.status = 'failed'
            res.message = f'{name} failed (status={status_code})'
        return res

    def _publish_cmd(self, linear_x: float, angular_z: float) -> None:
        # Fixed rule: no reverse motion during normal driving
        safe_lin = clamp(linear_x, 0.0, self.max_lin)
        safe_ang = clamp(angular_z, -self.max_ang, self.max_ang)

        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x = float(safe_lin)
        msg.twist.angular.z = float(safe_ang)
        self.cmd_pub.publish(msg)

    def _control_loop(self) -> None:
        if self.mission_state != 'TRACK_AND_APPROACH':
            self.avoid_phase = 0
            self.filtered_err_x = None
            self.prev_ang_vel = 0.0
            return

        now = time.monotonic()
        wall_blocking_front = (
            self.wall_avoid_enabled
            and self.latest_scan is not None
            and (now - self.latest_scan_time) <= self.signal_timeout_sec
            and self._is_front_wall_too_close()
        )
        use_det = (
            self.latest_detection is not None
            and (now - self.latest_det_time) <= self.signal_timeout_sec
            and self.latest_detection.detected
        )

        # 3-phase local obstacle avoidance (turn away -> pass -> turn back toward car)
        if self.dummy_avoid_enabled:
            if self.avoid_phase == 1:
                max_turn_end = self.avoid_phase_start + max(2.3, self.dummy_avoid_turn_sec + 0.8)
                dummy_still_front = (
                    self.latest_dummy is not None
                    and (now - self.latest_dummy_time) <= self.signal_timeout_sec
                    and self.latest_dummy.detected
                    and abs(self.latest_dummy.err_x) < self.dummy_roi_threshold
                )
                if now >= max_turn_end or (now >= self.avoid_phase_end and not dummy_still_front):
                    self.avoid_turn_dur = min(2.3, max(0.5, now - self.avoid_phase_start))
                    self.avoid_phase = 2
                    self.avoid_phase_end = now + self.dummy_avoid_pass_sec
                    self._publish_cmd(self.dummy_clear_lin_vel, 0.0)
                    return
                self._publish_cmd(0.0, self.avoid_dir * self.dummy_avoid_ang_vel)
                return

            if self.avoid_phase == 2:
                if now >= self.avoid_phase_end or wall_blocking_front:
                    self.avoid_phase = 3
                    self.avoid_phase_end = now + self.avoid_turn_dur
                    self._publish_cmd(0.0, -self.avoid_dir * self.dummy_avoid_ang_vel)
                    return
                self._publish_cmd(self.dummy_clear_lin_vel, 0.0)
                return

            if self.avoid_phase == 3:
                if use_det or now >= self.avoid_phase_end:
                    self.avoid_phase = 0
                    self.avoid_cooldown_until = now + 1.0
                else:
                    self._publish_cmd(0.0, -self.avoid_dir * self.dummy_avoid_ang_vel)
                    return

            if (
                self.avoid_phase == 0
                and now >= self.avoid_cooldown_until
                and self.latest_dummy is not None
                and (now - self.latest_dummy_time) <= self.signal_timeout_sec
                and self.latest_dummy.detected
            ):
                dummy_h = max(0.0, self.latest_dummy.y2 - self.latest_dummy.y1)
                dummy_h_ratio = (
                    (dummy_h / self.latest_dummy.img_height)
                    if self.latest_dummy.img_height > 0.0
                    else 0.0
                )
                depth_close = 0.0 < self.latest_dummy.depth_m < self.dummy_avoid_depth_m
                size_close = (
                    (dummy_h_ratio >= self.dummy_avoid_height_ratio)
                    if self.latest_dummy.img_height > 0.0
                    else (dummy_h >= self.dummy_avoid_height_px)
                )
                bottom_close = (
                    self.latest_dummy.img_height > 0.0
                    and (self.latest_dummy.y2 / self.latest_dummy.img_height) >= self.dummy_bottom_ratio
                )
                is_close = depth_close or size_close or bottom_close

                if is_close and abs(self.latest_dummy.err_x) < self.dummy_roi_threshold:
                    self.avoid_dir = -1.0 if self.latest_dummy.err_x < 0.0 else 1.0
                    self.avoid_phase = 1
                    self.avoid_phase_start = now
                    self.avoid_phase_end = now + self.dummy_avoid_turn_sec
                    dir_str = 'RIGHT' if self.avoid_dir < 0.0 else 'LEFT'
                    self.get_logger().info(
                        f'TRACK_AND_APPROACH: dummy ahead (err_x={self.latest_dummy.err_x:+.2f}, '
                        f'd={self.latest_dummy.depth_m:.2f}m) -> 3-phase avoid {dir_str}'
                    )
                    self._publish_cmd(0.0, self.avoid_dir * self.dummy_avoid_ang_vel)
                    return

        use_ts = (
            self.latest_target_state is not None
            and (now - self.latest_target_time) <= self.signal_timeout_sec
            and self.latest_target_state.valid
        )

        # Safety stop if target signal is lost
        if not use_ts and not use_det:
            self.filtered_err_x = None
            self.prev_ang_vel = 0.0
            self._publish_cmd(0.0, 0.0)
            return

        raw_err_x = self.latest_detection.err_x if use_det else 0.0
        if use_ts and not use_det:
            # Normalize bearing (-pi..pi) roughly into [-1, 1]
            raw_err_x = clamp(-self.latest_target_state.bearing_rad / 0.6, -1.0, 1.0)

        # EMA low-pass filter to reduce bbox jitter
        if self.filtered_err_x is None:
            self.filtered_err_x = raw_err_x
        else:
            a = clamp(self.err_x_alpha, 0.05, 1.0)
            self.filtered_err_x = a * raw_err_x + (1.0 - a) * self.filtered_err_x
        err_x = self.filtered_err_x

        def smooth_ang(target_ang: float) -> float:
            clamped = clamp(target_ang, -self.max_ang, self.max_ang)
            delta = clamp(clamped - self.prev_ang_vel, -self.max_ang_step, self.max_ang_step)
            self.prev_ang_vel += delta
            return self.prev_ang_vel

        ang_vel = -self.kp_ang * err_x if abs(err_x) >= self.ang_deadband else 0.0

        # Only stop forward motion completely if target is far off-center; otherwise curve-pursue
        if abs(err_x) > self.roi_threshold:
            self._publish_cmd(0.0, smooth_ang(ang_vel))
            return

        turn_scale = clamp(1.0 - (abs(err_x) / max(self.roi_threshold, 0.1)) * 0.65, 0.35, 1.0)

        # BBox height check + Depth distance control
        lin_vel = 0.0
        if use_det and self.latest_detection.img_height > 0.0:
            box_h = max(0.0, self.latest_detection.y2 - self.latest_detection.y1)
            ratio = box_h / max(self.ref_bbox_height_px, 1.0)
            if ratio > 1.25:
                # Too close: stop forward motion, use wider deadband to prevent in-place wobble
                stop_ang = -self.kp_ang * err_x if abs(err_x) >= self.stop_ang_deadband else 0.0
                self._publish_cmd(0.0, smooth_ang(stop_ang))
                return

        dist_m = None
        if use_ts and self.latest_target_state.distance_m > 0.0:
            dist_m = self.latest_target_state.distance_m
        elif use_det and self.latest_detection.depth_m > 0.0:
            dist_m = self.latest_detection.depth_m

        if dist_m is not None:
            err_dist = dist_m - self.target_distance_m
            if err_dist > self.dist_tolerance_m:
                lin_vel = self.kp_lin * err_dist * turn_scale
        elif use_det and self.latest_detection.img_width > 0.0 and self.latest_detection.img_height > 0.0:
            box_w = max(0.0, self.latest_detection.x2 - self.latest_detection.x1)
            box_h = max(0.0, self.latest_detection.y2 - self.latest_detection.y1)
            area_ratio = (box_w * box_h) / (
                self.latest_detection.img_width * self.latest_detection.img_height
            )
            err_area = self.target_area - area_ratio
            if err_area > 0.02:
                lin_vel = self.kp_lin_area * err_area * turn_scale

        if wall_blocking_front:
            # Don't drive into a front wall; keep rotating smoothly to track rc_car
            lin_vel = 0.0

        if lin_vel == 0.0 and abs(err_x) < self.stop_ang_deadband:
            ang_vel = 0.0

        self._publish_cmd(lin_vel, smooth_ang(ang_vel))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AmrControllerNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            try:
                node._publish_cmd(0.0, 0.0)
            except Exception:
                pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
