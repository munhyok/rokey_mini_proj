from collections import deque
import math
import threading
import time
from typing import Optional

from car_tracker_msgs.action import ExecuteMission
from car_tracker_msgs.msg import CarDetection, MissionState
from car_tracker_msgs.srv import MissionCommand
from geometry_msgs.msg import PointStamped, PoseStamped, PoseWithCovarianceStamped
from irobot_create_msgs.msg import DockStatus, HazardDetection, HazardDetectionVector
from nav_msgs.msg import OccupancyGrid
import rclpy
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool


class MissionManagerNode(Node):
    """Coordinates mission FSM: WAIT_WEBCAM -> UNDOCK -> SEARCH -> TRACK -> RECOVER -> DOCK."""

    def __init__(self) -> None:
        super().__init__('mission_manager_node', enable_rosout=False)

        self.declare_parameter('robot_ns', 'robot4')
        self.declare_parameter('approach_offset_m', 0.8)
        self.declare_parameter('detect_on_frames', 2)
        self.declare_parameter('lost_timeout_sec', 0.8)
        self.declare_parameter('max_fail_count', 3)
        self.declare_parameter('dock_x', 0.0)
        self.declare_parameter('dock_y', 0.0)
        self.declare_parameter('dock_yaw', 0.0)
        self.declare_parameter('use_fixed_goal', False)
        self.declare_parameter('fixed_goal_x', -1.1473921537399292)
        self.declare_parameter('fixed_goal_y', -1.506129264831543)
        self.declare_parameter('use_waypoint', False)
        self.declare_parameter('waypoint_x', -2.232421875)
        self.declare_parameter('waypoint_y', -0.4537806212902069)
        self.declare_parameter('dummy_clearance_m', 0.55)
        self.declare_parameter('dummy_avoid_offset_m', 0.65)
        self.declare_parameter('dummy_ttl_sec', 5.0)
        self.declare_parameter('dummy_avoid_depth_m', 0.95)
        self.declare_parameter('dummy_avoid_height_px', 50.0)
        self.declare_parameter('dummy_avoid_height_ratio', 0.14)
        self.declare_parameter('dummy_bottom_ratio', 0.82)
        self.declare_parameter('dummy_emergency_depth_m', 0.5)
        self.declare_parameter('dummy_emergency_height_ratio', 0.28)
        self.declare_parameter('dummy_redetour_cooldown_sec', 1.5)
        self.declare_parameter('detour_free_clearance_m', 0.25)
        self.declare_parameter('dummy_roi_threshold', 0.45)
        self.declare_parameter('dummy_on_frames', 1)
        self.declare_parameter('dummy_lost_grace_sec', 5.5)
        self.declare_parameter('use_costmap_dummy_avoid', False)
        self.declare_parameter('bump_avoid_enabled', True)
        self.declare_parameter('bump_avoid_cooldown_sec', 2.5)
        self.declare_parameter('camera_hfov_rad', 1.22)
        self.declare_parameter('rc_path_min_spacing_m', 0.30)
        self.declare_parameter('rc_path_reach_radius_m', 0.40)
        self.declare_parameter('rc_path_max_points', 25)

        ns = str(self.get_parameter('robot_ns').value).strip('/')
        prefix = f'/{ns}' if ns else ''

        self.approach_offset_m = float(self.get_parameter('approach_offset_m').value)
        self.detect_on_frames = int(self.get_parameter('detect_on_frames').value)
        self.lost_timeout_sec = float(self.get_parameter('lost_timeout_sec').value)
        self.max_fail_count = int(self.get_parameter('max_fail_count').value)
        self.dock_x = float(self.get_parameter('dock_x').value)
        self.dock_y = float(self.get_parameter('dock_y').value)
        self.dock_yaw = float(self.get_parameter('dock_yaw').value)
        self.use_fixed_goal = bool(self.get_parameter('use_fixed_goal').value)
        self.fixed_goal_x = float(self.get_parameter('fixed_goal_x').value)
        self.fixed_goal_y = float(self.get_parameter('fixed_goal_y').value)
        self.use_waypoint = bool(self.get_parameter('use_waypoint').value)
        self.waypoint_x = float(self.get_parameter('waypoint_x').value)
        self.waypoint_y = float(self.get_parameter('waypoint_y').value)
        self.dummy_clearance_m = float(self.get_parameter('dummy_clearance_m').value)
        self.dummy_avoid_offset_m = float(self.get_parameter('dummy_avoid_offset_m').value)
        self.dummy_ttl_sec = float(self.get_parameter('dummy_ttl_sec').value)
        self.dummy_avoid_depth_m = float(self.get_parameter('dummy_avoid_depth_m').value)
        self.dummy_avoid_height_px = float(self.get_parameter('dummy_avoid_height_px').value)
        self.dummy_avoid_height_ratio = float(
            self.get_parameter('dummy_avoid_height_ratio').value
        )
        self.dummy_bottom_ratio = float(self.get_parameter('dummy_bottom_ratio').value)
        self.dummy_emergency_depth_m = float(self.get_parameter('dummy_emergency_depth_m').value)
        self.dummy_emergency_height_ratio = float(
            self.get_parameter('dummy_emergency_height_ratio').value
        )
        self.dummy_redetour_cooldown_sec = float(
            self.get_parameter('dummy_redetour_cooldown_sec').value
        )
        self.detour_free_clearance_m = float(self.get_parameter('detour_free_clearance_m').value)
        self.dummy_roi_threshold = float(self.get_parameter('dummy_roi_threshold').value)
        self.dummy_on_frames = int(self.get_parameter('dummy_on_frames').value)
        self.dummy_lost_grace_sec = float(self.get_parameter('dummy_lost_grace_sec').value)
        self.use_costmap_dummy_avoid = bool(self.get_parameter('use_costmap_dummy_avoid').value)
        self.bump_avoid_enabled = bool(self.get_parameter('bump_avoid_enabled').value)
        self.bump_avoid_cooldown_sec = float(self.get_parameter('bump_avoid_cooldown_sec').value)
        self.camera_hfov_rad = float(self.get_parameter('camera_hfov_rad').value)
        self.rc_path_min_spacing_m = float(self.get_parameter('rc_path_min_spacing_m').value)
        self.rc_path_reach_radius_m = float(self.get_parameter('rc_path_reach_radius_m').value)
        self.rc_path_max_points = max(1, int(self.get_parameter('rc_path_max_points').value))

        self.cb_group = ReentrantCallbackGroup()
        self.fsm_lock = threading.RLock()

        # FSM state
        self.state = 'WAIT_WEBCAM'
        self.fail_count = 0
        self.mission_start_time = 0.0
        self.on_streak = 0
        self.det_window = deque(maxlen=5)
        self.last_det_time = 0.0
        self.last_det_err_x = 0.0
        self.track_det_count = 0

        # Sensor / feedback caches
        self.webcam_detected = False
        self.webcam_point: Optional[PointStamped] = None
        self.dummy_point: Optional[PointStamped] = None
        self.last_dummy_time = 0.0
        self.target_point: Optional[PointStamped] = None
        self.robot_pose: Optional[PoseWithCovarianceStamped] = None
        self.is_docked = False
        self.dock_visible = False
        self.is_detour_goal = False
        self.is_waypoint_goal = False
        self.waypoint_done = False
        self.dummy_streak = 0
        self.last_avoid_dummy_time = 0.0
        self.last_detour_trigger_time = 0.0
        self.last_bump_avoid_time = 0.0
        self.last_dummy_log_time = 0.0
        self.detour_queue: deque[PoseStamped] = deque()
        self.detour_includes_target = False
        self.detour_return_state = 'SEARCH'
        self.pending_avoid_side = 1.0
        self.rc_path: deque[tuple[float, float]] = deque(maxlen=self.rc_path_max_points)
        self.is_rc_path_goal = False
        self.costmap: Optional[OccupancyGrid] = None
        self.static_map: Optional[OccupancyGrid] = None

        # Active ExecuteMission action tracking
        self.active_goal_handle = None
        self.action_in_flight = False
        self.cancel_pending = False

        # Publishers & Services
        state_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.state_pub = self.create_publisher(MissionState, '/mission/state', state_qos)
        self.cmd_srv = self.create_service(
            MissionCommand, '/mission/command', self._command_cb, callback_group=self.cb_group
        )
        self.exec_client = ActionClient(
            self, ExecuteMission, '/mission/execute', callback_group=self.cb_group
        )

        # Subscriptions
        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.create_subscription(
            Bool, '/webcam/car_detected', self._webcam_det_cb, 10, callback_group=self.cb_group
        )
        self.create_subscription(
            PointStamped,
            '/rc_car/webcam_point',
            self._webcam_point_cb,
            reliable_qos,
            callback_group=self.cb_group,
        )
        self.create_subscription(
            PointStamped,
            '/dummy/webcam_point',
            self._dummy_point_cb,
            10,
            callback_group=self.cb_group,
        )
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.create_subscription(
            CarDetection, '/rc_car/detection', self._robot_det_cb, sensor_qos, callback_group=self.cb_group
        )
        self.create_subscription(
            CarDetection,
            '/rc_car/dummy_detection',
            self._robot_dummy_cb,
            sensor_qos,
            callback_group=self.cb_group,
        )
        self.create_subscription(
            PointStamped,
            '/rc_car/target_point',
            self._target_point_cb,
            10,
            callback_group=self.cb_group,
        )
        self.create_subscription(
            PoseWithCovarianceStamped,
            f'{prefix}/amcl_pose',
            self._amcl_cb,
            10,
            callback_group=self.cb_group,
        )
        self.create_subscription(
            DockStatus,
            f'{prefix}/dock_status',
            self._dock_status_cb,
            10,
            callback_group=self.cb_group,
        )
        hazard_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.create_subscription(
            HazardDetectionVector,
            f'{prefix}/hazard_detection',
            self._hazard_cb,
            hazard_qos,
            callback_group=self.cb_group,
        )
        map_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.create_subscription(
            OccupancyGrid,
            f'{prefix}/map',
            self._map_cb,
            map_qos,
            callback_group=self.cb_group,
        )

        self.fsm_timer = self.create_timer(0.1, self._fsm_tick, callback_group=self.cb_group)
        self.get_logger().info(f'MissionManagerNode ready | ns={prefix or "/"}')

    def _set_state(self, new_state: str) -> None:
        if self.state != new_state:
            if new_state == 'TRACK_AND_APPROACH':
                self.last_det_time = time.monotonic()
                self.fail_count = 0
                self.track_det_count = 0
            self.get_logger().info(f'FSM: {self.state} -> {new_state}')
            self.state = new_state

    def _webcam_det_cb(self, msg: Bool) -> None:
        self.webcam_detected = bool(msg.data)

    def _webcam_point_cb(self, msg: PointStamped) -> None:
        self.webcam_point = msg

    def _dummy_point_cb(self, msg: PointStamped) -> None:
        self.dummy_point = msg
        self.last_dummy_time = time.monotonic()

    def _target_point_cb(self, msg: PointStamped) -> None:
        self.target_point = msg

    def _amcl_cb(self, msg: PoseWithCovarianceStamped) -> None:
        self.robot_pose = msg

    def _dock_status_cb(self, msg: DockStatus) -> None:
        self.is_docked = bool(msg.is_docked)
        self.dock_visible = bool(msg.dock_visible)

    def _hazard_cb(self, msg: HazardDetectionVector) -> None:
        if not self.bump_avoid_enabled or not msg.detections:
            return

        bump_det = None
        for det in msg.detections:
            if det.type == HazardDetection.BUMP:
                bump_det = det
                break
        if bump_det is None:
            return

        now = time.monotonic()
        if (
            self.state not in ('SEARCH', 'LOST_RECOVERY')
            or self.is_detour_goal
            or (now - self.last_bump_avoid_time) < self.bump_avoid_cooldown_sec
        ):
            return

        frame = (bump_det.header.frame_id or '').lower()
        if 'left' in frame:
            side = -1.0  # Left bumper hit -> turn right
        elif 'right' in frame:
            side = 1.0  # Right bumper hit -> turn left
        else:
            side = 1.0  # Center bumper hit -> default turn left

        with self.fsm_lock:
            if self.state not in ('SEARCH', 'LOST_RECOVERY') or self.is_detour_goal:
                return
            self.last_bump_avoid_time = now
            self.last_detour_trigger_time = now
            self.detour_return_state = self.state
            self.pending_avoid_side = side
            dir_str = 'RIGHT' if side < 0.0 else 'LEFT'
            self.get_logger().warning(
                f'Bumper collision detected ({frame or "unknown"}) -> cmd_vel avoid {dir_str}'
            )
            if self.action_in_flight:
                self._cancel_active_action()
                self._set_state('DETOUR_CANCEL')
            else:
                self.is_detour_goal = True
                self._send_action('avoid_dummy', spin_angle=self.pending_avoid_side)

    def _costmap_cb(self, msg: OccupancyGrid) -> None:
        self.costmap = msg

    def _map_cb(self, msg: OccupancyGrid) -> None:
        self.static_map = msg

    def _is_pose_free(
        self, x: float, y: float, clearance_m: Optional[float] = None
    ) -> bool:
        """Check whether (x, y) in map frame is free of walls/obstacles."""
        if self.costmap is not None:
            grid = self.costmap
            is_costmap = True
        elif self.static_map is not None:
            grid = self.static_map
            is_costmap = False
        else:
            return True

        res = float(grid.info.resolution)
        w = int(grid.info.width)
        h = int(grid.info.height)
        if res <= 0.0 or w <= 0 or h <= 0 or len(grid.data) < w * h:
            return True

        ox = float(grid.info.origin.position.x)
        oy = float(grid.info.origin.position.y)
        cx = int(math.floor((x - ox) / res))
        cy = int(math.floor((y - oy) / res))
        if not (0 <= cx < w and 0 <= cy < h):
            return False

        if is_costmap:
            # Costmap already includes robot inflation; check only immediate cell neighborhood
            r = 1
        else:
            clr = self.detour_free_clearance_m if clearance_m is None else clearance_m
            r = max(1, int(round(max(0.0, clr) / res)))
        data = grid.data
        for dy in range(-r, r + 1):
            ny = cy + dy
            if ny < 0 or ny >= h:
                return False
            row_off = ny * w
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy > r * r:
                    continue
                nx = cx + dx
                if nx < 0 or nx >= w:
                    return False
                val = int(data[row_off + nx])
                if is_costmap:
                    # 0..98 passable, 99 inscribed obstacle, 100 lethal, -1 unknown
                    if val < 0 or val >= 95:
                        return False
                else:
                    if val != 0:
                        return False
        return True

    def _get_robot_xy_yaw(self) -> Optional[tuple[float, float, float]]:
        if self.robot_pose is None:
            return None
        pos = self.robot_pose.pose.pose.position
        ori = self.robot_pose.pose.pose.orientation
        yaw = math.atan2(
            2.0 * (ori.w * ori.z + ori.x * ori.y),
            1.0 - 2.0 * (ori.y * ori.y + ori.z * ori.z),
        )
        return float(pos.x), float(pos.y), float(yaw)

    def _prune_reached_rc_path(self) -> None:
        pose = self._get_robot_xy_yaw()
        if pose is None:
            return
        rx, ry, _ = pose
        while self.rc_path:
            bx, by = self.rc_path[0]
            if math.hypot(bx - rx, by - ry) <= self.rc_path_reach_radius_m:
                self.rc_path.popleft()
            else:
                break

    def _robot_det_cb(self, msg: CarDetection) -> None:
        self.det_window.append(bool(msg.detected))
        self.on_streak = sum(1 for d in self.det_window if d)
        if msg.detected:
            self.last_det_time = time.monotonic()
            self.last_det_err_x = float(msg.err_x)
            if self.state == 'TRACK_AND_APPROACH':
                self.track_det_count += 1
            # Record RC car breadcrumb in map frame using depth + bearing when available
            # Immediately switch to TRACK_AND_APPROACH without waiting for Nav2 cancel ACK
            if self.on_streak >= self.detect_on_frames:
                with self.fsm_lock:
                    if self.state in ('SEARCH', 'SPIN_SEARCH', 'LOST_RECOVERY', 'DETOUR_CANCEL'):
                        self.get_logger().info(
                            f'Robot camera detected rc_car ({self.on_streak}/{len(self.det_window)} frames) '
                            f'-> immediate TRACK_AND_APPROACH'
                        )
                        self.detour_queue.clear()
                        self.is_detour_goal = False
                        self.is_rc_path_goal = False
                        if self.action_in_flight:
                            self._cancel_active_action()
                        self._set_state('TRACK_AND_APPROACH')
                        self._publish_state()

            # Record RC car breadcrumb in map frame using depth + bearing when available
            if 0.15 < msg.depth_m < 4.5:
                pose = self._get_robot_xy_yaw()
                if pose is not None:
                    rx, ry, yaw = pose
                    theta = -msg.err_x * (self.camera_hfov_rad * 0.5)
                    world_ang = yaw + theta
                    mx = rx + msg.depth_m * math.cos(world_ang)
                    my = ry + msg.depth_m * math.sin(world_ang)
                    if self._is_pose_free(mx, my, clearance_m=0.15):
                        with self.fsm_lock:
                            if (
                                not self.rc_path
                                or math.hypot(mx - self.rc_path[-1][0], my - self.rc_path[-1][1])
                                >= self.rc_path_min_spacing_m
                            ):
                                self.rc_path.append((mx, my))

    def _robot_dummy_cb(self, msg: CarDetection) -> None:
        if not msg.detected:
            self.dummy_streak = 0
            return

        now = time.monotonic()
        box_h = max(0.0, msg.y2 - msg.y1)
        h_ratio = (box_h / msg.img_height) if msg.img_height > 0.0 else 0.0
        bottom_ratio = (msg.y2 / msg.img_height) if msg.img_height > 0.0 else 0.0
        depth_close = 0.0 < msg.depth_m < self.dummy_avoid_depth_m
        size_close = (
            (h_ratio >= self.dummy_avoid_height_ratio)
            if msg.img_height > 0.0
            else (box_h >= self.dummy_avoid_height_px)
        )
        bottom_close = (msg.img_height > 0.0) and (bottom_ratio >= self.dummy_bottom_ratio)
        # Trigger if close by depth, bbox height, OR cropped near bottom edge of frame
        is_close = depth_close or size_close or bottom_close

        if not is_close or abs(msg.err_x) >= self.dummy_roi_threshold:
            self.dummy_streak = 0
            return

        self.dummy_streak += 1
        self.last_avoid_dummy_time = now

        # When Nav2 costmap handles /dummy/obstacles_amr, skip manual DETOUR_CANCEL preemption
        if self.use_costmap_dummy_avoid:
            return

        since_last = now - self.last_detour_trigger_time
        if (
            self.state in ('SEARCH', 'LOST_RECOVERY')
            and not self.is_detour_goal
            and since_last >= 2.0
            and self.dummy_streak >= self.dummy_on_frames
        ):
            with self.fsm_lock:
                if self.state not in ('SEARCH', 'LOST_RECOVERY') or self.is_detour_goal:
                    return
                self.dummy_streak = 0
                self.last_detour_trigger_time = now
                self.detour_return_state = self.state
                # If dummy is on left (err_x < 0), steer right (-1); else steer left (+1)
                self.pending_avoid_side = -1.0 if msg.err_x < 0.0 else 1.0
                dir_str = 'RIGHT' if self.pending_avoid_side < 0.0 else 'LEFT'
                self.get_logger().info(
                    f'AMR detected dummy ahead (err_x={msg.err_x:+.2f}, depth={msg.depth_m:.2f}m, '
                    f'h_ratio={h_ratio:.2f}, bottom={bottom_ratio:.2f}) -> cmd_vel avoid {dir_str}'
                )
                if self.action_in_flight:
                    self._cancel_active_action()
                    self._set_state('DETOUR_CANCEL')
                else:
                    self.is_detour_goal = True
                    self._send_action('avoid_dummy', spin_angle=self.pending_avoid_side)

    def _command_cb(
        self, request: MissionCommand.Request, response: MissionCommand.Response
    ) -> MissionCommand.Response:
        cmd = request.command.strip().lower()
        with self.fsm_lock:
            if cmd == 'stop':
                self._cancel_active_action()
                self._set_state('STOP')
                response.success = True
                response.message = 'Mission stopped'
            elif cmd in ('restart', 'start'):
                self._cancel_active_action()
                self.fail_count = 0
                self.on_streak = 0
                self.det_window.clear()
                self.detour_queue.clear()
                self.rc_path.clear()
                self.is_detour_goal = False
                self.is_rc_path_goal = False
                self._set_state('WAIT_WEBCAM')
                response.success = True
                response.message = 'Mission reset to WAIT_WEBCAM'
            elif cmd == 'dock':
                self._cancel_active_action()
                self._set_state('DOCK_APPROACH')
                response.success = True
                response.message = 'Returning to dock'
            else:
                response.success = False
                response.message = f'Unknown command: {cmd}'
        return response

    def _build_approach_pose(self, pt: PointStamped) -> PoseStamped:
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = pt.header.frame_id or 'map'
        self.is_detour_goal = False

        cx, cy = pt.point.x, pt.point.y
        if self.robot_pose is not None:
            rx = self.robot_pose.pose.pose.position.x
            ry = self.robot_pose.pose.pose.position.y
            yaw = math.atan2(cy - ry, cx - rx)
            dist = math.hypot(cx - rx, cy - ry)
            if not self.use_fixed_goal and dist > self.approach_offset_m:
                gx = cx - self.approach_offset_m * math.cos(yaw)
                gy = cy - self.approach_offset_m * math.sin(yaw)
            elif self.use_fixed_goal:
                gx, gy = cx, cy
            else:
                gx, gy = rx, ry

            # Detour around dummy obstacle if it blocks the straight path
            if (
                self.dummy_point is not None
                and (time.monotonic() - self.last_dummy_time) <= self.dummy_ttl_sec
            ):
                dx, dy = self.dummy_point.point.x, self.dummy_point.point.y
                seg_dx, seg_dy = gx - rx, gy - ry
                seg_len_sq = seg_dx * seg_dx + seg_dy * seg_dy
                if seg_len_sq > 0.04:
                    t = max(0.0, min(1.0, ((dx - rx) * seg_dx + (dy - ry) * seg_dy) / seg_len_sq))
                    proj_x = rx + t * seg_dx
                    proj_y = ry + t * seg_dy
                    perp_dist = math.hypot(dx - proj_x, dy - proj_y)
                    if 0.05 < t < 0.95 and perp_dist < self.dummy_clearance_m:
                        # Choose side opposite to dummy obstacle relative to path
                        cross = seg_dx * (dy - ry) - seg_dy * (dx - rx)
                        pref_side = -1.0 if cross >= 0.0 else 1.0
                        seg_len = math.sqrt(seg_len_sq)
                        nx = -seg_dy / seg_len
                        ny = seg_dx / seg_len
                        for side in (pref_side, -pref_side):
                            cand_x = dx + side * self.dummy_avoid_offset_m * nx
                            cand_y = dy + side * self.dummy_avoid_offset_m * ny
                            if self._is_pose_free(cand_x, cand_y):
                                gx, gy = cand_x, cand_y
                                yaw = math.atan2(gy - ry, gx - rx)
                                self.is_detour_goal = True
                                self.get_logger().info(
                                    f'Dummy obstacle on path -> detouring via ({gx:.2f}, {gy:.2f})'
                                )
                                break
        else:
            yaw = 0.0
            gx, gy = cx, cy

        pose.pose.position.x = float(gx)
        pose.pose.position.y = float(gy)
        pose.pose.orientation.z = math.sin(yaw * 0.5)
        pose.pose.orientation.w = math.cos(yaw * 0.5)
        return pose

    def _make_map_pose(self, x: float, y: float, yaw: float) -> PoseStamped:
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = 'map'
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.orientation.z = math.sin(yaw * 0.5)
        pose.pose.orientation.w = math.cos(yaw * 0.5)
        return pose

    def _build_amr_detour_plan(
        self, dummy_err_x: float, dummy_depth_m: float
    ) -> list[PoseStamped]:
        """Build a 2-stage L-shaped bypass (sidestep then pass-by) using estimated dummy position."""
        rpose = self._get_robot_xy_yaw()
        if rpose is None:
            return []
        rx, ry, yaw = rpose

        # Estimate dummy position in robot frame from depth and horizontal bearing
        d = dummy_depth_m if (0.2 < dummy_depth_m < 3.0) else 0.7
        theta = -dummy_err_x * (self.camera_hfov_rad * 0.5)
        d_fwd = max(0.35, min(1.5, d * math.cos(theta)))
        d_lat = d * math.sin(theta)

        # If dummy is on left (err_x < 0), prefer steering right (side = -1); else left (side = +1)
        pref = -1.0 if dummy_err_x < 0.0 else 1.0
        fx, fy = math.cos(yaw), math.sin(yaw)
        lx, ly = -math.sin(yaw), math.cos(yaw)

        tight_offset = min(0.45, self.dummy_avoid_offset_m)
        pass_fwd = d_fwd + 0.45
        side_trials = [
            (pref, self.dummy_avoid_offset_m),
            (pref, tight_offset),
            (-pref, self.dummy_avoid_offset_m),
            (-pref, tight_offset),
        ]

        for side, clr in side_trials:
            lat_target = d_lat + side * clr
            # Stage 1: pure lateral sidestep to clear dummy width first
            s1x = rx + lat_target * lx
            s1y = ry + lat_target * ly
            if not self._is_pose_free(s1x, s1y):
                continue

            plan = [self._make_map_pose(s1x, s1y, yaw)]

            # Stage 2: advance past the dummy along the cleared lane
            s2x = rx + pass_fwd * fx + lat_target * lx
            s2y = ry + pass_fwd * fy + lat_target * ly
            if self._is_pose_free(s2x, s2y):
                plan.append(self._make_map_pose(s2x, s2y, yaw))
            return plan

        return []

    def _build_dock_front_pose(self) -> PoseStamped:
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = 'map'
        pose.pose.position.x = self.dock_x
        pose.pose.position.y = self.dock_y
        pose.pose.orientation.z = math.sin(self.dock_yaw * 0.5)
        pose.pose.orientation.w = math.cos(self.dock_yaw * 0.5)
        return pose

    def _get_active_search_goal_pose(self) -> Optional[PoseStamped]:
        """Return the current target PoseStamped for SEARCH without triggering webcam dummy detour."""
        if self.use_waypoint and not self.waypoint_done:
            pt = PointStamped()
            pt.header.stamp = self.get_clock().now().to_msg()
            pt.header.frame_id = 'map'
            pt.point.x = self.waypoint_x
            pt.point.y = self.waypoint_y
            self.is_waypoint_goal = True
        else:
            pt = self._get_search_point()
            if pt is None:
                return None
            self.is_waypoint_goal = False

        cx, cy = pt.point.x, pt.point.y
        rpose = self._get_robot_xy_yaw()
        if rpose is not None:
            rx, ry, _ = rpose
            yaw = math.atan2(cy - ry, cx - rx)
            dist = math.hypot(cx - rx, cy - ry)
            if not self.use_fixed_goal and dist > self.approach_offset_m:
                gx = cx - self.approach_offset_m * math.cos(yaw)
                gy = cy - self.approach_offset_m * math.sin(yaw)
            elif self.use_fixed_goal:
                gx, gy = cx, cy
            else:
                gx, gy = rx, ry
        else:
            gx, gy, yaw = cx, cy, 0.0
        return self._make_map_pose(gx, gy, yaw)

    def _send_action(
        self,
        task_type: str,
        goal_pose: Optional[PoseStamped] = None,
        spin_angle: float = 0.0,
        goal_poses: Optional[list[PoseStamped]] = None,
    ) -> None:
        with self.fsm_lock:
            if self.action_in_flight:
                return
            if not self.exec_client.server_is_ready():
                self.get_logger().warning('/mission/execute action server not available yet')
                return

            goal = ExecuteMission.Goal()
            goal.task_type = task_type
            if goal_pose is not None:
                goal.goal_pose = goal_pose
            if goal_poses is not None:
                goal.goal_poses = goal_poses
            goal.spin_angle_rad = float(spin_angle)

            self.action_in_flight = True
            self.cancel_pending = False
            future = self.exec_client.send_goal_async(goal)
            future.add_done_callback(lambda f: self._on_goal_response(f, task_type))

    def _on_goal_response(self, future, task_type: str) -> None:
        with self.fsm_lock:
            handle = future.result()
            if handle is None or not handle.accepted:
                self.action_in_flight = False
                self.active_goal_handle = None
                self.get_logger().warning(f'Action {task_type} rejected')
                self._handle_action_result(task_type, 'failed')
                return

            self.active_goal_handle = handle
            if self.cancel_pending:
                handle.cancel_goal_async()
            res_future = handle.get_result_async()
            res_future.add_done_callback(lambda f: self._on_action_result(f, task_type))

    def _on_action_result(self, future, task_type: str) -> None:
        with self.fsm_lock:
            self.action_in_flight = False
            self.active_goal_handle = None
            self.cancel_pending = False
            wrapped = future.result()
            status = wrapped.result.status if wrapped is not None else 'failed'
            msg = wrapped.result.message if wrapped is not None else ''
            self._handle_action_result(task_type, status, msg)

    def _cancel_active_action(self) -> None:
        if self.active_goal_handle is not None:
            self.cancel_pending = True
            self.active_goal_handle.cancel_goal_async()
        elif self.action_in_flight:
            self.cancel_pending = True

    def _handle_action_result(self, task_type: str, status: str, msg: str = '') -> None:
        detail = f' ({msg})' if msg else ''
        self.get_logger().info(
            f'Action finished: {task_type} -> {status}{detail} (state={self.state})'
        )

        if self.state == 'TRACK_AND_APPROACH':
            # Ignore late cancel/finish callbacks from preempted Nav2/spin actions
            return

        if self.state == 'CANCEL_NAV':
            self.detour_queue.clear()
            self.is_detour_goal = False
            self.is_rc_path_goal = False
            self.fail_count = 0
            self.last_det_time = time.monotonic()
            self._set_state('TRACK_AND_APPROACH')
            self._publish_state()
            return

        if self.state == 'DETOUR_CANCEL':
            self._set_state(self.detour_return_state)
            self.is_detour_goal = True
            self._send_action('avoid_dummy', spin_angle=self.pending_avoid_side)
            return

        if self.state == 'UNDOCK':
            if status == 'succeeded':
                self._set_state('SEARCH')
            else:
                self._set_state('WAIT_WEBCAM')
            return

        if self.state == 'SEARCH':
            if status == 'succeeded':
                if self.is_detour_goal:
                    self.is_detour_goal = False
                    self.last_detour_trigger_time = time.monotonic()
                    self.get_logger().info('Dummy avoided -> resuming SEARCH goal')
                    self._set_state('SEARCH')
                elif self.is_waypoint_goal:
                    self.is_waypoint_goal = False
                    self.waypoint_done = True
                    self.get_logger().info('Waypoint reached -> heading to final target')
                    self._set_state('SEARCH')
                else:
                    self._set_state('SPIN_SEARCH')
            elif status != 'canceled':
                if self.is_detour_goal:
                    self.detour_queue.clear()
                    self.is_detour_goal = False
                    self.detour_includes_target = False
                    self.get_logger().warning(
                        'Detour goal failed -> resuming original SEARCH goal without counting failure'
                    )
                    self._set_state('SEARCH')
                else:
                    self.is_detour_goal = False
                    self.is_waypoint_goal = False
                    self._register_failure()
            return

        if self.state == 'SPIN_SEARCH':
            if task_type == 'spin' and status != 'canceled':
                self._register_failure()
            return

        if self.state == 'LOST_RECOVERY':
            if self.is_detour_goal:
                self.is_detour_goal = False
                self.last_detour_trigger_time = time.monotonic()
                self.get_logger().info('Dummy avoided -> resuming LOST_RECOVERY')
                return
            if status == 'succeeded':
                if self.is_rc_path_goal:
                    self.is_rc_path_goal = False
                    self._prune_reached_rc_path()
                    if self.rc_path:
                        # Continue following remaining RC car escape breadcrumbs
                        self._set_state('LOST_RECOVERY')
                    else:
                        self.get_logger().info('RC car path exhausted -> SPIN_SEARCH')
                        self._set_state('SPIN_SEARCH')
                else:
                    self._set_state('SPIN_SEARCH')
            elif status != 'canceled':
                if self.is_rc_path_goal and self.rc_path:
                    self.is_rc_path_goal = False
                    self.get_logger().warning('Breadcrumb nav failed -> trying next breadcrumb')
                else:
                    self.is_rc_path_goal = False
                    self._register_failure()
            return

        if self.state == 'DOCK_APPROACH':
            if status == 'succeeded':
                self._set_state('DOCK')
            else:
                self._set_state('STOP')
            return

        if self.state == 'DOCK':
            self._set_state('WAIT_WEBCAM' if status == 'succeeded' else 'STOP')

    def _register_failure(self) -> None:
        self.fail_count += 1
        self.get_logger().warning(f'Search failure #{self.fail_count}/{self.max_fail_count}')
        if self.fail_count >= self.max_fail_count:
            self._set_state('DOCK_APPROACH')
        else:
            self._set_state('SEARCH')

    def _publish_state(self) -> None:
        if not rclpy.ok():
            return
        msg = MissionState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.state = self.state
        msg.fail_count = min(self.fail_count, 255)
        msg.elapsed_sec = (
            float(time.monotonic() - self.mission_start_time)
            if self.mission_start_time > 0.0
            else 0.0
        )
        try:
            self.state_pub.publish(msg)
        except Exception:
            pass

    def _get_search_point(self) -> Optional[PointStamped]:
        if self.use_fixed_goal:
            pt = PointStamped()
            pt.header.stamp = self.get_clock().now().to_msg()
            pt.header.frame_id = 'map'
            pt.point.x = self.fixed_goal_x
            pt.point.y = self.fixed_goal_y
            return pt
        return self.webcam_point or self.target_point

    def _fsm_tick(self) -> None:
        with self.fsm_lock:
            now = time.monotonic()

            if self.state == 'WAIT_WEBCAM':
                has_goal = self.use_fixed_goal or (self.webcam_point is not None)
                if self.webcam_detected and has_goal:
                    self.fail_count = 0
                    self.waypoint_done = False
                    self.is_waypoint_goal = False
                    self.is_detour_goal = False
                    self.is_rc_path_goal = False
                    self.detour_queue.clear()
                    self.rc_path.clear()
                    self.mission_start_time = now
                    if self.is_docked:
                        self._set_state('UNDOCK')
                    else:
                        self._set_state('SEARCH')

            elif self.state == 'UNDOCK':
                self._send_action('undock')

            elif self.state in ('SEARCH', 'SPIN_SEARCH', 'LOST_RECOVERY'):
                # Transition immediately to TRACK_AND_APPROACH when onboard YOLO sees rc_car
                if self.on_streak >= self.detect_on_frames:
                    self.get_logger().info(
                        f'Robot camera detected rc_car ({self.on_streak}/{len(self.det_window)} frames) '
                        f'-> immediate TRACK_AND_APPROACH'
                    )
                    self.detour_queue.clear()
                    self.is_detour_goal = False
                    self.is_rc_path_goal = False
                    if self.action_in_flight:
                        self._cancel_active_action()
                    self._set_state('TRACK_AND_APPROACH')
                elif not self.action_in_flight:
                    if self.state == 'SEARCH':
                        if self.use_waypoint and not self.waypoint_done:
                            pt = PointStamped()
                            pt.header.stamp = self.get_clock().now().to_msg()
                            pt.header.frame_id = 'map'
                            pt.point.x = self.waypoint_x
                            pt.point.y = self.waypoint_y
                            pose = self._build_approach_pose(pt)
                            if not self.is_detour_goal:
                                self.is_waypoint_goal = True
                            self._send_action('navigate', goal_pose=pose)
                        else:
                            pt = self._get_search_point()
                            if pt is not None:
                                self.is_waypoint_goal = False
                                self._send_action('navigate', goal_pose=self._build_approach_pose(pt))
                    elif self.state == 'SPIN_SEARCH':
                        # Spin toward the side where RC car was last seen (err_x > 0 -> clockwise)
                        spin_dir = -1.0 if self.last_det_err_x > 0.0 else 1.0
                        self._send_action('spin', spin_angle=spin_dir * 2.0 * math.pi)
                    elif self.state == 'LOST_RECOVERY':
                        self._prune_reached_rc_path()
                        if self.rc_path:
                            pts = list(self.rc_path)
                            self.rc_path.clear()
                            rpose = self._get_robot_xy_yaw()
                            poses = []
                            for idx, (bx, by) in enumerate(pts):
                                if idx + 1 < len(pts):
                                    nx, ny = pts[idx + 1]
                                    yaw = math.atan2(ny - by, nx - bx)
                                elif idx > 0:
                                    px, py = pts[idx - 1]
                                    yaw = math.atan2(by - py, bx - px)
                                elif rpose is not None:
                                    yaw = math.atan2(by - rpose[1], bx - rpose[0])
                                else:
                                    yaw = 0.0
                                poses.append(self._make_map_pose(bx, by, yaw))
                            self.is_rc_path_goal = True
                            self.get_logger().info(
                                f'Following RC car breadcrumb path ({len(poses)} poses)'
                            )
                            if len(poses) > 1:
                                self._send_action('navigate_through', goal_poses=poses)
                            else:
                                self._send_action('navigate', goal_pose=poses[0])
                        else:
                            self.is_rc_path_goal = False
                            pt = self.target_point or self._get_search_point()
                            if pt is not None:
                                self._send_action('navigate', goal_pose=self._build_approach_pose(pt))
                            else:
                                self._set_state('SPIN_SEARCH')

            elif self.state == 'TRACK_AND_APPROACH':
                self._prune_reached_rc_path()
                in_dummy_grace = (now - self.last_avoid_dummy_time) <= self.dummy_lost_grace_sec
                timeout = max(self.lost_timeout_sec, self.dummy_lost_grace_sec) if in_dummy_grace else self.lost_timeout_sec
                if (now - self.last_det_time) > timeout:
                    self.on_streak = 0
                    self.det_window.clear()
                    if self.track_det_count < 3:
                        self.get_logger().warning(
                            f'Brief/false track ({self.track_det_count} frames) -> resuming SEARCH'
                        )
                        self._set_state('SEARCH')
                    elif self.rc_path:
                        self.get_logger().warning('Target lost during tracking -> LOST_RECOVERY (breadcrumb)')
                        self._set_state('LOST_RECOVERY')
                    else:
                        self.get_logger().warning('Target lost during tracking -> SPIN_SEARCH')
                        self._set_state('SPIN_SEARCH')

            elif self.state == 'DOCK_APPROACH':
                if not self.action_in_flight:
                    self._send_action('navigate', goal_pose=self._build_dock_front_pose())

            elif self.state == 'DOCK':
                if not self.action_in_flight:
                    self._send_action('dock')

            self._publish_state()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MissionManagerNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
