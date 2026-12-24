import time
from typing import Optional

from geometry_msgs.msg import PointStamped, Twist, TwistStamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


def extract_depth_meters(msg: Image, norm_x: float, norm_y: float) -> Optional[float]:
    """Read median valid depth (meters) around normalized (norm_x, norm_y) in a depth image."""
    h, w = int(msg.height), int(msg.width)
    if h <= 0 or w <= 0:
        return None

    enc = msg.encoding.lower()
    if enc in ('16uc1', 'mono16'):
        raw = np.frombuffer(msg.data, dtype=np.uint16)
        step_elems = max(int(msg.step) // 2, w)
        if raw.size < h * step_elems:
            return None
        depth = raw[: h * step_elems].reshape((h, step_elems))[:, :w].astype(np.float32) / 1000.0
    elif enc == '32fc1':
        raw = np.frombuffer(msg.data, dtype=np.float32)
        step_elems = max(int(msg.step) // 4, w)
        if raw.size < h * step_elems:
            return None
        depth = raw[: h * step_elems].reshape((h, step_elems))[:, :w]
    else:
        return None

    u = int(np.clip(norm_x * w, 0, w - 1))
    v = int(np.clip(norm_y * h, 0, h - 1))
    patch = depth[max(0, v - 2) : min(h, v + 3), max(0, u - 2) : min(w, u + 3)]
    valid = patch[np.isfinite(patch) & (patch > 0.05) & (patch < 15.0)]
    if valid.size == 0:
        return None
    return float(np.median(valid))


class CarFollower(Node):
    """Subscribes to tracked car offsets (+ optional depth) and publishes cmd_vel."""

    def __init__(self) -> None:
        super().__init__('car_follower')

        self.declare_parameter('target_topic', '/car_tracker/target')
        self.declare_parameter('depth_topic', '/robot4/oakd/stereo/image_raw')
        self.declare_parameter('cmd_vel_topic', '/robot4/cmd_vel')
        self.declare_parameter('use_depth', False)
        self.declare_parameter('use_twist_stamped', True)

        self.declare_parameter('target_distance_m', 0.8)
        self.declare_parameter('target_area', 0.15)
        self.declare_parameter('kp_ang', 0.8)
        self.declare_parameter('max_ang', 0.8)
        self.declare_parameter('ang_deadband', 0.08)

        self.declare_parameter('kp_lin', 0.5)
        self.declare_parameter('kp_lin_area', 1.2)
        self.declare_parameter('max_lin', 0.25)
        self.declare_parameter('lin_deadband', 0.08)

        self.declare_parameter('lost_timeout_sec', 0.6)
        self.declare_parameter('search_on_lost', False)
        self.declare_parameter('search_ang_vel', 0.3)

        target_topic = str(self.get_parameter('target_topic').value)
        depth_topic = str(self.get_parameter('depth_topic').value)
        cmd_vel_topic = str(self.get_parameter('cmd_vel_topic').value)
        self.use_depth = bool(self.get_parameter('use_depth').value)
        self.use_twist_stamped = bool(self.get_parameter('use_twist_stamped').value)

        self.target_distance_m = float(self.get_parameter('target_distance_m').value)
        self.target_area = float(self.get_parameter('target_area').value)
        self.kp_ang = float(self.get_parameter('kp_ang').value)
        self.max_ang = float(self.get_parameter('max_ang').value)
        self.ang_deadband = float(self.get_parameter('ang_deadband').value)

        self.kp_lin = float(self.get_parameter('kp_lin').value)
        self.kp_lin_area = float(self.get_parameter('kp_lin_area').value)
        self.max_lin = float(self.get_parameter('max_lin').value)
        self.lin_deadband = float(self.get_parameter('lin_deadband').value)

        self.lost_timeout_sec = float(self.get_parameter('lost_timeout_sec').value)
        self.search_on_lost = bool(self.get_parameter('search_on_lost').value)
        self.search_ang_vel = float(self.get_parameter('search_ang_vel').value)

        self.last_target: Optional[PointStamped] = None
        self.last_target_time = 0.0
        self.latest_depth_msg: Optional[Image] = None
        self.state = 'INIT'

        self.target_sub = self.create_subscription(
            PointStamped, target_topic, self.target_callback, 10
        )

        if self.use_depth:
            qos = QoSProfile(
                reliability=ReliabilityPolicy.BEST_EFFORT,
                history=HistoryPolicy.KEEP_LAST,
                depth=1,
            )
            self.depth_sub = self.create_subscription(Image, depth_topic, self.depth_callback, qos)

        msg_cls = TwistStamped if self.use_twist_stamped else Twist
        self.cmd_pub = self.create_publisher(msg_cls, cmd_vel_topic, 10)
        self.timer = self.create_timer(0.05, self.control_loop)

        self.get_logger().info(
            f'CarFollower ready | cmd_vel={cmd_vel_topic} | use_depth={self.use_depth}'
        )

    def target_callback(self, msg: PointStamped) -> None:
        self.last_target = msg
        self.last_target_time = time.monotonic()

    def depth_callback(self, msg: Image) -> None:
        self.latest_depth_msg = msg

    def _set_state(self, new_state: str) -> None:
        if self.state != new_state:
            self.state = new_state
            self.get_logger().info(f'State -> {new_state}')

    def _publish_cmd(self, linear_x: float, angular_z: float) -> None:
        if self.use_twist_stamped:
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = 'base_link'
            msg.twist.linear.x = float(linear_x)
            msg.twist.angular.z = float(angular_z)
            self.cmd_pub.publish(msg)
        else:
            msg = Twist()
            msg.linear.x = float(linear_x)
            msg.angular.z = float(angular_z)
            self.cmd_pub.publish(msg)

    def control_loop(self) -> None:
        now = time.monotonic()
        if self.last_target is None or (now - self.last_target_time) > self.lost_timeout_sec:
            self._set_state('LOST')
            ang = self.search_ang_vel if self.search_on_lost else 0.0
            self._publish_cmd(0.0, ang)
            return

        err_x = self.last_target.point.x
        norm_y = self.last_target.point.y
        area_ratio = self.last_target.point.z

        # Angular control: positive err_x (target on right) -> negative angular.z (turn right)
        if abs(err_x) < self.ang_deadband:
            ang_vel = 0.0
        else:
            ang_vel = float(np.clip(-self.kp_ang * err_x, -self.max_ang, self.max_ang))

        # Linear control: Depth distance when enabled, else bbox area fallback
        lin_vel = 0.0
        if self.use_depth and self.latest_depth_msg is not None:
            norm_u = 0.5 * (err_x + 1.0)
            dist_m = extract_depth_meters(self.latest_depth_msg, norm_u, norm_y)
            if dist_m is not None:
                err_dist = dist_m - self.target_distance_m
                if abs(err_dist) >= self.lin_deadband:
                    lin_vel = float(np.clip(self.kp_lin * err_dist, -self.max_lin, self.max_lin))
        else:
            err_area = self.target_area - area_ratio
            if abs(err_area) >= 0.02:
                lin_vel = float(np.clip(self.kp_lin_area * err_area, -self.max_lin, self.max_lin))

        if lin_vel == 0.0 and ang_vel == 0.0:
            self._set_state('TARGET_REACHED')
        else:
            self._set_state('TRACKING')

        self._publish_cmd(lin_vel, ang_vel)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CarFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._publish_cmd(0.0, 0.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
