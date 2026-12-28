"""Offline simulator node for testing the entire solo mission without a physical TurtleBot4."""

import math
from typing import Optional

from geometry_msgs.msg import PoseStamped, TwistStamped
import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from vision_msgs.msg import (
    Detection2D,
    Detection2DArray,
    Detection3D,
    Detection3DArray,
    ObjectHypothesisWithPose,
)


def _normalize_angle(a: float) -> float:
    while a > math.pi:
        a -= 2.0 * math.pi
    while a < -math.pi:
        a += 2.0 * math.pi
    return a


class SimEnvironmentNode(Node):
    """Simulates TurtleBot4 kinematics, Dock/Undock, Nav2, fixed webcam, and OAK-D 3D detections."""

    def __init__(self) -> None:
        super().__init__('sim_environment_node')

        self.declare_parameter('robot_namespace', '/robot4')
        self.declare_parameter('rc_car_x', -2.5)
        self.declare_parameter('rc_car_y', 2.8)
        self.declare_parameter('rc_car_visible_on_webcam', True)
        self.declare_parameter('fov_rad', math.radians(70.0))

        ns = str(self.get_parameter('robot_namespace').value).strip().rstrip('/')
        if ns and not ns.startswith('/'):
            ns = '/' + ns

        self.robot_x = 0.0
        self.robot_y = 0.0
        self.robot_yaw = 0.0
        self.is_docked = True
        self.nav_target: Optional[tuple[float, float]] = None

        self.pub_webcam = self.create_publisher(Detection2DArray, '/webcam/detections', 10)
        self.pub_amr_2d = self.create_publisher(Detection2DArray, '/rc_car/detection_2d', 10)
        self.pub_amr_3d = self.create_publisher(Detection3DArray, '/rc_car/detection_3d', 10)
        self.pub_nav_status = self.create_publisher(String, '/sim/nav_status', 10)
        self.pub_dock_status = self.create_publisher(String, '/sim/dock_status', 10)

        self.create_subscription(TwistStamped, f'{ns}/cmd_vel_nav', self._on_cmd_vel, 10)
        self.create_subscription(String, '/sim/dock_cmd', self._on_dock_cmd, 10)
        self.create_subscription(PoseStamped, '/sim/nav_goal', self._on_nav_goal, 10)

        self.dt = 0.05
        self.create_timer(self.dt, self._on_step)
        self.get_logger().info('sim_environment_node ready (virtual TurtleBot4 + RC car)')

    def _on_cmd_vel(self, msg: TwistStamped) -> None:
        if self.is_docked or self.nav_target is not None:
            return
        v = float(msg.twist.linear.x)
        w = float(msg.twist.angular.z)
        self.robot_yaw = _normalize_angle(self.robot_yaw + w * self.dt)
        self.robot_x += v * math.cos(self.robot_yaw) * self.dt
        self.robot_y += v * math.sin(self.robot_yaw) * self.dt

    def _on_dock_cmd(self, msg: String) -> None:
        cmd = msg.data.strip().upper()
        out = String()
        if cmd == 'UNDOCK':
            self.is_docked = False
            out.data = 'UNDOCK_OK'
        elif cmd == 'DOCK':
            self.is_docked = True
            self.robot_x = 0.0
            self.robot_y = 0.0
            self.robot_yaw = 0.0
            out.data = 'DOCK_OK'
        self.pub_dock_status.publish(out)

    def _on_nav_goal(self, msg: PoseStamped) -> None:
        self.nav_target = (float(msg.pose.position.x), float(msg.pose.position.y))

    def _on_step(self) -> None:
        now = self.get_clock().now().to_msg()

        # 1. Simulate Nav2 transit toward nav_target
        if self.nav_target is not None:
            tx, ty = self.nav_target
            dx, dy = tx - self.robot_x, ty - self.robot_y
            dist = math.hypot(dx, dy)
            if dist < 0.15:
                self.robot_x, self.robot_y = tx, ty
                self.nav_target = None
                s = String()
                s.data = 'NAV_OK'
                self.pub_nav_status.publish(s)
            else:
                step = min(dist, 1.5 * self.dt)
                self.robot_x += (dx / dist) * step
                self.robot_y += (dy / dist) * step
                self.robot_yaw = math.atan2(dy, dx)

        # 2. Publish fixed webcam detections
        wc_arr = Detection2DArray()
        wc_arr.header.stamp = now
        wc_arr.header.frame_id = 'webcam_frame'
        if bool(self.get_parameter('rc_car_visible_on_webcam').value):
            d = Detection2D()
            d.header = wc_arr.header
            d.bbox.center.position.x = 320.0
            d.bbox.center.position.y = 240.0
            d.bbox.size_x = 60.0
            d.bbox.size_y = 40.0
            h = ObjectHypothesisWithPose()
            h.hypothesis.class_id = 'rc_car'
            h.hypothesis.score = 0.92
            d.results.append(h)
            wc_arr.detections.append(d)
        self.pub_webcam.publish(wc_arr)

        # 3. Publish OAK-D 2D & 3D detections if virtual RC car is inside robot FOV
        car_x = float(self.get_parameter('rc_car_x').value)
        car_y = float(self.get_parameter('rc_car_y').value)
        dx = car_x - self.robot_x
        dy = car_y - self.robot_y
        dist = math.hypot(dx, dy)
        bearing = _normalize_angle(math.atan2(dy, dx) - self.robot_yaw)
        half_fov = 0.5 * float(self.get_parameter('fov_rad').value)

        arr_2d = Detection2DArray()
        arr_2d.header.stamp = now
        arr_2d.header.frame_id = 'oakd_rgb_camera_optical_frame'

        if not self.is_docked and abs(bearing) <= half_fov and 0.2 <= dist <= 5.0:
            # Camera optical frame: +Z forward, +X right
            cam_z = dist * math.cos(bearing)
            cam_x = -dist * math.sin(bearing)

            d2 = Detection2D()
            d2.header = arr_2d.header
            d2.id = '1'
            d2.bbox.center.position.x = 320.0 + (cam_x / max(0.2, cam_z)) * 500.0
            d2.bbox.center.position.y = 240.0
            d2.bbox.size_x = 80.0
            d2.bbox.size_y = 60.0
            h2 = ObjectHypothesisWithPose()
            h2.hypothesis.class_id = 'rc_car'
            h2.hypothesis.score = 0.90
            d2.results.append(h2)
            arr_2d.detections.append(d2)

            arr_3d = Detection3DArray()
            arr_3d.header = arr_2d.header
            d3 = Detection3D()
            d3.header = arr_2d.header
            d3.id = '1'
            d3.bbox.center.position.x = cam_x
            d3.bbox.center.position.y = 0.0
            d3.bbox.center.position.z = cam_z
            d3.bbox.center.orientation.w = 1.0
            h3 = ObjectHypothesisWithPose()
            h3.hypothesis.class_id = 'rc_car'
            h3.hypothesis.score = 0.90
            d3.results.append(h3)
            arr_3d.detections.append(d3)
            self.pub_amr_3d.publish(arr_3d)

        self.pub_amr_2d.publish(arr_2d)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = SimEnvironmentNode()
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
