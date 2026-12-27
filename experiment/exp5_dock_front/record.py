"""실험 5 기록: 로봇을 직접 움직인다. stage1 = 언도킹 자세, stage2 = 도크 앞 거리 x yaw 오차."""

import argparse
from itertools import product
import math
from pathlib import Path
import sys
import time

from geometry_msgs.msg import PoseStamped
from irobot_create_msgs.action import Dock, Undock
from irobot_create_msgs.msg import DockStatus
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from tf2_ros import Buffer, TransformException, TransformListener

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'common'))
from analyze import angle_diff, dock_pose, front_pose  # noqa: E402
from live import make_plan, run_plan, start  # noqa: E402

SUCCEEDED = 4  # action_msgs/GoalStatus.STATUS_SUCCEEDED


def wait(future, timeout):
    end = time.monotonic() + timeout
    while not future.done() and time.monotonic() < end:
        time.sleep(0.02)
    return future.done()


class Robot(Node):
    def __init__(self, args):
        # TransformListener는 /tf 를 쓰므로 로봇 네임스페이스로 돌려 줌
        super().__init__('experiment_dock', cli_args=[
            '--ros-args', '-r', f'/tf:={args.tf_ns}/tf', '-r', f'/tf_static:={args.tf_ns}/tf_static'])
        self.nav = ActionClient(self, NavigateToPose, f'{args.nav_ns}/navigate_to_pose')
        self.dock_client = ActionClient(self, Dock, f'{args.ns}/dock')
        self.undock_client = ActionClient(self, Undock, f'{args.ns}/undock')
        self.status = []  # (초, dock_visible, is_docked)
        self.create_subscription(DockStatus, f'{args.ns}/dock_status', self.on_status,
                                 qos_profile_sensor_data)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)

    def on_status(self, msg):
        self.status.append((time.monotonic(), msg.dock_visible, msg.is_docked))

    def is_docked(self):
        end = time.monotonic() + 5.0
        while time.monotonic() < end:
            if self.status and time.monotonic() - self.status[-1][0] < 2.0:
                return self.status[-1][2]
            time.sleep(0.05)
        raise SystemExit('dock_status를 받지 못했습니다. --ns를 확인하세요')

    def visible_ratio(self, sec=2.0):
        begin = time.monotonic()
        time.sleep(sec)
        seen = [v for t, v, _ in self.status if t >= begin]
        return round(sum(seen) / len(seen), 3) if seen else ''

    def pose(self):
        """map 기준 (x, y, yaw)"""
        end = time.monotonic() + 5.0
        while True:
            try:
                tf = self.buffer.lookup_transform('map', 'base_link', Time()).transform
                q = tf.rotation
                yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
                return tf.translation.x, tf.translation.y, yaw
            except TransformException as e:
                if time.monotonic() > end:
                    raise SystemExit(f'map → base_link TF가 없습니다. --tf-ns와 AMCL을 확인하세요: {e}')
                time.sleep(0.1)

    def act(self, client, goal, timeout):
        """액션을 끝까지 기다린다. 시간 초과나 Ctrl+C면 취소한다. 성공하면 결과, 아니면 None."""
        if not client.wait_for_server(timeout_sec=10.0):
            raise SystemExit('액션 서버가 없습니다. Nav2와 네임스페이스를 확인하세요')
        sent = client.send_goal_async(goal)
        finished = False
        try:
            if not wait(sent, 10.0):
                return None
            if not sent.result().accepted:
                finished = True
                return None
            result = sent.result().get_result_async()
            finished = wait(result, timeout)
            if not finished:
                return None
            response = result.result()
            return response.result if response.status == SUCCEEDED else None
        finally:
            if not finished and wait(sent, 5.0) and sent.result().accepted:
                wait(sent.result().cancel_goal_async(), 5.0)

    def dock(self):
        result = self.act(self.dock_client, Dock.Goal(), 90.0)
        return result is not None and result.is_docked

    def undock(self):
        result = self.act(self.undock_client, Undock.Goal(), 60.0)
        return result is not None and not result.is_docked

    def go(self, x, y, yaw):
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = x, y
        goal.pose.pose.orientation.z = math.sin(yaw / 2)
        goal.pose.pose.orientation.w = math.cos(yaw / 2)
        return self.act(self.nav, goal, 120.0) is not None


def stage1(robot, _):
    if not robot.is_docked() and not robot.dock():
        print('도킹하지 못했습니다. 로봇을 도크에 올려 주세요')
        return None
    dx, dy, dyaw = robot.pose()
    if not robot.undock():
        print('언도킹하지 못했습니다')
        return None
    time.sleep(2.0)
    x, y, yaw = robot.pose()
    return {'dock_x': round(dx, 4), 'dock_y': round(dy, 4), 'dock_yaw': round(dyaw, 4),
            'x': round(x, 4), 'y': round(y, 4), 'yaw': round(yaw, 4)}


def stage2(robot, dock, cond):
    if robot.is_docked() and not robot.undock():
        print('언도킹하지 못했습니다')
        return None
    goal = front_pose(dock, cond['distance'], cond['yaw_err_deg'])
    begin = time.monotonic()
    nav_ok = robot.go(*goal)
    row = {'nav_ok': int(nav_ok), 'nav_sec': round(time.monotonic() - begin, 2),
           'real_distance': '', 'real_yaw_err_deg': '', 'visible': '', 'docked': 0, 'dock_sec': ''}
    if not nav_ok:
        return row
    x, y, yaw = robot.pose()
    row['real_distance'] = round(math.hypot(dock[0] - x, dock[1] - y), 3)
    row['real_yaw_err_deg'] = round(math.degrees(angle_diff(yaw, dock[2])), 1)
    row['visible'] = robot.visible_ratio()
    begin = time.monotonic()
    row['docked'] = int(robot.dock())
    row['dock_sec'] = round(time.monotonic() - begin, 2)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('stage1', 'stage2'))
    p.add_argument('--ns', default='/robot4', help='dock, undock, dock_status')
    p.add_argument('--nav-ns', default='/robot4', help='navigate_to_pose (없으면 "")')
    p.add_argument('--tf-ns', default='/robot4', help='tf, tf_static (없으면 "")')
    p.add_argument('--distances', type=float, nargs='+', default=[0.3, 0.5, 0.7])
    p.add_argument('--yaw-errs', type=float, nargs='+', default=[-10.0, 0.0, 10.0])
    p.add_argument('--reps', type=int, default=10)
    p.add_argument('--out', default=None)
    args = p.parse_args()
    out = HERE / (args.out or f'{args.stage}.csv')
    if args.stage == 'stage1':
        plan = [{'trial': i + 1} for i in range(args.reps)]
        robot = start(lambda: Robot(args))
        run_plan(out, plan, lambda cond: stage1(robot, cond))
    else:
        dock = dock_pose(HERE / 'stage1.csv')
        plan = make_plan([{'distance': d, 'yaw_err_deg': e}
                          for d, e in product(args.distances, args.yaw_errs)], args.reps)
        robot = start(lambda: Robot(args))
        run_plan(out, plan, lambda cond: stage2(robot, dock, cond))


if __name__ == '__main__':
    main()
