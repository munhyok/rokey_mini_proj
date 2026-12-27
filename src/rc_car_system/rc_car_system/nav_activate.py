"""위치 추정과 Nav2가 켜지다 멈췄을 때 끝까지 활성화한다. 로봇은 움직이지 않는다.

디스커버리 서버를 쓰면 시작할 때 응답이 유실되어 lifecycle_manager 가 영원히 기다리는 일이 있다.
이 명령은 잠시 지켜보다가, 진행이 없으면 남은 노드를 차례로 활성화한다.

  ros2 run rc_car_system nav_activate map   # 지도와 위치 추정만
  ros2 run rc_car_system nav_activate       # Nav2 까지 전부
"""

import sys
import time

from lifecycle_msgs.msg import Transition
from lifecycle_msgs.srv import ChangeState, GetState
import rclpy
from rclpy.node import Node

NODES = ['map_server', 'amcl', 'controller_server', 'smoother_server', 'planner_server',
         'route_server', 'behavior_server', 'velocity_smoother', 'collision_monitor',
         'bt_navigator', 'waypoint_follower', 'docking_server']
STEP = {'unconfigured': Transition.TRANSITION_CONFIGURE, 'inactive': Transition.TRANSITION_ACTIVATE}


class NavActivate(Node):
    def __init__(self):
        super().__init__('nav_activate')
        self.nodes = NODES[:2] if 'map' in sys.argv[1:] else NODES
        self.declare_parameter('robot_ns', '/robot4')
        ns = self.get_parameter('robot_ns').value
        self.state_clients = {n: self.create_client(GetState, f'{ns}/{n}/get_state') for n in self.nodes}
        self.change_clients = {
            n: self.create_client(ChangeState, f'{ns}/{n}/change_state') for n in self.nodes}

    def call(self, client, request, timeout):
        """응답이 없으면 None (서버에는 전달됐을 수 있으니 상태를 다시 확인할 것)."""
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        return future.result() if future.done() else None

    def state(self, name):
        for _ in range(3):
            if self.state_clients[name].wait_for_service(2.0):
                r = self.call(self.state_clients[name], GetState.Request(), 2.0)
                if r is not None:
                    return r.current_state.label
        return '응답 없음'

    def states(self):
        return {n: self.state(n) for n in self.nodes}

    def raise_node(self, name):
        for _ in range(6):
            state = self.state(name)
            if state == 'active':
                return True
            if state in STEP:
                print(f'  {name}: {state} → 다음 단계', flush=True)
                request = ChangeState.Request()
                request.transition.id = STEP[state]
                self.call(self.change_clients[name], request, 10.0)
            else:
                time.sleep(1.0)  # configuring / activating 중
        return self.state(name) == 'active'


def main():
    rclpy.init()
    node = NavActivate()
    before = node.states()
    while any(s != 'active' for s in before.values()):
        time.sleep(6.0)  # 스스로 켜지는 중이면 방해하지 않고 기다림
        after = node.states()
        if after == before:
            break
        before = after
    ok = True
    for name, state in before.items():
        if state != 'active' and not node.raise_node(name):
            print(f'실패: {name} = {node.state(name)}')
            ok = False
            break
    if ok:
        print('모두 active: 준비 완료')
    else:
        print('launch 가 켜져 있는지, RViz 에서 초기 위치를 지정했는지 확인한 뒤 다시 실행하세요.')
    node.destroy_node()
    rclpy.shutdown()
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
