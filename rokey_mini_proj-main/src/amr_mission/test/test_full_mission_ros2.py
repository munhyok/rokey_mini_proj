"""End-to-end ROS 2 integration test running MissionManager + AmrController + SimEnvironment."""

import time

import rclpy
from rclpy.executors import MultiThreadedExecutor
from std_msgs.msg import String
from std_srvs.srv import Trigger

from amr_mission.amr_controller_node import AmrControllerNode
from amr_mission.mission_manager_node import MissionManagerNode
from amr_mission.sim_environment_node import SimEnvironmentNode


def test_end_to_end_ros2_mission_sim():
    rclpy.init()
    sim = SimEnvironmentNode()
    mgr = MissionManagerNode()
    ctrl = AmrControllerNode(sim_mode=True)

    states_seen = []
    helper = rclpy.create_node('test_e2e_helper')
    helper.create_subscription(String, '/mission/state', lambda m: states_seen.append(m.data), 20)
    stop_client = helper.create_client(Trigger, '/mission/stop')

    executor = MultiThreadedExecutor()
    for n in (sim, mgr, ctrl, helper):
        executor.add_node(n)

    try:
        # Spin until the robot completes WAIT_WEBCAM -> UNDOCK -> NAV_TO_GOAL -> SEARCH -> FOLLOW
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline and 'FOLLOW' not in states_seen:
            executor.spin_once(timeout_sec=0.05)

        assert 'UNDOCK' in states_seen
        assert 'NAV_TO_GOAL' in states_seen
        assert 'SEARCH' in states_seen
        assert 'FOLLOW' in states_seen

        # Request stop via service -> RETURN_AND_DOCK -> WAIT_WEBCAM
        assert stop_client.wait_for_service(timeout_sec=2.0)
        fut = stop_client.call_async(Trigger.Request())
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            executor.spin_once(timeout_sec=0.05)
            if fut.done() and 'RETURN_AND_DOCK' in states_seen and states_seen[-1] == 'WAIT_WEBCAM':
                break

        assert 'RETURN_AND_DOCK' in states_seen
        assert states_seen[-1] == 'WAIT_WEBCAM'
    finally:
        for n in (helper, ctrl, mgr, sim):
            executor.remove_node(n)
            n.destroy_node()
        rclpy.shutdown()
