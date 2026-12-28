"""Unit tests for MissionStateMachine, compute_follow_cmd, and StepSearchController."""

from amr_mission.follow_controller import StepSearchController, compute_follow_cmd
from amr_mission.state_machine import MissionConfig, MissionState, MissionStateMachine


def test_full_happy_path_lifecycle():
    fsm = MissionStateMachine(MissionConfig(webcam_trigger_frames=5, amr_confirm_frames=3))
    assert fsm.state == MissionState.WAIT_WEBCAM

    # 4 detections + 1 miss resets streak
    for _ in range(4):
        assert fsm.on_webcam_detection(True) == MissionState.WAIT_WEBCAM
    assert fsm.on_webcam_detection(False) == MissionState.WAIT_WEBCAM

    # 5 consecutive detections -> UNDOCK
    for _ in range(4):
        assert fsm.on_webcam_detection(True) == MissionState.WAIT_WEBCAM
    assert fsm.on_webcam_detection(True) == MissionState.UNDOCK

    assert fsm.on_undock_result(True) == MissionState.NAV_TO_GOAL
    assert fsm.on_nav_result(True) == MissionState.SEARCH

    # 3 consecutive AMR detections -> FOLLOW
    assert fsm.on_amr_detection(True, 10.0) == MissionState.SEARCH
    assert fsm.on_amr_detection(True, 10.1) == MissionState.SEARCH
    assert fsm.on_amr_detection(True, 10.2) == MissionState.FOLLOW

    # Stop request -> RETURN_AND_DOCK -> WAIT_WEBCAM after dock
    assert fsm.request_stop() == MissionState.RETURN_AND_DOCK
    assert fsm.on_dock_result(True) == MissionState.WAIT_WEBCAM


def test_search_failure_limit_returns_to_dock():
    fsm = MissionStateMachine(MissionConfig(max_search_failures=3))
    fsm.state = MissionState.SEARCH
    assert fsm.on_search_cycle_failed() == MissionState.SEARCH
    assert fsm.on_search_cycle_failed() == MissionState.SEARCH
    assert fsm.on_search_cycle_failed() == MissionState.RETURN_AND_DOCK


def test_follow_controller_no_reverse_and_centering():
    # Too close (0.4m < 0.8m): must NOT reverse (linear_x == 0.0)
    vx, wz = compute_follow_cmd(target_x_m=0.0, target_z_m=0.4)
    assert vx == 0.0
    assert wz == 0.0

    # Far & to the right (+X): move forward and turn right (negative wz)
    vx, wz = compute_follow_cmd(target_x_m=0.4, target_z_m=2.0)
    assert vx > 0.0
    assert wz < 0.0


def test_step_search_controller_observe_rotate_cycle():
    ctrl = StepSearchController(step_angle_deg=30.0, spin_speed_rad_s=1.0, observe_sec=0.1, max_steps=2)
    # Initially OBSERVE -> 0.0 angular velocity
    w, failed = ctrl.step(0.05)
    assert w == 0.0 and not failed
    # Crosses observe_sec -> transitions to ROTATE on next step
    ctrl.step(0.06)
    w, failed = ctrl.step(0.05)
    assert w < 0.0 and not failed
