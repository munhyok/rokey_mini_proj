from mission_manager.mission_fsm import (
    CANCEL, CANCELED, DOCK, FAILED, LOST_RECOVERY, MissionFsm, SEARCH, STOP,
    SUCCEEDED, TRACK_AND_APPROACH, UNDOCK, WAIT_WEBCAM)


def started(docked=False):
    f = MissionFsm()
    f.on_webcam_point(1.0, 2.0)
    f.on_dock_status(docked, 0.0)
    for i in range(5):
        f.on_webcam(True, 0.1 * i)
    return f


def test_webcam_needs_5_consecutive_frames():
    f = MissionFsm()
    f.on_dock_status(False, 0.0)
    f.on_webcam_point(1.0, 2.0)
    for _ in range(4):
        f.on_webcam(True, 0.0)
    f.on_webcam(False, 0.0)
    for _ in range(4):
        f.on_webcam(True, 0.0)
    assert f.state == WAIT_WEBCAM
    f.on_webcam(True, 0.0)
    assert f.state == SEARCH and f.goal == (1.0, 2.0, 0.0)


def test_undock_then_search_and_retry_limit():
    f = started(docked=True)
    assert f.state == UNDOCK
    f.on_nav_result(FAILED, 1.0)
    assert f.state == UNDOCK and f.state_dirty
    f.on_nav_result(SUCCEEDED, 1.0)
    assert f.state == SEARCH
    g = started(docked=True)
    g.on_nav_result(FAILED, 1.0)
    g.on_nav_result(FAILED, 1.0)
    assert g.state == STOP


def test_search_spin_found_cancel_track():
    f = started()
    for _ in range(3):
        f.on_robot(True, 1.0)  # 이동 중 검출은 순서도대로 무시
    assert f.state == SEARCH
    f.on_nav_result(SUCCEEDED, 1.0)
    for _ in range(3):
        f.on_robot(True, 2.0)
    assert f.state == CANCEL
    f.on_nav_result(CANCELED, 2.1)
    assert f.state == TRACK_AND_APPROACH


def test_three_failures_go_dock_then_rearm():
    f = started()
    f.on_nav_result(FAILED, 1.0)  # 이동 실패
    f.on_nav_result(SUCCEEDED, 2.0)
    f.on_nav_result(SUCCEEDED, 3.0)  # 한 바퀴 못 찾음
    assert f.state == SEARCH and f.fail_count == 2
    f.on_nav_result(FAILED, 4.0)
    assert f.state == DOCK and f.goal[:2] == (0.0, 0.0)
    f.on_nav_result(FAILED, 5.0)
    f.on_nav_result(SUCCEEDED, 6.0)
    assert f.rearm
    for _ in range(4):
        f.on_webcam(False, 7.0)
    assert f.state == DOCK
    f.on_webcam(False, 7.0)
    assert f.state == WAIT_WEBCAM


def test_dock_fails_three_times_stop():
    f = started()
    for _ in range(3):
        f.on_nav_result(FAILED, 1.0)
    for _ in range(3):
        f.on_nav_result(FAILED, 2.0)
    assert f.state == STOP and f.rearm


def tracking():
    f = started()
    f.on_nav_result(SUCCEEDED, 1.0)
    for _ in range(3):
        f.on_robot(True, 2.0)
    f.on_nav_result(CANCELED, 2.0)
    return f


def test_lost_recovery_reacquire_and_timeout():
    f = tracking()
    f.on_target_point(3.0, 4.0)
    f.tick(2.4)
    assert f.state == TRACK_AND_APPROACH
    f.tick(2.6)
    assert f.state == LOST_RECOVERY and f.goal == (3.0, 4.0, 0.0)
    for _ in range(3):
        f.on_robot(True, 3.0)
    assert f.state == CANCEL
    g = tracking()
    g.on_target_point(3.0, 4.0)
    g.tick(2.6)
    g.tick(12.7)
    assert g.state == SEARCH and g.fail_count == 1


def test_stop_timeout_and_restart():
    f = tracking()
    assert not MissionFsm().restart()
    f.stop()
    assert f.state == STOP
    assert f.restart() and f.state == WAIT_WEBCAM
    g = tracking()
    g.last_robot_seen = 1000.0
    g.tick(181.0)
    assert g.state == STOP and g.rearm


def test_webcam_stale_resets_count():
    f = MissionFsm()
    f.on_dock_status(False, 0.0)
    f.on_webcam_point(1.0, 2.0)
    for _ in range(4):
        f.on_webcam(True, 0.0)
    f.tick(1.5)
    f.on_webcam(True, 1.5)
    assert f.state == WAIT_WEBCAM
