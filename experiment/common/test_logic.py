"""ROS와 로봇 없이 계산 로직만 확인: python3 common/test_logic.py"""

import importlib.util
import math
from pathlib import Path
import threading
import time

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    spec = importlib.util.spec_from_file_location(path.replace('/', '_'), ROOT / f'{path}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def frames(*parts, fps=10):
    """(초, 보임) 구간들을 프레임으로 펼침"""
    seen = [s for sec, s in parts for _ in range(round(sec * fps))]
    return [(i / fps, s) for i, s in enumerate(seen)]


def test_exp1():
    m = load('exp1_webcam_dispatch/analyze')
    blips = frames((2, False), (0.3, True), (2, False), (0.3, True), (2, False))
    assert m.false_dispatches(blips, 3) == 2
    assert m.false_dispatches(blips, 5) == 0
    assert abs(m.dispatch_delay(frames((1, False), (2, True)), 5, 1.0) - 0.4) < 1e-6
    assert m.dispatch_delay(frames((3, False)), 5, 1.0) is None
    wrong, delay = m.rearm(frames((1, True), (0.3, False), (1, True), (2, False)), 3, 2.3)
    assert wrong == 1 and abs(delay - 0.2) < 1e-6


def test_exp2():
    m = load('exp2_robot_lock/analyze')
    assert m.parse_hidden('3.2-4.2;10-11') == [(3.2, 4.2), (10.0, 11.0)] and m.parse_hidden('') == []
    video = frames((2, True), (1, False), (2, True))
    real = m.replay(video, [(2.0, 2.95)], 3, 0.5)
    assert real['needless'] == 0 and real['missed'] == 0 and 0.35 < real['delays'][0] < 0.65
    assert m.replay(video, [], 3, 0.5)['needless'] == 1
    assert m.replay(video, [], 3, 1.2)['needless'] == 0
    dummy = frames((1, False), (0.2, True), (1, False))
    assert m.replay(dummy, m.parse_hidden('all'), 2, 0.5)['false_lock'] == 1
    assert m.replay(dummy, m.parse_hidden('all'), 3, 0.5)['false_lock'] == 0
    # 가려졌는데 더미를 계속 rc_car로 보면 소실을 놓친 것
    assert m.replay(frames((5, True)), [(2.0, 4.0)], 3, 0.5)['missed'] == 1


def test_exp3():
    m = load('exp3_lost_recovery/analyze')
    curve = m.kaplan_meier([(1, True), (2, False), (3, True), (4, True)])
    assert [round(p, 4) for _, p in curve] == [0.25, 0.625, 1.0]
    assert m.time_for(curve, 0.9) == 4 and m.probability_at(curve, 3.5) == curve[1][1]
    assert m.time_for(m.kaplan_meier([(1, True), (30, False)]), 0.9) is None

    r = load('exp3_lost_recovery/record')
    watch = type('Watch', (), {'events': [(0, 'state', 'LOST_RECOVERY')]})()  # 이전 상태는 무시해야 함

    def feed():
        for t, state in ((5.0, 'LOST_RECOVERY'), (7.5, 'CANCEL')):
            time.sleep(0.05)
            watch.events.append((t, 'state', state))
    threading.Thread(target=feed).start()
    assert r.measure(watch) == {'lost': 1, 'reacquired': 1, 'sec': '2.500'}
    assert r.measure(watch, lost_wait=0.05)['lost'] == 0


def test_exp4():
    m = load('exp4_search_retry/analyze')
    assert [m.required_tries(q) for q in (0, 0.5, 0.7, 0.95, 1)] == [None, 5, 3, 1, 1]
    r = load('exp4_search_retry/record')
    log = [(0, 'state', 'SEARCH'), (5, 'nav', 'FAILED'), (5, 'state', 'SEARCH'),
           (9, 'nav', 'SUCCEEDED'), (12, 'state', 'CANCEL'), (12, 'nav', 'CANCELED'),
           (12, 'state', 'TRACK_AND_APPROACH'), (20, 'state', 'SEARCH'), (21, 'state', 'STOP')]
    assert r.parse_attempts(log) == (2, 1, [3])


def test_exp5():
    m = load('exp5_dock_front/analyze')
    x, y, yaw = m.front_pose((-0.5, 0.0, math.pi), 0.5, 10)  # 도크가 -x 쪽
    assert abs(x) < 1e-9 and abs(y) < 1e-9
    assert abs(math.degrees(m.angle_diff(yaw, math.pi)) - 10) < 1e-6
    pose = m.mean_pose([{'x': 0, 'y': 0, 'yaw': 3.1}, {'x': 0, 'y': 0, 'yaw': -3.1}])
    assert abs(m.angle_diff(pose[2], math.pi)) < 1e-6

    def row(d, e, ok):
        return {'distance': d, 'yaw_err_deg': e, 'docked': ok, 'nav_ok': '1', 'visible': '1',
                'dock_sec': '9', 'real_distance': d, 'real_yaw_err_deg': e}
    rows = [row('0.3', '0', '0'), row('0.3', '10', '0'), row('0.5', '0', '1'), row('0.5', '10', '1'),
            row('0.7', '0', '1'), row('0.7', '10', '0')]
    assert m.choose(rows) == '0.5'


if __name__ == '__main__':
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            test()
            print(name, 'OK')
