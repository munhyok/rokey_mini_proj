import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from rc_car_system.logic import (
    clamp_to_free, DummyMemory, follow_command, ImmKalman, ParticleSearch, path_blocked,
    pixel_to_map, StandoffPlanner)

P = {'target_distance': 1.0, 'distance_tolerance': 0.1, 'size_px_m': 0.0,
     'size_weight': 0.15, 'size_mismatch': 0.35, 'near_turn_ratio': 0.6,
     'v_max': 0.15, 'w_max': 0.6, 'kv': 0.5, 'kw': 1.0, 'roi_ratio': 0.3}


def box(cx=320, cy=240, h=80):
    return cx, cy, h, 640, 480


def test_pixel_to_map():
    assert pixel_to_map([[0.01, 0, -1], [0, -0.01, 2], [0, 0, 1]], 300, 100) == \
        pytest.approx((2.0, 1.0))
    assert pixel_to_map([[1, 0, 0], [0, 1, 0], [0, 0, 0]], 1, 1) is None


def test_kalman_velocity_outlier_and_reset():
    kf = ImmKalman()
    for i in range(30):
        assert kf.update(0.2 * i * 0.1, 1.0, i * 0.1)
    assert kf.x[2] == pytest.approx(0.2, abs=0.03)
    assert not kf.update(5.0, 5.0, 3.0)   # 급변 → 버림
    assert not kf.update(0.5, 1.0, 1.0)   # 과거 시각 → 버림
    assert kf.update(5.0, 5.0, 4.5)       # 오래 끊기면 새로 시작
    assert kf.x[0] == pytest.approx(5.0)


def test_follow_forward_only_when_far_and_centered():
    v, w = follow_command(2.0, 0.0, 0, 0, box(), P)
    assert v == pytest.approx(0.15) and w == 0.0
    assert follow_command(2.0, 0.0, 0, 0, box(cx=600), P)[0] == 0.0   # ROI 밖
    assert follow_command(2.0, 0.0, 0, 0, box(cy=460), P)[0] == 0.0   # 잘린 bbox
    assert follow_command(2.0, 0.0, 0, 0, None, P)[0] == 0.0          # bbox 없음


def test_follow_turns_toward_car():
    assert follow_command(2.0, 0.5, 0, 0, box(), P)[1] > 0
    assert follow_command(2.0, -0.5, 0, 0, box(), P)[1] < 0


def test_follow_never_reverses_or_exceeds_limits():
    for x in np.linspace(-2, 3, 11):
        for y in np.linspace(-2, 2, 9):
            for vx in (-1.0, 0.0, 1.0):
                v, w = follow_command(x, y, vx, 0.5, box(), P)
                assert 0.0 <= v <= P['v_max']
                assert abs(w) <= P['w_max']
                assert math.isfinite(w)
    assert follow_command(0.6, 0.0, 0, 0, box(), P)[0] == 0.0


def test_bundled_calibration_matches_current_map():
    """패키지에 든 테이프 보정이 7점과 맞고, 모두 지금 지도의 빈 바닥 위인지 확인."""
    from rc_car_system.map_webcam_sync_node import FreeSpace
    pkg = Path(__file__).parents[1]
    calib = json.loads((pkg / 'config/webcam_homography.json').read_text())
    is_free = FreeSpace(pkg.parents[1] / 'maps/map.yaml', margin=0.0)
    assert len(calib['points']) == 7
    for p in calib['points']:
        x, y = pixel_to_map(calib['H'], *p['pixel'])
        assert (x, y) == pytest.approx(tuple(p['map']), abs=0.01)
        assert is_free(x, y)


def test_standoff_keeps_distance_and_same_side_of_wall():
    grid = np.zeros((100, 100), dtype=np.int8)  # 5m x 5m
    grid[:, 50] = 100                           # x = 2.5 에 세로 벽
    planner = StandoffPlanner(grid, 0.05, (0.0, 0.0))
    # 로봇은 왼쪽, 차는 벽 바로 오른쪽: 벽 너머가 아니라 차와 같은 쪽에 서야 함
    x, y, yaw = planner.plan((1.0, 2.5), (3.0, 2.5), 1.0)
    assert x > 2.5 + 0.3
    assert math.dist((x, y), (3.0, 2.5)) == pytest.approx(1.0)
    assert math.atan2(2.5 - y, 3.0 - x) == pytest.approx(yaw)
    # 설 자리가 없으면 None
    assert StandoffPlanner(np.full((100, 100), -1, np.int8), 0.05, (0, 0)).plan(
        (1, 1), (2, 2), 1.0) is None


def test_standoff_on_real_map():
    """테이프 7점 어디에 차가 있어도 설 자리가 있는지 실제 지도로 확인."""
    import cv2
    pkg = Path(__file__).parents[1]
    img = np.flipud(cv2.imread(str(pkg.parents[1] / 'maps/map.pgm'), cv2.IMREAD_GRAYSCALE))
    grid = np.where(img > 250, 0, np.where(img < 90, 100, -1)).astype(np.int8)
    planner = StandoffPlanner(grid, 0.05, (-6.862, -9.168))
    for p in json.loads((pkg / 'config/webcam_homography.json').read_text())['points']:
        spot = planner.plan((0.0, 0.0), p['map'], 1.0)
        assert spot is not None and math.dist(spot[:2], p['map']) >= 0.79


def test_configured_distance_stops_near_60cm():
    """params.yaml 값으로 다가가면 0.6 ~ 0.66 m 에서 멈추고 더 가까워지지 않는지 확인."""
    cfg = yaml.safe_load((Path(__file__).parents[1] / 'config/params.yaml').read_text())
    p = {**P, **{k: v for k, v in cfg['amr_controller_node']['ros__parameters'].items() if k in P}}
    dist = 1.5
    for _ in range(2000):
        v, _w = follow_command(dist, 0.0, 0.0, 0.0, (352, 400, 67.5 / (dist + 0.06), 704, 704), p)
        dist -= v * 0.05
    assert v == 0.0 and 0.6 <= dist <= 0.66


def tb4():
    cfg = yaml.safe_load((Path(__file__).parents[1] / 'config/params.yaml').read_text())
    return {k: cfg['amr_controller_node']['ros__parameters'][k] for k in P}


def car_box(dist, cx=352, scale=1.0):
    return cx, 400, scale * 67.5 / (dist + 0.06), 704, 704


def test_follow_fast_when_far_slow_when_near():
    p = tb4()
    v = [follow_command(d, 0.0, 0, 0, car_box(d), p)[0] for d in (2.5, 1.2, 1.0, 0.8, 0.7, 0.6)]
    assert v == pytest.approx([0.26, 0.26, 0.20, 0.10, 0.05, 0.0], abs=0.005)
    turn = [follow_command(d, 0.2 * d, 0, 0, car_box(d), p)[1] for d in (2.0, 0.9, 0.6)]
    assert turn[0] > turn[1] > turn[2] > 0


def test_follow_combines_depth_and_size():
    p = tb4()
    v0 = follow_command(0.9, 0.0, 0, 0, car_box(0.9), p)[0]
    assert follow_command(0.9, 0.0, 0, 0, car_box(0.9, scale=1.1), p)[0] < v0   # 크게 보임 → 더 느리게
    assert follow_command(0.9, 0.0, 0, 0, car_box(0.9, scale=0.9), p)[0] > v0
    # Depth 가 뒤쪽 벽을 잼: 크기는 0.6m → 정지
    assert follow_command(2.0, 0.0, 0, 0, car_box(0.6), p)[0] == 0.0
    # 크기가 잘못 작게 나옴: Depth 0.6m → 정지
    assert follow_command(0.6, 0.0, 0, 0, car_box(2.0), p)[0] == 0.0


def test_follow_by_size_when_depth_is_missing():
    p = tb4()
    v, w = follow_command(None, None, 0, 0, car_box(1.5), p)
    assert v == pytest.approx(0.26) and w == pytest.approx(0.0)
    assert follow_command(None, None, 0, 0, car_box(1.5, cx=600), p)[1] < 0      # 오른쪽 → 우회전
    assert follow_command(None, None, 0, 0, car_box(0.6), p)[0] == 0.0
    assert follow_command(None, None, 0, 0, None, p) == (0.0, 0.0)
    v, w = follow_command(None, None, 0, 0, (600, 690, 90, 704, 704), p)  # 잘린 bbox: 회전만
    assert v == 0.0 and w < 0


def test_prediction_follows_velocity_and_is_bounded():
    kf = ImmKalman()
    assert kf.predict_ahead(0.0) is None
    for k in range(40):
        kf.update(0.5 * k * 0.1, 0.0, k * 0.1)  # +x 로 0.5 m/s
    x0, t0 = kf.x[0], kf.t
    x1, y1 = kf.predict_ahead(t0 + 1.0)
    assert 0.25 < x1 - x0 < 0.5 and abs(y1) < 0.02   # 앞으로 가되 등속보다 짧게
    assert kf.predict_ahead(t0 + 60.0)[0] - x0 < 0.5 * 1.5 * 1.1  # 오래 지나도 v*tau 이내
    assert kf.t == t0 and kf.x[0] == x0               # 예측이 필터를 바꾸지 않음


def test_prediction_of_parked_car_stays():
    kf = ImmKalman()
    for k in range(40):
        kf.update(1.0, 2.0, k * 0.1)
    assert kf.predict_ahead(9.0) == pytest.approx((1.0, 2.0), abs=0.01)


def test_prediction_stops_at_wall():
    x, y = clamp_to_free(lambda px, py: px < 1.0, (0.0, 0.0), (2.0, 0.0))
    assert 0.9 <= x < 1.0 and y == 0.0


def test_filter_follows_turning_car():
    """원을 도는 차의 2초 뒤 위치. 직선으로 예측하면 약 0.9m 틀린다."""
    kf, r, w = ImmKalman(), 1.0, 0.8

    def at(t):
        return r * math.cos(w * t), r * math.sin(w * t)
    for k in range(40):
        kf.update(*at(k * 0.1), k * 0.1)
    assert int(np.argmax(kf.mu)) == 2                       # 좌회전 모델이 우세
    assert math.dist(kf.predict_ahead(4.4), at(4.4)) < 0.15


def test_filter_gate_adapts_and_recovers():
    kf = ImmKalman()
    for k in range(20):
        kf.update(0.0, 0.0, k * 0.1)
    assert not kf.update(0.5, 0.0, 2.0)                      # 자주 잴 때는 0.5m 도 이상값
    assert abs(kf.x[0]) < 0.01
    assert not kf.update(0.5, 0.0, 2.1)
    assert kf.update(0.5, 0.0, 2.2) and kf.x[0] == pytest.approx(0.5)   # 3번 연속이면 진짜


def test_dummy_memory():
    m = DummyMemory()
    for _ in range(3):
        assert m.positions() == []
        m.update([(1.5, 0.0)], (0, 0), 0.0)
    assert m.positions() == [(1.5, 0.0)]
    for _ in range(50):
        m.update([], (0, 0), 1.5)                            # 다른 곳을 봄 → 기억 유지
    for _ in range(50):
        m.update([], (0, 0), 0.0, car=(1.0, 0.0))            # 차에 가려짐 → 기억 유지
    assert len(m.positions()) == 1
    for _ in range(10):
        m.update([], (0, 0), 0.0)                            # 있어야 할 자리에 없음 → 치워짐
    assert m.positions() == []


def test_path_and_spot_avoid_dummy():
    assert path_blocked((0, 0), (3, 0), [(1.5, 0.2)])
    assert not path_blocked((0, 0), (3, 0), [(1.5, 0.6)])
    assert not path_blocked((0, 0), (3, 0), [(-0.3, 0.0)])   # 뒤쪽
    assert not path_blocked((0, 0), (3, 0), [(3.0, 0.3)])    # 차 옆: 0.6m 앞에서 멈추므로 안 닿음
    planner = StandoffPlanner(np.zeros((120, 120), np.int8), 0.05, (0.0, 0.0))
    x, y, _ = planner.plan((1.0, 3.0), (3.5, 3.0), 1.0, [(2.3, 3.0)])
    assert math.dist((x, y), (2.3, 3.0)) >= 0.6
    assert not path_blocked((x, y), (3.5, 3.0), [(2.3, 3.0)])


def test_particles_stay_inside_and_leave_seen_area():
    kf = ImmKalman()
    for k in range(20):
        kf.update(1.0, 0.0, k * 0.1)
    p = ParticleSearch(lambda x, y: 0 < x < 3 and -2 < y < 2, seed=0)
    p.start(kf)
    p.step(5.0)
    assert ((p.p[:, 0] > -0.5) & (p.p[:, 0] < 3) & (np.abs(p.p[:, 1]) < 2)).all()
    cam, target = np.array([0.1, 0.0]), p.best()
    yaw = math.atan2(target[1] - cam[1], target[0] - cam[0])
    before = (np.hypot(*(p.p[:, :2] - target).T) < 0.3).mean()
    for _ in range(3):
        p.clear(cam, yaw)
    assert (np.hypot(*(p.p[:, :2] - target).T) < 0.3).mean() < before


def test_lens_correction(tmp_path):
    """휘어진 화면의 보정점으로도 가장자리 좌표가 맞는지, 렌즈 값이 없으면 그대로인지."""
    import cv2
    from rc_car_system.calibrate_lens import solve
    from rc_car_system.util import load_homography
    K = np.array([[900., 0, 640], [0, 900, 360], [0, 0, 1]])
    dist = np.array([-0.25, 0.08, 0, 0])
    rvec, tvec = np.array([2.2, 0.0, 0.0]), np.array([0.0, 0.3, 3.0])

    def shoot(points):
        pts = np.array([(x, y, 0) for x, y in points], float)
        return cv2.projectPoints(pts, rvec, tvec, K, dist)[0].reshape(-1, 2)
    tape = [(-0.8, -0.6), (0.8, -0.6), (-0.8, 0.6), (0.8, 0.6), (0, 0), (0.4, 0.3)]
    H, _ = cv2.findHomography(shoot(tape), np.array(tape))
    h_file, lens = tmp_path / 'h.json', tmp_path / 'lens.json'
    h_file.write_text(json.dumps({'H': H.tolist(), 'points': [
        {'pixel': p.tolist(), 'map': m} for p, m in zip(shoot(tape), tape)]}))
    assert load_homography(h_file, lens)[1] is None

    # 체커보드 사진에서 렌즈 값을 되찾음
    grid = np.array([(x * 0.03, y * 0.03, 0) for y in range(6) for x in range(9)])
    rng = np.random.default_rng(0)
    shots = [cv2.projectPoints(grid, rng.uniform(-0.6, 0.6, 3),
                               np.array([rng.uniform(-.3, .1), rng.uniform(-.2, .05), 0.6]),
                               K, dist)[0].astype(np.float32) for _ in range(15)]
    error, K2, d2 = solve(shots, (9, 6))
    assert error < 0.1
    lens.write_text(json.dumps({'K': K2.tolist(), 'dist': d2.ravel().tolist()}))

    edge = (1.5, 1.0)
    pixel = shoot([edge])[0]
    H2, undistort = load_homography(h_file, lens)
    fixed = math.dist(pixel_to_map(H2, *undistort([pixel])[0]), edge)
    assert fixed < 0.02 < math.dist(pixel_to_map(H, *pixel), edge)
