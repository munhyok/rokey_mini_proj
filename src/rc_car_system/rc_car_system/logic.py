"""ROS 없이 시험할 수 있는 계산 (좌표 변환, 칼만 필터, 추적 속도)."""

import math

import cv2
import numpy as np

HALF_FOV = 0.35     # 로봇 카메라 시야의 절반 (rad). atan(352 / 970) = 20도
CAMERA_BACK = 0.06  # 로봇 카메라가 로봇 중심보다 뒤에 있는 거리 (m)
PATH_WIDTH = 0.40   # 로봇 중심과 더미 중심의 최소 간격 (m). 로봇 0.19 + 더미 0.12 + 여유 0.09
SPOT_WIDTH = 0.65   # 설 자리와 더미의 최소 간격 (m). Nav2 도착 오차 0.25 를 더함


def pixel_to_map(H, u, v):
    """웹캠 픽셀 → map (x, y). 변환할 수 없는 점이면 None."""
    x, y, w = np.asarray(H, dtype=float) @ (u, v, 1.0)
    if abs(w) < 1e-9:
        return None
    return float(x / w), float(y / w)


def path_blocked(robot, car, dummies, width=PATH_WIDTH, stop=0.6):
    """로봇이 차 앞 stop (m) 까지 곧장 갈 때 더미에 닿는지. 로봇 뒤쪽 더미는 무시."""
    (rx, ry), (cx, cy) = robot, car
    dist = math.hypot(cx - rx, cy - ry)
    if dist < 1e-6:
        return False
    ux, uy = (cx - rx) / dist, (cy - ry) / dist
    end = max(0.0, dist - stop)
    for x, y in dummies:
        along = (x - rx) * ux + (y - ry) * uy
        if along > 0 and math.dist(
                (x, y), (rx + min(along, end) * ux, ry + min(along, end) * uy)) < width:
            return True
    return False


class DummyMemory:
    """로봇이 본 더미의 지도 위치를 기억한다. 화면 밖으로 나가도 남긴다."""

    def __init__(self, confirm=3, forget=10, merge_m=0.3):
        self.confirm = confirm  # 이만큼 봐야 진짜로 인정
        self.forget = forget    # 보여야 할 자리에서 이만큼 연속으로 안 보이면 치워진 것으로 봄
        self.merge_m = merge_m  # 이보다 가까우면 같은 더미
        self.items = []         # [x, y, 본 횟수, 연속으로 못 본 횟수]

    def positions(self):
        return [(i[0], i[1]) for i in self.items if i[2] >= self.confirm]

    def update(self, seen, cam, yaw, car=None):
        """seen: 이번 영상의 더미 (x, y) 목록. cam, yaw: 카메라 위치와 방향. car: RC카 위치. 모두 map."""
        left = list(self.items)
        for x, y in seen:
            near = min(left, key=lambda i: math.dist(i[:2], (x, y)), default=None)
            if near is not None and math.dist(near[:2], (x, y)) < self.merge_m:
                left.remove(near)
                near[0] += 0.3 * (x - near[0])
                near[1] += 0.3 * (y - near[1])
                near[2], near[3] = near[2] + 1, 0
            else:
                self.items.append([x, y, 1, 0])
        for item in left:
            if self._should_be_visible(item, cam, yaw, car):
                item[3] += 1
                if item[3] >= self.forget:
                    self.items.remove(item)

    @staticmethod
    def _should_be_visible(item, cam, yaw, car):
        def polar(p):
            a = math.atan2(p[1] - cam[1], p[0] - cam[0]) - yaw
            return math.dist(p, cam), math.atan2(math.sin(a), math.cos(a))
        dist, angle = polar(item[:2])
        if not 0.9 < dist < 2.2 or abs(angle) > 0.7 * HALF_FOV:
            return False
        if car is not None:
            car_dist, car_angle = polar(car)
            if car_dist < dist and abs(car_angle - angle) < 0.25 / max(car_dist, 0.3):
                return False  # RC카에 가려짐
        return True


class StandoffPlanner:
    """RC카를 들이받지 않도록, 차에서 떨어져 차가 보이는 자리를 지도에서 고른다."""

    def __init__(self, grid, resolution, origin, clearance=0.30):
        """grid: OccupancyGrid 값 (0번 행 = 아래쪽, 0 = 빈 바닥, 100 = 벽, -1 = 모름)."""
        self.res, self.origin = resolution, origin
        self.wall = grid > 50
        free = ((grid >= 0) & (grid <= 50)).astype(np.uint8)
        free = cv2.copyMakeBorder(free, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        room = cv2.distanceTransform(free, cv2.DIST_L2, 5)[1:-1, 1:-1] * resolution
        self.ok = room >= clearance  # 로봇 중심이 있어도 되는 자리
        self.open = room >= 0.15     # 벽에서 떨어진 바닥

    def _at(self, table, x, y, outside):
        col = int(math.floor((x - self.origin[0]) / self.res))
        row = int(math.floor((y - self.origin[1]) / self.res))
        if 0 <= row < table.shape[0] and 0 <= col < table.shape[1]:
            return bool(table[row, col])
        return outside

    def near_wall(self, x, y):
        return not self._at(self.open, x, y, False)

    def _sees(self, x, y, cx, cy):
        steps = max(2, int(math.hypot(cx - x, cy - y) / (self.res / 2)))
        return not any(self._at(self.wall, x + (cx - x) * k / steps, y + (cy - y) * k / steps, True)
                       for k in range(steps))

    def plan(self, robot, car, standoff, dummies=()):
        """차를 바라보는 (x, y, yaw). 로봇에서 가장 가까운 자리. 없으면 None.

        더미와 겹치는 자리는 빼고, 그 자리에서 차까지 더미가 없는 자리를 먼저 고른다.
        """
        (rx, ry), (cx, cy) = robot, car
        for dist in (standoff, standoff * 1.2, standoff * 0.8):
            spots = [(cx + dist * math.cos(a), cy + dist * math.sin(a))
                     for a in np.radians(np.arange(0, 360, 10))]
            spots = [p for p in spots if self._at(self.ok, *p, False) and self._sees(*p, cx, cy)]
            spots = [p for p in spots
                     if all(math.dist(p, d) >= SPOT_WIDTH for d in dummies)]
            spots = [p for p in spots if not path_blocked(p, car, dummies, 0.55)] or spots
            if spots:
                x, y = min(spots, key=lambda p: math.hypot(p[0] - rx, p[1] - ry))
                return x, y, math.atan2(cy - y, cx - x)
        return None


class ImmKalman:
    """정지·직진·좌회전·우회전 모델을 동시에 돌려 측정과 잘 맞는 쪽을 따르는 필터 (IMM)."""

    def __init__(self, turn=0.8, accel_std=0.5, meas_std=0.05, gate=13.8, reset_sec=1.0, stay=0.9):
        self.models = (None, 0.0, turn, -turn)  # 회전 속도 (rad/s). None = 정지
        self.accel_std, self.meas_std = accel_std, meas_std
        self.gate = gate  # 마할라노비스 거리² 한계. 13.8 = 진짜 측정의 99.9%가 통과
        self.reset_sec = reset_sec  # 이 시간 넘게 측정이 없으면 새로 시작
        self.stay = stay  # 0.25초 뒤에도 같은 움직임일 확률
        self.x = self.P = self.t = None
        self.rejected = 0  # 연속으로 버린 측정 수

    @staticmethod
    def _F(w, dt):
        F = np.eye(4)
        if w is None:
            F[2, 2] = F[3, 3] = 0.0
        elif abs(w) < 1e-9:
            F[0, 2] = F[1, 3] = dt
        else:
            s, c = math.sin(w * dt), math.cos(w * dt)
            F[0, 2:] = s / w, -(1 - c) / w
            F[1, 2:] = (1 - c) / w, s / w
            F[2:, 2:] = [[c, -s], [s, c]]
        return F

    def _start(self, z, t, r):
        self.xs = [np.array([*z, 0., 0.]) for _ in self.models]
        self.Ps = [np.diag([r, r, 1., 1.]) for _ in self.models]
        self.mu = np.full(len(self.models), 1 / len(self.models))
        self.x, self.P, self.t, self.rejected = self.xs[0].copy(), self.Ps[0].copy(), t, 0
        return True

    def update(self, px, py, t, meas_std=None):
        """측정을 받아들였으면 True. 순서가 뒤바뀐 측정과 이상값은 False. 3번 연속 벗어나면 새로 시작."""
        z = np.array([px, py], float)
        r = (meas_std or self.meas_std) ** 2
        if self.t is None or t - self.t > self.reset_sec:
            return self._start(z, t, r)
        dt = t - self.t
        if dt <= 0:
            return False
        n = len(self.models)
        stay = self.stay ** (dt / 0.25)
        T = np.full((n, n), (1 - stay) / (n - 1))
        np.fill_diagonal(T, stay)
        c = self.mu @ T
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        out, like, d2 = [], [], []
        for j, w in enumerate(self.models):
            m = self.mu * T[:, j] / c[j]
            x0 = sum(m[i] * self.xs[i] for i in range(n))
            P0 = sum(m[i] * (self.Ps[i] + np.outer(self.xs[i] - x0, self.xs[i] - x0))
                     for i in range(n))
            F = self._F(w, dt)
            x = F @ x0
            if w is None:
                P = F @ P0 @ F.T + np.diag([(0.1 * dt) ** 2] * 2 + [0.01] * 2)
            else:
                P = F @ P0 @ F.T + G @ G.T * self.accel_std ** 2
            S = P[:2, :2] + np.eye(2) * r
            Si = np.linalg.inv(S)
            e = z - x[:2]
            d = float(e @ Si @ e)
            K = P[:, :2] @ Si
            out.append((x + K @ e, P - K @ P[:2, :]))
            d2.append(d)
            like.append(math.exp(-min(d, 500) / 2) / math.sqrt(np.linalg.det(S)))
        if min(d2) > self.gate:
            self.rejected += 1
            return self._start(z, t, r) if self.rejected >= 3 else False
        self.rejected = 0
        self.xs, self.Ps = [o[0] for o in out], [o[1] for o in out]
        mu = c * np.array(like) + 1e-12
        self.mu = mu / mu.sum()
        self.x = sum(m * x for m, x in zip(self.mu, self.xs))
        self.P = sum(m * (P + np.outer(x - self.x, x - self.x))
                     for m, x, P in zip(self.mu, self.xs, self.Ps))
        self.t = t
        return True

    def predict_ahead(self, t, tau=1.5, v_min=0.25, v_max=1.5):
        """측정이 끊긴 뒤 시각 t 의 예상 위치 (필터 상태는 바꾸지 않음). 측정이 없었으면 None.

        차는 곧 멈추거나 방향을 바꾸므로 속도가 시간상수 tau 로 줄어든다고 본다.
        """
        if self.x is None:
            return None
        s = tau * (1 - math.exp(-max(0., t - self.t) / tau))
        if math.hypot(*self.x[2:]) < v_min:
            return float(self.x[0]), float(self.x[1])
        p = np.zeros(2)
        for m, x, w in zip(self.mu, self.xs, self.models):
            v = x[2:] * min(1, v_max / max(1e-6, math.hypot(*x[2:])))
            p += m * (self._F(w, s) @ np.array([*x[:2], *v]))[:2]
        return float(p[0]), float(p[1])


def clamp_to_free(is_free, start, end, step=0.05):
    """start → end 로 가다가 빈 바닥을 벗어나기 직전 위치 (차는 벽을 통과하지 못함)."""
    n = max(1, math.ceil(math.dist(start, end) / step))
    last = start
    for k in range(1, n + 1):
        p = (start[0] + (end[0] - start[0]) * k / n, start[1] + (end[1] - start[1]) * k / n)
        if not is_free(*p):
            break
        last = p
    return last


class ParticleSearch:
    """놓친 RC카가 있을 만한 위치를 점 수백 개로 나타낸다. 벽은 통과하지 못하고, 본 곳의 점은 지운다."""

    def __init__(self, is_free, count=400, seed=None):
        self.is_free = is_free
        self.count = count
        self.rng = np.random.default_rng(seed)
        self.p = None  # [x, y, 방향, 속도, 회전 속도]
        self.t = None

    def start(self, kf):
        """필터의 마지막 추정 주위에 점을 뿌린다."""
        r, n = self.rng, self.count
        pos = r.multivariate_normal(kf.x[:2], kf.P[:2, :2] + np.eye(2) * 0.01, n)
        vel = r.multivariate_normal(kf.x[2:], kf.P[2:, 2:] + np.eye(2) * 0.02, n)
        turn = r.choice([0.0 if w is None else w for w in kf.models], n, p=kf.mu)
        speed = np.hypot(*vel.T)
        speed[speed < 0.15] = 0.0
        self.p = np.c_[pos, np.arctan2(vel[:, 1], vel[:, 0]), np.minimum(speed, 1.5), turn]
        self.t = kf.t

    def step(self, t):
        """시각 t 까지 움직인다. 가끔 멈추거나 방향을 바꾸고, 벽에 닿으면 돌아선다."""
        r = self.rng
        while self.t < t - 1e-6:
            dt = min(0.2, t - self.t)
            self.t += dt
            p, n = self.p, len(self.p)
            change = r.random(n) < dt / 1.5
            k = int(change.sum())
            p[change, 4] = r.choice([0.0, 0.0, 0.8, -0.8], k)
            p[change, 3] = np.where(r.random(k) < 0.33, 0.0, r.uniform(0.2, 0.8, k))
            p[:, 2] += p[:, 4] * dt
            nx = p[:, 0] + p[:, 3] * dt * np.cos(p[:, 2])
            ny = p[:, 1] + p[:, 3] * dt * np.sin(p[:, 2])
            free = np.array([self.is_free(x, y) for x, y in zip(nx, ny)])
            p[free, 0], p[free, 1] = nx[free], ny[free]
            p[~free, 2] += r.uniform(2.0, 4.3, int((~free).sum()))

    def clear(self, cam, yaw, keep=0.3):
        """로봇 카메라가 비추는데 차가 없는 곳의 점을 keep 비율만 남긴다. 벽 뒤는 그대로 둔다."""
        d = self.p[:, :2] - cam
        dist = np.hypot(*d.T)
        angle = np.arctan2(np.sin(np.arctan2(d[:, 1], d[:, 0]) - yaw),
                           np.cos(np.arctan2(d[:, 1], d[:, 0]) - yaw))
        w = np.ones(len(self.p))
        for i in np.flatnonzero((dist > 0.7) & (dist < 2.3) & (np.abs(angle) < 0.85 * HALF_FOV)):
            if clamp_to_free(self.is_free, tuple(cam), tuple(self.p[i, :2]), 0.1) == tuple(
                    self.p[i, :2]):
                w[i] = keep
        if w.min() < 1.0:
            self.p = self.p[self.rng.choice(len(w), self.count, p=w / w.sum())]

    def best(self):
        """점이 가장 많이 모인 곳 (반경 0.5m)."""
        some = self.p[:100, :2]
        near = np.hypot(*(some[:, None] - self.p[None, :, :2]).transpose(2, 0, 1)) < 0.5
        k = int(near.sum(1).argmax())
        return tuple(float(v) for v in self.p[near[k], :2].mean(0))


def size_position(box, size_px_m):
    """bbox 높이로 계산한 RC카의 로봇 기준(base_link) 위치 (x, y). 크기를 믿을 수 없으면 None.

    box: (cx, cy, h, 영상 너비, 영상 높이).  카메라에서의 거리 = size_px_m / h
    """
    cx, cy, h, img_w, img_h = box
    if size_px_m <= 0 or h <= 0 or cy - h / 2 <= 2 or cy + h / 2 >= img_h - 2:
        return None  # 위아래가 잘린 bbox는 크기를 믿지 않음
    z = size_px_m / h
    return z - CAMERA_BACK, z * math.tan(HALF_FOV) * (1 - 2 * cx / img_w)


def follow_command(x, y, vx, vy, box, p):
    """추적 속도 (v, w). 멀면 빠르게, target_distance 에 가까울수록 느리게 가고 돈다.

    x, y, vx, vy: 로봇 기준(base_link) RC카의 현재 예측 위치(Depth)와 바닥 기준 속도.
                  Depth 위치가 없으면 x = None → bbox 크기로 계산한 위치만 사용
    box: (cx, cy, h, 영상 너비, 영상 높이). 믿을 수 있는 bbox가 없으면 None → 회전만
    """
    by_size = size_position(box, p['size_px_m']) if box else None
    if x is None:
        if box is None:
            return 0.0, 0.0
        if by_size is None:  # 거리는 모르지만 방향은 앎: 회전만
            bearing = math.atan(math.tan(HALF_FOV) * (1 - 2 * box[0] / box[3]))
            return 0.0, p['near_turn_ratio'] * p['kw'] * bearing
        x, y = by_size
        vx = vy = 0.0
    dist = math.hypot(x, y)
    if dist < 1e-3:
        return 0.0, 0.0

    # Depth 거리와 크기 거리를 합친다. 크게 다르면 하나가 틀린 것이므로 가까운 쪽을 믿는다.
    used = dist
    if by_size is not None:
        size_dist = math.hypot(*by_size)
        if abs(size_dist - dist) > p['size_mismatch'] * dist:
            used = min(size_dist, dist)
        else:
            used = (1 - p['size_weight']) * dist + p['size_weight'] * size_dist
    err = used - p['target_distance']

    # 회전: 최고 속도로 달리는 거리(v_max / kv)에서 1배, 목표 거리에서 near_turn_ratio 배
    far = max(0.0, min(1.0, err * p['kv'] / p['v_max']))
    turn = p['near_turn_ratio'] + (1 - p['near_turn_ratio']) * far
    w = turn * p['kw'] * math.atan2(y, x) + (x * vy - y * vx) / dist ** 2
    w = max(-turn * p['w_max'], min(turn * p['w_max'], w))

    if box is None:
        return 0.0, w
    cx, cy, h, img_w, img_h = box
    if abs(cx - img_w / 2) > p['roi_ratio'] * img_w / 2:
        return 0.0, w  # ROI 밖: 회전만
    if cy - h / 2 <= 2 or cy + h / 2 >= img_h - 2:
        return 0.0, w  # 위아래가 잘림: 아주 가까움
    if err <= p['distance_tolerance']:
        return 0.0, w  # 허용 범위 안이거나 가까움: 후진 없이 정지
    v = p['kv'] * err + (x * vx + y * vy) / dist
    return max(0.0, min(p['v_max'], v)), w
