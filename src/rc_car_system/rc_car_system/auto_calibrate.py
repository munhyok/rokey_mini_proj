"""바닥의 주황 테이프(ㄱ자) 모서리를 자동으로 찾아 웹캠 보정을 다시 만든다.

실행 (로봇 연결 필요 없음. pc.launch.py 는 먼저 꺼야 카메라가 열린다)
  ros2 run rc_car_system auto_calibrate --camera 2
  ros2 run rc_car_system auto_calibrate --camera 2 --dry-run   # 저장하지 않고 결과만 보기

카메라가 조금 움직였을 때 쓴다. 지금 보정으로 테이프가 있을 자리를 예상하고 그 근처에서
모서리를 찾는다. 결과가 믿을 만할 때만 저장하고, 아니면 이유를 알리고 그대로 둔다.
많이 움직였으면 calibrate_homography --new 로 직접 찍는다.
"""

import argparse
import itertools
import json
from pathlib import Path
import shutil

import cv2
import numpy as np

from rc_car_system.calibrate_homography import apply_homography, point_errors, save
from rc_car_system.util import BUNDLED_CALIB, USER_CALIB

SIZE = (1280, 720)
MIN_POINTS = 6       # 7점 중 이만큼은 찾아야 함 (차나 사람이 1점을 가려도 됨)
MAX_ERROR_M = 0.03   # 그 점을 빼고 계산해도 이 오차 안이어야 저장


def _coverage(mask, a, b, inside):
    """선분 a-b 를 inside 쪽으로 2px 들인 자리에 테이프가 채워진 비율."""
    n = np.array([-(b - a)[1], (b - a)[0]]) / np.linalg.norm(b - a)
    if (inside - a) @ n < 0:
        n = -n
    p = (np.linspace(a, b, 30)[3:-3] + 2 * n).round().astype(int)
    h, w = mask.shape
    p[:, 0] = p[:, 0].clip(0, w - 1)
    p[:, 1] = p[:, 1].clip(0, h - 1)
    return (mask[p[:, 1], p[:, 0]] > 0).mean()


def _outer_edge(points, corner, end, other):
    """모서리에서 뻗은 테이프의 바깥쪽 변에 맞춘 직선. (한 점, 방향)."""
    length = np.linalg.norm(end - corner)
    d = (end - corner) / length
    n = np.array([-d[1], d[0]])
    if (other - corner) @ n > 0:
        n = -n  # 반대쪽 끝에서 멀어지는 방향 = 바깥
    along, out = (points - corner) @ d, (points - corner) @ n
    outermost = {}
    for k in np.flatnonzero((along > 0.12 * length) & (along < 0.88 * length)
                            & (np.abs(out) < 10)):
        b = int(along[k])
        if b not in outermost or out[k] > out[outermost[b]]:
            outermost[b] = k
    if len(outermost) < 5:
        return None
    edge = points[list(outermost.values())].astype(np.float32)
    vx, vy, x, y = cv2.fitLine(edge, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    return np.array([x, y]), np.array([vx, vy])


def find_corners(frame):
    """화면에 있는 모든 ㄱ자 주황 테이프의 바깥 모서리 픽셀."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (3, 3), 0), cv2.COLOR_BGR2HSV)
    # 바닥은 푸른색이라 채도가 낮아도 구분됨. 기준을 높이면 멀리 있는 얇은 테이프를 놓침
    mask = cv2.inRange(hsv, (3, 45, 80), (22, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    corners = []
    for contour in contours:
        if not 80 < cv2.contourArea(contour) < 6000:
            continue
        points = contour.reshape(-1, 2).astype(float)
        hull = cv2.convexHull(contour).reshape(-1, 2).astype(float)
        # ㄱ자의 양 끝과 모서리 = 윤곽을 감싸는 가장 큰 삼각형의 세 꼭짓점
        a, b, c = (hull[list(t)] for t in zip(*itertools.combinations(range(len(hull)), 3)))
        area = np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
        k = area.argmax()
        tri = [a[k], b[k], c[k]]
        # 모서리 맞은편 변만 비어 있음
        cover = [_coverage(mask, tri[m - 2], tri[m - 1], tri[m]) for m in range(3)]
        m = int(np.argmin(cover))
        rough, e1, e2 = tri[m], tri[m - 2], tri[m - 1]
        if min(np.linalg.norm(e1 - rough), np.linalg.norm(e2 - rough)) < 8:
            continue
        lines = _outer_edge(points, rough, e1, e2), _outer_edge(points, rough, e2, e1)
        if None in lines:
            continue
        (p, d), (q, e) = lines
        cross = d[0] * e[1] - d[1] * e[0]
        if abs(cross) < 0.3:
            continue
        r = q - p
        corner = p + d * (r[0] * e[1] - r[1] * e[0]) / cross
        if np.linalg.norm(corner - rough) < 12:
            corners.append(corner)
    return np.array(corners).reshape(-1, 2)


def match(corners, guess, radius):
    """예상 위치마다 가장 가까운 모서리. 못 찾은 점은 None."""
    out = []
    for g in guess:
        d = np.linalg.norm(corners - g, axis=1) if len(corners) else np.array([np.inf])
        out.append(tuple(float(v) for v in corners[d.argmin()]) if d.min() < radius else None)
    return out


def solve(frame, maps, guesses, radius=60):
    """(찾은 픽셀 목록, None) 또는 (목록, 실패 이유). 예상 위치 후보를 차례로 시도한다."""
    corners = find_corners(frame)
    found, reason = [None] * len(maps), '테이프를 찾지 못함'
    for guess in guesses:
        found = match(corners, guess, radius)
        used = [k for k, p in enumerate(found) if p is not None]
        if len(used) < MIN_POINTS or len({found[k] for k in used}) < len(used):
            reason = f'테이프 {len(maps)}점 중 {len(used)}점만 찾음 (최소 {MIN_POINTS}점)'
            continue
        _, _, loo = point_errors([found[k] for k in used], [maps[k] for k in used])
        worst = max(np.inf if e is None else e for e in loo)
        if worst <= MAX_ERROR_M:
            return found, None
        reason = f'점들이 서로 맞지 않음 (오차 {worst * 100:.1f}cm, 허용 {MAX_ERROR_M * 100:.0f}cm)'
    return found, reason


def grab(camera):
    """카메라에서 여러 장을 찍어 중앙값으로 잡음을 줄인다."""
    cap = cv2.VideoCapture(camera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1])
    frames = []
    for k in range(40):  # 앞부분은 노출이 안정될 때까지 버림
        ok, frame = cap.read()
        if ok and k >= 25:
            frames.append(frame)
    cap.release()
    if not frames:
        raise SystemExit(f'카메라 {camera}번 영상을 못 받았습니다. pc.launch.py 를 껐는지, '
                         '카메라 번호가 맞는지 확인하세요.')
    return np.median(frames, axis=0).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--camera', type=int, default=2)
    parser.add_argument('--image', help='카메라 대신 쓸 사진')
    parser.add_argument('--out', type=Path, default=USER_CALIB)
    parser.add_argument('--dry-run', action='store_true', help='저장하지 않음')
    args = parser.parse_args()

    frame = cv2.imread(args.image) if args.image else grab(args.camera)
    if frame is None:
        raise SystemExit(f'사진을 못 읽었습니다: {args.image}')
    if (frame.shape[1], frame.shape[0]) != SIZE:
        raise SystemExit(f'영상이 {SIZE[0]}x{SIZE[1]} 이 아닙니다: {frame.shape[1]}x{frame.shape[0]}')

    # 테이프의 지도 좌표는 패키지 파일이 기준, 예상 픽셀은 지금 쓰는 보정에서 계산
    bundled = json.loads(BUNDLED_CALIB.read_text())
    maps = [tuple(p['map']) for p in bundled['points']]
    calibs = [bundled]
    if args.out.is_file():
        calibs.insert(0, json.loads(args.out.read_text()))
    calibs = [c for c in calibs if c.get('H')]
    guesses = [apply_homography(np.linalg.inv(c['H']), maps) for c in calibs]

    found, reason = solve(frame, maps, guesses)
    view = frame.copy()
    for k, (g, p) in enumerate(zip(guesses[0], found)):
        cv2.drawMarker(view, tuple(int(v) for v in g), (0, 0, 255), cv2.MARKER_CROSS, 16, 1)
        if p:
            c = tuple(round(v) for v in p)
            cv2.drawMarker(view, c, (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
            cv2.putText(view, f'P{k + 1}', (c[0] + 8, c[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    picture = args.out.with_suffix('.jpg')
    picture.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(picture), view)
    print(f'확인용 사진: {picture} (초록 = 찾은 모서리, 빨강 = 이전 보정의 예상 위치)')
    missing = [f'P{k + 1}' for k, p in enumerate(found) if p is None]
    if missing:
        print('못 찾은 점:', ', '.join(missing))
    if reason:
        raise SystemExit(f'실패: {reason}. 보정을 바꾸지 않았습니다.\n'
                         '테이프가 가려졌는지 보고, 카메라가 많이 움직였으면 '
                         'calibrate_homography --new 로 직접 찍으세요.')

    pixels = [p for p in found if p]
    used_maps = [m for p, m in zip(found, maps) if p]
    before = np.linalg.norm(apply_homography(calibs[0]['H'], pixels) - used_maps, axis=1).max()
    if args.dry_run:
        _, fit, loo = point_errors(pixels, used_maps)
    else:
        if args.out.is_file():
            shutil.copy(args.out, args.out.with_suffix('.json.bak'))
        _, fit, loo = save(args.out, SIZE, pixels, used_maps)
    names = [f'P{k + 1}' for k, p in enumerate(found) if p]
    for name, p, m, e in zip(names, pixels, used_maps, loo):
        print(f'{name}: 픽셀 ({p[0]:.0f}, {p[1]:.0f}) -> 지도 ({m[0]:.2f}, {m[1]:.2f})  '
              f'오차 {e * 100:.1f}cm')
    print(f'테이프 최대 오차: 이전 보정 {before * 100:.1f}cm → 새 보정 {max(fit) * 100:.1f}cm')
    print('저장하지 않음 (--dry-run)' if args.dry_run else
          f'저장: {args.out}\npc.launch.py 를 다시 켜면 적용됩니다.')


if __name__ == '__main__':
    main()
