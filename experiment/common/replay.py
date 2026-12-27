"""녹화 재생 실험(1, 2)과 분석이 함께 쓰는 함수. ROS 없이 동작한다."""

import csv
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src' / 'mission_manager'))


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with open(path, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f'저장: {path}')


def load_frames(path):
    """detect.py 결과 → [(녹화 시작 기준 초, rc_car 보임)]"""
    frames = [(float(r['t']), r['seen'] == '1') for r in read_csv(path)]
    if not frames:
        raise SystemExit(f'프레임이 없습니다: {path}')
    return frames


def events(frames, tick_hz=10.0):
    """프레임 사이에 노드 타이머(tick)를 끼워 시각 순서로 돌려준다. tick은 seen=None."""
    t0, k = frames[0][0], 0
    for t, seen in frames:
        while t0 + k / tick_hz <= t:
            yield t0 + k / tick_hz, None
            k += 1
        yield t, seen


def mean(values):
    return round(sum(values) / len(values), 3) if values else None


def show(rows):
    cols = list(rows[0])
    print(' | '.join(cols))
    for r in rows:
        print(' | '.join('-' if r[c] is None else str(r[c]) for c in cols))
