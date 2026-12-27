"""실험 2: robot_confirm_frames x target_lost_timeout_sec 4x4 조합으로 녹화를 재생한다."""

import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'common'))
from replay import events, load_frames, mean, read_csv, show, write_csv  # noqa: E402
from mission_manager.mission_fsm import (  # noqa: E402
    CANCEL, CANCELED, LOST_RECOVERY, MissionFsm, SUCCEEDED, TRACK_AND_APPROACH)

CONFIRM = (1, 2, 3, 5)
LOST_SEC = (0.3, 0.5, 0.8, 1.2)


def parse_hidden(text):
    """'3.2-4.2;10-11' → 차가 실제로 안 보인 구간. 'all'은 RC카가 없는 녹화."""
    if text.strip() == 'all':
        return [(-math.inf, math.inf)]
    return [tuple(float(v) for v in part.split('-')) for part in text.split(';') if part.strip()]


def replay(frames, hidden, confirm, lost_sec):
    f = MissionFsm(webcam_confirm_frames=1, robot_confirm_frames=confirm,
                   target_lost_timeout_sec=lost_sec,
                   lost_recovery_timeout_sec=math.inf, mission_timeout_sec=math.inf)
    prev = frames[0][0]
    # 360° 회전 탐색 중인 상태에서 시작
    f.on_dock_status(False, prev)
    f.on_webcam_point(0.0, 0.0)
    f.on_target_point(0.0, 0.0)
    f.on_webcam(True, prev)
    f.on_nav_result(SUCCEEDED, prev)

    false_lock = needless = 0
    visible_sec, delays = 0.0, []
    begun, tracked, found = set(), set(), set()  # 소실 구간: 시작됨 / 추적 중 시작됨 / LOST로 잡음
    for t, seen in events(frames):
        is_hidden = any(a <= t <= b for a, b in hidden)
        tracking, last_seen = f.state == TRACK_AND_APPROACH, f.last_robot_seen
        for h in hidden:
            if h[0] <= t and h not in begun:
                begun.add(h)
                if tracking:
                    tracked.add(h)
        if tracking and not is_hidden:
            visible_sec += t - prev
        prev = t
        if seen is None:
            f.tick(t)
        else:
            f.on_robot(seen, t)
        if f.state == CANCEL:
            false_lock += is_hidden
            f.on_nav_result(CANCELED, t)
        elif tracking and f.state == LOST_RECOVERY:
            # 마지막으로 본 뒤 실제 소실 구간과 겹치면 옳은 판정
            h = next((h for h in hidden if h[0] <= t and h[1] >= last_seen), None)
            if h is None:
                needless += 1
            elif h not in found:
                found.add(h)
                if h[0] > -math.inf:
                    delays.append(t - h[0])
    missed = sum(h[1] - h[0] > lost_sec + 0.1 for h in tracked - found)
    return {'false_lock': false_lock, 'needless': needless, 'visible_sec': visible_sec,
            'delays': delays, 'missed': missed}


def summarize(trials, confirm, lost_sec):
    rs = [replay(frames, hidden, confirm, lost_sec) for frames, hidden in trials]
    minutes = sum(r['visible_sec'] for r in rs) / 60
    needless = sum(r['needless'] for r in rs)
    return {
        '오고정': sum(r['false_lock'] for r in rs), '불필요LOST': needless,
        '불필요LOST/분': round(needless / minutes, 3) if minutes else None,
        '소실지연(s)': mean([d for r in rs for d in r['delays']]),
        '놓친소실': sum(r['missed'] for r in rs),
    }


def main():
    groups = {}
    for r in read_csv(HERE / 'trials.csv'):
        trial = (load_frames(HERE / 'data' / f"{r['name']}.csv"), parse_hidden(r['hidden']))
        groups.setdefault((r['speed'], r['occlusion']), []).append(trial)
    if not groups:
        raise SystemExit('trials.csv에 녹화 목록을 적으세요')

    grid = [(n, sec) for n in CONFIRM for sec in LOST_SEC]
    write_csv(HERE / 'results.csv', [
        {'N': n, '소실시간': sec, '속도': speed, '가림': occ, **summarize(trials, n, sec)}
        for n, sec in grid for (speed, occ), trials in sorted(groups.items())])
    everything = [t for trials in groups.values() for t in trials]
    total = [{'N': n, '소실시간': sec, **summarize(everything, n, sec)} for n, sec in grid]
    show(total)

    ok = [r for r in total if r['오고정'] == 0 and r['불필요LOST/분'] is not None]
    if not ok:
        print('\n판정: 오고정이 0회인 조합이 없습니다')
        return
    best = min(ok, key=lambda r: (r['불필요LOST/분'], r['소실지연(s)'] or 0))
    print(f"\n판정: robot_confirm_frames={best['N']}, target_lost_timeout_sec={best['소실시간']}")
    if best['소실시간'] != 0.5:
        print('D의 안전 정지(0.5초)와 다르므로 D와 합의한 뒤 바꾸세요')


if __name__ == '__main__':
    main()
