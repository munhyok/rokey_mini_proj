"""실험 3 기록: LOST_RECOVERY 진입 → 재포착(CANCEL)까지 걸린 시간을 잰다."""

from itertools import product
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'common'))

OCCLUSION_SEC = (1, 3, 5)
DIRECTIONS = ('front', 'side')
REPS = 20


def next_state(watch, i, timeout, want=None):
    """events[i] 이후 (want인) 상태를 기다린다. (시각, 상태, 다음 위치) 또는 None."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        while i < len(watch.events):
            t, kind, data = watch.events[i]
            i += 1
            if kind == 'state' and want in (None, data):
                return t, data, i
        time.sleep(0.01)
    return None


def measure(watch, lost_wait=20.0, recovery_wait=60.0):
    lost = next_state(watch, len(watch.events), lost_wait, 'LOST_RECOVERY')
    if lost is None:
        return {'lost': 0, 'reacquired': 0, 'sec': ''}
    print('소실. 재포착을 기다립니다...')
    after = next_state(watch, lost[2], recovery_wait)
    if after is None:
        print('mission_manager가 응답하지 않습니다')
        return None
    return {'lost': 1, 'reacquired': int(after[1] == 'CANCEL'), 'sec': f'{after[0] - lost[0]:.3f}'}


def main():
    from live import Watch, make_plan, run_plan, start
    watch = start(Watch)
    plan = make_plan([{'occlusion_sec': o, 'direction': d}
                      for o, d in product(OCCLUSION_SEC, DIRECTIONS)], REPS)
    print('로봇이 추적 중일 때 Enter를 누르고 바로 조건대로 RC카를 가리세요')
    run_plan(HERE / 'trials.csv', plan, lambda cond: measure(watch))


if __name__ == '__main__':
    main()
