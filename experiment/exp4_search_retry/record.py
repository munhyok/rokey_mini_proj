"""실험 4 기록: 통합 시험 30회의 탐색 시도, 회전 시간, 임무 시간을 잰다."""

from pathlib import Path
import random
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'common'))

RUNS = 30


def parse_attempts(events):
    """SEARCH 지시 하나를 탐색 1회로 센다. CANCEL로 끝나면 발견."""
    attempts, found, spins = 0, 0, []
    searching, spin_start = False, None
    for t, kind, data in events:
        if kind == 'nav':
            if searching and spin_start is None and data == 'SUCCEEDED':
                spin_start = t  # 이동 성공 = 회전 시작
            continue
        if searching and data != 'STOP':  # STOP은 성공도 실패도 아니므로 제외
            attempts += 1
            if data == 'CANCEL':
                found += 1
                if spin_start is not None:
                    spins.append(t - spin_start)
        searching, spin_start = data == 'SEARCH', None
    return attempts, found, spins


def main():
    from live import Watch, run_plan, start
    watch = start(Watch)
    rng = random.Random(0)
    cells = [f'{r}{c}' for r in 'ABC' for c in '123']
    plan = [{'run': i + 1, 'robot_cell': rng.choice(cells), 'car_cell': rng.choice(cells)}
            for i in range(RUNS)]

    def trial(_):
        i = len(watch.events)
        answer = input('임무가 끝나면 입력: y = 성공, n = 실패, r = 다시: ').strip()
        end = time.monotonic()
        events = watch.events[i:]
        begin = next((t for t, kind, data in events if data == 'SEARCH'), None)
        if answer not in ('y', 'n') or begin is None:
            print('SEARCH 상태를 받지 못했거나 다시 하기를 골랐습니다')
            return None
        attempts, found, spins = parse_attempts(events)
        return {'success': int(answer == 'y'), 'sec': f'{end - begin:.2f}',
                'attempts': attempts, 'found': found,
                'spin_sec': ';'.join(f'{s:.2f}' for s in spins)}

    print('구역은 맵을 3x3으로 나눈 것입니다 (A1~C3). 배치를 마치고 Enter를 누른 뒤 임무를 시작하세요')
    run_plan(HERE / 'trials.csv', plan, trial)


if __name__ == '__main__':
    main()
