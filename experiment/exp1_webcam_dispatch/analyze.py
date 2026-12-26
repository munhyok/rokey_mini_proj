"""실험 1: webcam_confirm_frames = webcam_absent_frames = N 을 바꿔 가며 녹화를 재생한다."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'common'))
from replay import events, load_frames, mean, read_csv, show, write_csv  # noqa: E402
from mission_manager.mission_fsm import MissionFsm, SEARCH, WAIT_WEBCAM  # noqa: E402

LEVELS = (1, 2, 3, 5, 7, 10)
MAX_FALSE_PER_HOUR = 1.0  # [임의] 초기 목표


def make_fsm(n):
    f = MissionFsm(webcam_confirm_frames=n, webcam_absent_frames=n)
    f.on_dock_status(False, 0.0)
    f.on_webcam_point(0.0, 0.0)
    return f


def step(f, t, seen):
    if seen is None:
        f.tick(t)
    else:
        f.on_webcam(seen, t)


def false_dispatches(frames, n):
    """RC카가 없는 녹화에서 출동한 횟수. 출동하면 재대기를 거쳐야 다시 셈."""
    f, count = make_fsm(n), 0
    for t, seen in events(frames):
        step(f, t, seen)
        if f.state == SEARCH:
            count += 1
            f.stop()
    return count


def dispatch_delay(frames, n, event):
    """RC카 등장(event) → 출동까지 걸린 초. 출동하지 않으면 None."""
    f = make_fsm(n)
    for t, seen in events([x for x in frames if x[0] >= event]):
        step(f, t, seen)
        if f.state == SEARCH:
            return t - event
    return None


def rearm(frames, n, event):
    """(차가 보이는데 재대기한 횟수, 퇴장(event) → 재대기까지 걸린 초 또는 None)"""
    f, wrong = make_fsm(n), 0
    f.stop()
    for t, seen in events(frames):
        step(f, t, seen)
        if f.state == WAIT_WEBCAM:
            if t >= event:
                return wrong, t - event
            wrong += 1
            f.stop()
    return wrong, None


def summarize(trials, n):
    """trials: [(kind, frames, event)]"""
    empty = [fr for kind, fr, _ in trials if kind == 'no_car']
    hours = sum(fr[-1][0] - fr[0][0] for fr in empty) / 3600
    false = sum(false_dispatches(fr, n) for fr in empty)
    delays = [dispatch_delay(fr, n, ev) for kind, fr, ev in trials if kind == 'enter']
    exits = [rearm(fr, n, ev) for kind, fr, ev in trials if kind == 'exit']
    return {
        '시간(h)': round(hours, 3), '헛출동': false,
        '헛출동/h': round(false / hours, 2) if hours else None,
        '등장수': len(delays), '미출동': delays.count(None),
        '출동지연(s)': mean([d for d in delays if d is not None]),
        '퇴장수': len(exits), '잘못된재대기': sum(w for w, _ in exits),
        '미재대기': sum(d is None for _, d in exits),
        '재대기지연(s)': mean([d for _, d in exits if d is not None]),
    }


def main():
    groups = {}
    for r in read_csv(HERE / 'trials.csv'):
        if r['kind'] not in ('no_car', 'enter', 'exit'):
            raise SystemExit(f"{r['name']}: kind는 no_car, enter, exit 중 하나여야 합니다")
        event = None if r['kind'] == 'no_car' else float(r['event_sec'])
        trial = (r['kind'], load_frames(HERE / 'data' / f"{r['name']}.csv"), event)
        groups.setdefault((r['light'], r['dummy']), []).append(trial)
    if not groups:
        raise SystemExit('trials.csv에 녹화 목록을 적으세요')

    write_csv(HERE / 'results.csv', [
        {'N': n, '조명': light, '더미': dummy, **summarize(trials, n)}
        for n in LEVELS for (light, dummy), trials in sorted(groups.items())])
    everything = [t for trials in groups.values() for t in trials]
    total = [{'N': n, **summarize(everything, n)} for n in LEVELS]
    show(total)

    hours = total[0]['시간(h)']
    if not hours:
        print('no_car 녹화가 없어 판정할 수 없습니다')
        return
    ok = [r['N'] for r in total if r['헛출동/h'] <= MAX_FALSE_PER_HOUR]
    print(f'\n판정(전체 합산): 헛출동 {MAX_FALSE_PER_HOUR}회/시간 이하인 최소 N =', min(ok, default='없음'))
    print(f'헛출동이 0회여도 95% 상한은 약 {3 / hours:.2f}회/시간입니다 (3의 법칙)')


if __name__ == '__main__':
    main()
