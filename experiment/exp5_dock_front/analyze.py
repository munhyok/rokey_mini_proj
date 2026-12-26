"""실험 5 분석: 언도킹 자세를 확인하고, yaw 오차에 가장 둔감한 도크 앞 거리를 고른다."""

import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'common'))
from replay import mean, read_csv, show, write_csv  # noqa: E402


def angle_diff(a, b):
    return math.atan2(math.sin(a - b), math.cos(a - b))


def mean_pose(rows, prefix=''):
    yaws = [float(r[f'{prefix}yaw']) for r in rows]
    return (sum(float(r[f'{prefix}x']) for r in rows) / len(rows),
            sum(float(r[f'{prefix}y']) for r in rows) / len(rows),
            math.atan2(sum(map(math.sin, yaws)), sum(map(math.cos, yaws))))


def dock_pose(path):
    """1단계에서 잰, 도킹된 로봇의 평균 자세. 도킹된 로봇은 도크를 바라본다."""
    if not path.exists():
        raise SystemExit('stage1을 먼저 실행하세요')
    return mean_pose(read_csv(path), 'dock_')


def front_pose(dock, distance, yaw_err_deg=0.0):
    """도킹 자세에서 distance(m)만큼 뒤로 물러난 목표 자세."""
    x, y, yaw = dock
    goal_yaw = yaw + math.radians(yaw_err_deg)
    return (x - distance * math.cos(yaw), y - distance * math.sin(yaw),
            math.atan2(math.sin(goal_yaw), math.cos(goal_yaw)))


def numbers(rows, key):
    return [float(r[key]) for r in rows if r[key] != '']


def summarize(rows):
    return {'시험': len(rows), '이동실패': sum(r['nav_ok'] == '0' for r in rows),
            '성공률': mean([int(r['docked']) for r in rows]),
            'dock_visible': mean(numbers(rows, 'visible')),
            '도킹시간(s)': mean(numbers(rows, 'dock_sec')),
            '실제거리(m)': mean(numbers(rows, 'real_distance')),
            '실제yaw오차': mean(numbers(rows, 'real_yaw_err_deg'))}


def choose(rows):
    """yaw 오차별 성공률의 차이가 가장 작은 거리. 같으면 성공률이 높은 거리."""
    def score(d):
        same = [r for r in rows if r['distance'] == d]
        rates = [summarize([r for r in same if r['yaw_err_deg'] == e])['성공률']
                 for e in {r['yaw_err_deg'] for r in same}]
        return max(rates) - min(rates), -sum(rates) / len(rates)
    # 성공률이 전부 0인 거리도 차이는 0이므로 후보에서 뺌
    ok = {r['distance'] for r in rows if r['docked'] == '1'}
    return min(sorted(ok), key=score) if ok else None


def main():
    first = read_csv(HERE / 'stage1.csv')
    dock, undocked = dock_pose(HERE / 'stage1.csv'), mean_pose(first)
    print(f'1단계 {len(first)}회 평균 (x, y, yaw도)')
    for name, (x, y, yaw) in (('도킹 자세', dock), ('언도킹 직후', undocked)):
        print(f'  {name}: {x:.3f}, {y:.3f}, {math.degrees(yaw):.1f}')

    path = HERE / (sys.argv[1] if len(sys.argv) > 1 else 'stage2.csv')
    if not path.exists():
        print(f'{path.name}가 없어 1단계만 분석했습니다')
        return
    rows = read_csv(path)
    conds = sorted({(float(r['distance']), float(r['yaw_err_deg'])) for r in rows})
    table = [{'거리': d, 'yaw오차': e, **summarize(
        [r for r in rows if (float(r['distance']), float(r['yaw_err_deg'])) == (d, e)])}
        for d, e in conds]
    show(table)
    write_csv(HERE / f'results_{path.stem}.csv', table)

    best = choose(rows)
    if best is None:
        print('\n판정: 도킹에 성공한 조건이 없습니다')
        return
    x, y, yaw = front_pose(dock, float(best))
    print(f'\n판정: 거리 {best}m → dock_front_x={x:.3f}, dock_front_y={y:.3f}, dock_front_yaw={yaw:.3f}')
    same = [r for r in rows if r['distance'] == best]
    if all(r['docked'] == '1' for r in same):
        print(f'이 거리에서 실패 0/{len(same)}회 → 실패율 95% 상한 약 {min(1, 3 / len(same)):.0%} (95% 주장에는 60회 필요)')
    else:
        print(f"이 거리의 성공률 {summarize(same)['성공률']:.0%}")


if __name__ == '__main__':
    main()
