"""실험 3 분석: Kaplan-Meier로 시간별 재포착 확률을 구한다."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'common'))
from replay import read_csv, show, write_csv  # noqa: E402


def kaplan_meier(samples):
    """[(초, 재포착 여부)] → [(초, 그때까지 재포착할 확률)]. 실패는 중도절단."""
    survive, curve = 1.0, []
    for t in sorted({t for t, ok in samples if ok}):
        at_risk = sum(s >= t for s, _ in samples)
        survive *= 1 - sum(ok and s == t for s, ok in samples) / at_risk
        curve.append((t, 1 - survive))
    return curve


def probability_at(curve, sec):
    return max((p for t, p in curve if t <= sec), default=0.0)


def time_for(curve, probability):
    return next((t for t, p in curve if p >= probability - 1e-9), None)


def summarize(rows):
    samples = [(float(r['sec']), r['reacquired'] == '1') for r in rows if r['lost'] == '1']
    curve = kaplan_meier(samples)
    return {'시험': len(rows), 'LOST진입': len(samples), '재포착': sum(ok for _, ok in samples),
            '10초내확률': round(probability_at(curve, 10.0), 3), '90%도달(s)': time_for(curve, 0.9)}


def main():
    rows = read_csv(HERE / 'trials.csv')
    conds = sorted({(r['occlusion_sec'], r['direction']) for r in rows})
    table = [{'가림(s)': o, '방향': d,
              **summarize([r for r in rows if (r['occlusion_sec'], r['direction']) == (o, d)])}
             for o, d in conds]
    total = summarize(rows)
    table.append({'가림(s)': '전체', '방향': '전체', **total})
    show(table)
    write_csv(HERE / 'results.csv', table)
    samples = [(float(r['sec']), r['reacquired'] == '1') for r in rows if r['lost'] == '1']
    curve = kaplan_meier(samples)
    if curve:
        write_csv(HERE / 'km_curve.csv', [{'sec': t, 'probability': round(p, 4)} for t, p in curve])

    print('\n목표(10초 내 80% 이상):', '달성' if total['10초내확률'] >= 0.8 else '미달')
    if total['90%도달(s)'] is None:
        print('판정: 재포착 확률이 90%에 닿지 않아 제한시간을 정할 수 없습니다')
    else:
        print(f"판정: lost_recovery_timeout_sec = {total['90%도달(s)']:.1f} (현재 10.0)")


if __name__ == '__main__':
    main()
