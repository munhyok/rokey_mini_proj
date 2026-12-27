"""실험 4 분석: 필요한 재시도 횟수 k와 임무 제한시간을 구한다."""

import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'common'))
from replay import mean, read_csv, show, write_csv  # noqa: E402

TARGET = 0.95  # [임의] k회 안에 성공할 확률
MARGIN = 1.2   # [임의] 95 백분위 + 20%


def required_tries(q, target=TARGET):
    """1 - (1 - q)^k >= target 인 최소 k."""
    if q <= 0:
        return None
    if q >= 1:
        return 1
    return math.ceil(math.log(1 - target) / math.log(1 - q) - 1e-9)


def main():
    rows = read_csv(HERE / 'trials.csv')
    attempts = sum(int(r['attempts']) for r in rows)
    found = sum(int(r['found']) for r in rows)
    times = [float(r['sec']) for r in rows if r['success'] == '1']
    spins = [float(s) for r in rows for s in r['spin_sec'].split(';') if s]
    q = found / attempts if attempts else 0.0
    k = required_tries(q)
    limit = round(float(np.percentile(times, 95)) * MARGIN, 1) if times else None
    result = [{'임무': len(rows), '성공임무': len(times), '탐색시도': attempts, '발견': found,
               'q': round(q, 3), '필요횟수k': k, '평균임무(s)': mean(times),
               '제한시간(s)': limit, '평균회전(s)': mean(spins)}]
    show(result)
    write_csv(HERE / 'results.csv', result)
    print(f'\n판정: max_search_failures={k} (현재 3), mission_timeout_sec={limit} (현재 180.0)')


if __name__ == '__main__':
    main()
