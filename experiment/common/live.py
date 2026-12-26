"""실로봇 실험(3, 4, 5)이 함께 쓰는 함수."""

import csv
import random
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String

from replay import read_csv


class Watch(Node):
    """/mission/state, /mission/nav_result 를 받은 시각과 함께 쌓는다."""

    def __init__(self):
        super().__init__('experiment_watch')
        self.events = []  # (초, 'state' | 'nav', 값)
        latched = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, '/mission/state', lambda m: self.add('state', m), latched)
        self.create_subscription(String, '/mission/nav_result', lambda m: self.add('nav', m), 10)

    def add(self, kind, msg):
        self.events.append((time.monotonic(), kind, msg.data.strip().upper()))


def start(node_factory):
    # Ctrl+C 뒤에도 주행 취소 요청을 보낼 수 있게 rclpy의 신호 처리를 끔
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = node_factory()
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    return node


def make_plan(conditions, reps, seed=0):
    """반복 하나를 블록으로 두고, 블록 안에서 조건 순서를 섞는다."""
    rng = random.Random(seed)
    plan = []
    for _ in range(reps):
        block = list(conditions)
        rng.shuffle(block)
        plan += block
    return plan


def run_plan(out, plan, trial):
    """시험마다 바로 저장한다. 다시 실행하면 이어서 한다. trial이 None을 주면 다시 한다."""
    done = read_csv(out) if out.exists() else []
    for row, cond in zip(done, plan):
        if any(row.get(k) != str(v) for k, v in cond.items()):
            raise SystemExit(f'{out}의 조건이 지금 계획과 다릅니다. 파일을 옮긴 뒤 실행하세요.')
    i = len(done)
    while i < len(plan):
        print(f'\n[{i + 1}/{len(plan)}]', plan[i])
        if input('Enter = 시작, q = 그만하기: ').strip() == 'q':
            return
        result = trial(plan[i])
        if result is None:
            print('이 시험은 저장하지 않고 다시 합니다')
            continue
        row = {**plan[i], **result}
        new = not out.exists()
        with open(out, 'a', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        print('저장:', result)
        i += 1
    print('모든 시험이 끝났습니다')
