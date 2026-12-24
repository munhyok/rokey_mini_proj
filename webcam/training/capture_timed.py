#!/usr/bin/env python3
"""지정 시간 동안 지정 Hz로 촬영하는 프로그램 (구간 나눠 찍기).

예) 총 120초를 6회로 나눠 2 Hz로 촬영 (20초 x 6회, 회당 40장):
    python3 capture_timed.py --total 120 --rounds 6 --hz 2 --label rc_only

조작 (영상 창을 한 번 클릭한 뒤 누르세요):
    SPACE  다음 구간 시작
    r      촬영 중인 구간을 취소하고 그 구간 사진을 지운 뒤 다시 대기
    q      종료
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

WAIT, COUNTDOWN, REC = "WAIT", "COUNTDOWN", "REC"


def parse_args():
    p = argparse.ArgumentParser(description="지정 시간 동안 지정 Hz로 구간을 나눠 촬영")
    p.add_argument("--total", type=float, default=120.0, help="총 촬영 시간(초). 기본 120")
    p.add_argument("--rounds", type=int, default=6, help="나눠 찍을 횟수. 기본 6")
    p.add_argument("--hz", type=float, default=2.0, help="1초에 저장할 장수. 기본 2")
    p.add_argument("--countdown", type=float, default=3.0, help="SPACE 후 촬영 시작까지 대기(초). 기본 3")
    p.add_argument("--label", default="", help="폴더 이름 앞에 붙일 이름 (예: rc_only, dummy_only, both, empty)")
    p.add_argument("--out", default="dataset", help="저장할 상위 폴더. 기본 dataset")
    p.add_argument("--cam", type=int, default=2, help="카메라 번호. 기본 2")
    p.add_argument("--width", type=int, default=640, help="저장 사진 가로. 기본 640")
    p.add_argument("--height", type=int, default=480, help="저장 사진 세로. 기본 480")
    a = p.parse_args()
    if a.total <= 0 or a.rounds < 1 or a.hz <= 0:
        p.error("--total, --hz는 0보다 커야 하고 --rounds는 1 이상이어야 해요")
    return a


def open_camera(cam, width, height):
    if sys.platform.startswith("linux"):
        cap = cv2.VideoCapture(cam, cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def draw(view, lines, color):
    for i, text in enumerate(lines):
        y = 30 + 30 * i
        cv2.putText(view, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(view, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


def main():
    a = parse_args()
    seg = a.total / a.rounds                      # 한 구간 길이(초)
    per_round = max(1, round(seg * a.hz))         # 한 구간에 찍을 장수

    cap = open_camera(a.cam, a.width, a.height)
    if not cap.isOpened():
        sys.exit(f"카메라 {a.cam}번을 열 수 없어요. --cam 번호를 확인하세요.")

    stamp = datetime.now().strftime("%m%d_%H%M%S")
    name = f"{a.label}_{stamp}" if a.label else stamp
    out = Path(a.out) / name
    out.mkdir(parents=True, exist_ok=True)

    print(f"총 {a.total:g}초를 {a.rounds}회로 나눠 촬영: 회당 {seg:g}초, {a.hz:g} Hz, 회당 {per_round}장")
    print(f"저장 폴더: {out}")
    print("영상 창을 클릭한 뒤 SPACE: 다음 구간 시작 / r: 현재 구간 다시 / q: 종료")

    state = WAIT
    rnd = 1                 # 지금(또는 다음에) 찍을 구간 번호
    total_saved = 0
    round_files = []        # 현재 구간에서 저장한 파일
    t0 = 0.0

    warned = False
    while rnd <= a.rounds:
        ok, frame = cap.read()
        if not ok:
            print("영상을 못 받았어요")
            break
        if frame.shape[1] != a.width or frame.shape[0] != a.height:
            # 카메라가 다른 크기로 보내도 저장 사진은 항상 지정 해상도(기본 640x480)로 맞춰요
            if not warned:
                print(f"카메라가 {frame.shape[1]}x{frame.shape[0]}로 보내서 {a.width}x{a.height}로 줄여 저장해요")
                warned = True
            frame = cv2.resize(frame, (a.width, a.height), interpolation=cv2.INTER_AREA)
        now = time.monotonic()

        if state == COUNTDOWN and now - t0 >= a.countdown:
            state, t0, round_files = REC, now, []

        if state == REC:
            elapsed = now - t0
            if len(round_files) >= per_round:
                print(f"{rnd}/{a.rounds}회 완료: {len(round_files)}장")
                rnd += 1
                state = WAIT
            elif elapsed >= len(round_files) / a.hz:
                path = out / f"{name}_r{rnd:02d}_{len(round_files):04d}.jpg"
                if cv2.imwrite(str(path), frame):
                    round_files.append(path)
                    total_saved += 1
                else:
                    print(f"저장 실패: {path}")
                    break

        # 화면 표시 (글자는 화면에만 나오고 저장 사진에는 안 들어가요)
        view = frame.copy()
        if state == WAIT and rnd <= a.rounds:
            draw(view, [f"READY {rnd}/{a.rounds}  saved {total_saved}", "SPACE: start   q: quit"], (0, 255, 255))
        elif state == COUNTDOWN:
            left = a.countdown - (now - t0)
            draw(view, [f"START IN {left:.1f}s  ({rnd}/{a.rounds})"], (0, 165, 255))
        elif state == REC:
            left = max(0.0, seg - (now - t0))
            draw(view, [f"REC {rnd}/{a.rounds}  {left:4.1f}s  {len(round_files)}/{per_round}",
                        "r: redo round   q: quit"], (0, 0, 255))
        cv2.imshow("capture_timed", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" ") and state == WAIT:
            state, t0 = COUNTDOWN, time.monotonic()
        elif key == ord("r") and state in (REC, COUNTDOWN):
            for f in round_files:
                f.unlink(missing_ok=True)
            total_saved -= len(round_files)
            print(f"{rnd}회 취소: {len(round_files)}장 삭제")
            round_files = []
            state = WAIT

    cap.release()
    cv2.destroyAllWindows()
    print(f"총 {total_saved}장 저장: {out}")


if __name__ == "__main__":
    main()
