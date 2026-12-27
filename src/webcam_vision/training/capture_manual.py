#!/usr/bin/env python3
"""촬영 버튼을 누를 때마다 한 장씩 찍는 프로그램.

예)  python3 capture_manual.py --label dummy_only

조작 (영상 창을 한 번 클릭한 뒤 누르세요):
    SPACE  한 장 촬영
    d      방금 찍은 사진 삭제
    q      종료
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2


def parse_args():
    p = argparse.ArgumentParser(description="SPACE를 누를 때마다 한 장 촬영")
    p.add_argument("--label", default="", help="폴더 이름 앞에 붙일 이름 (예: rc_only, dummy_only, both, empty)")
    p.add_argument("--out", default="dataset", help="저장할 상위 폴더. 기본 dataset")
    p.add_argument("--cam", type=int, default=2, help="카메라 번호. 기본 2")
    p.add_argument("--width", type=int, default=640, help="저장 사진 가로. 기본 640")
    p.add_argument("--height", type=int, default=480, help="저장 사진 세로. 기본 480")
    return p.parse_args()


def main():
    a = parse_args()
    if sys.platform.startswith("linux"):
        cap = cv2.VideoCapture(a.cam, cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(a.cam)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        sys.exit(f"카메라 {a.cam}번을 열 수 없어요. --cam 번호를 확인하세요.")

    stamp = datetime.now().strftime("%m%d_%H%M%S")
    name = f"{a.label}_{stamp}" if a.label else stamp
    out = Path(a.out) / name
    out.mkdir(parents=True, exist_ok=True)
    print(f"저장 폴더: {out}")
    print("영상 창을 클릭한 뒤 SPACE: 촬영 / d: 방금 사진 삭제 / q: 종료")

    files = []          # 저장한 파일 목록
    index = 0           # 다음 파일 번호 (삭제해도 번호는 다시 쓰지 않아요)
    flash_until = 0.0   # 촬영 표시를 보여 줄 시각

    warned = False
    while True:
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

        view = frame.copy()  # 글자는 화면에만 나오고 저장 사진에는 안 들어가요
        if now < flash_until:
            cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), (255, 255, 255), 12)
        for text, y in ((f"saved {len(files)}", 30), ("SPACE: shoot  d: delete last  q: quit", 60)):
            cv2.putText(view, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
            cv2.putText(view, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("capture_manual", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            path = out / f"{name}_{index:04d}.jpg"
            if cv2.imwrite(str(path), frame):
                files.append(path)
                index += 1
                flash_until = now + 0.15
                print(f"{len(files)}장: {path.name}")
            else:
                print(f"저장 실패: {path}")
        elif key == ord("d") and files:
            last = files.pop()
            last.unlink(missing_ok=True)
            print(f"삭제: {last.name} (남은 {len(files)}장)")

    cap.release()
    cv2.destroyAllWindows()
    print(f"총 {len(files)}장 저장: {out}")


if __name__ == "__main__":
    main()
