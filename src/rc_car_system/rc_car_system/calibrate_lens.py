"""체커보드를 여러 방향으로 보여 주면 웹캠의 렌즈 왜곡을 구해 저장한다.

pc.launch.py 를 끈 상태에서 실행:  ros2 run rc_car_system calibrate_lens --camera 2 --board 9x6
--board 는 칸 수가 아니라 안쪽 모서리 수. 화면 가장자리까지 골고루 보여 줄수록 정확하다.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from rc_car_system.util import USER_LENS

SIZE = (1280, 720)
MAX_ERROR_PX = 1.0


def find_board(gray, board):
    ok, corners = cv2.findChessboardCorners(
        gray, board, None, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK)
    if not ok:
        return None
    return cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1),
                            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))


def solve(corners, board, size=SIZE):
    """(오차 px, K, dist). 사진이 적어도 안정되도록 k3 는 0 으로 둔다."""
    grid = np.zeros((board[0] * board[1], 3), np.float32)
    grid[:, :2] = np.mgrid[:board[0], :board[1]].T.reshape(-1, 2)
    error, K, dist, _, _ = cv2.calibrateCamera(
        [grid] * len(corners), corners, size, None, None, flags=cv2.CALIB_FIX_K3)
    return error, K, dist


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--camera', type=int, default=2)
    parser.add_argument('--board', default='9x6', help='안쪽 모서리 수 (가로x세로)')
    parser.add_argument('--count', type=int, default=20)
    parser.add_argument('--out', type=Path, default=USER_LENS)
    args = parser.parse_args()
    board = tuple(int(v) for v in args.board.lower().split('x'))

    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1])
    shots = []
    while len(shots) < args.count:
        ok, frame = cap.read()
        if not ok or (frame.shape[1], frame.shape[0]) != SIZE:
            raise SystemExit(f'카메라 {args.camera}번에서 1280x720 영상을 못 받았습니다. '
                             'pc.launch.py 를 껐는지 확인하세요.')
        corners = find_board(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), board)
        if corners is not None:
            # 이미 찍은 자세와 비슷하면 버림
            if all(np.abs(corners - c).mean() > 40 for c in shots):
                shots.append(corners)
                print(f'{len(shots)}/{args.count} 장')
            cv2.drawChessboardCorners(frame, board, corners, True)
        cv2.imshow('lens (q = quit)', frame)
        if cv2.waitKey(30) & 0xFF == ord('q'):
            raise SystemExit('저장하지 않고 끝냈습니다.')
    cap.release()
    cv2.destroyAllWindows()
    error, K, dist = solve(shots, board)
    print(f'오차 {error:.2f}px')
    if error > MAX_ERROR_PX:
        raise SystemExit(f'오차가 {MAX_ERROR_PX}px 보다 커서 저장하지 않았습니다. 판이 평평한지 확인하고 다시 하세요.')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'K': K.tolist(), 'dist': dist.ravel().tolist(),
                                    'error_px': error, 'image_size': SIZE}, indent=2))
    print(f'저장: {args.out}  (pc.launch.py 를 다시 켜면 적용됩니다)')


if __name__ == '__main__':
    main()
