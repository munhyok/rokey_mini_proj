"""그림으로 만든 바닥과 ㄱ자 테이프로 자동 보정을 시험."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from rc_car_system.auto_calibrate import solve
from rc_car_system.calibrate_homography import apply_homography, point_errors

CALIB = json.loads(
    (Path(__file__).parents[1] / 'config/webcam_homography.json').read_text())
MAPS = [tuple(p['map']) for p in CALIB['points']]
TO_PIXEL = np.linalg.inv(CALIB['H'])
# 실제 테이프처럼 P1~P4 는 사각형 안쪽, P5~P7 은 아래쪽으로 팔이 뻗음 (예전 지도 축 방향)
ARMS = [(-1, 1), (-1, -1), (1, 1), (1, -1), (1, 1), (1, 1), (1, 1)]


def draw(shift=(0, 0), hide=()):
    a = np.radians(CALIB['map_transform']['rotation_deg'])
    ax, ay = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    img = np.full((720, 1280, 3), (140, 125, 110), np.uint8)
    for k, (m, (sx, sy)) in enumerate(zip(MAPS, ARMS)):
        if k in hide:
            continue
        o, u, v = np.array(m), ax * sx, ay * sy
        shape = [o, o + .2 * u, o + .2 * u + .03 * v, o + .03 * (u + v), o + .2 * v + .03 * u,
                 o + .2 * v]
        px = apply_homography(TO_PIXEL, shape) + shift
        cv2.fillPoly(img, [np.round(px * 16).astype(np.int32)], (90, 130, 180), cv2.LINE_AA, 4)
    return img


def test_recovers_small_camera_move():
    shift = np.array([18.0, -9.0])
    found, reason = solve(draw(shift), MAPS, [apply_homography(TO_PIXEL, MAPS)])
    assert reason is None
    H = point_errors(found, MAPS)[0]
    truth = [(-1.2, 0.2), (-1.8, -1.0), (-1.3, -1.9)]
    got = apply_homography(H, apply_homography(TO_PIXEL, truth) + shift)
    assert np.linalg.norm(got - truth, axis=1).max() < 0.03


def test_one_hidden_tape_is_ok_two_are_not():
    guess = [apply_homography(TO_PIXEL, MAPS)]
    found, reason = solve(draw(hide=[1]), MAPS, guess)
    assert reason is None and found[1] is None
    assert solve(draw(hide=[1, 5]), MAPS, guess)[1] is not None


@pytest.mark.parametrize('shift', [(150, 0), (0, 110), (-240, 0)])
def test_refuses_large_move(shift):
    assert solve(draw(shift), MAPS, [apply_homography(TO_PIXEL, MAPS)])[1] is not None
