"""웹캠 픽셀과 로봇 지도(map) 좌표의 짝을 모아 변환(호모그래피)을 만드는 도구.

바닥에 붙인 테이프처럼 지도 좌표를 아는 점을 화면에서 클릭하고,
그 점의 지도 좌표 "x y"(미터)를 입력한다. 4점 이상이면 변환이 만들어지고
calibration/homography.json 에 자동 저장된다. webcam_vision_node.py가 이 파일을 읽는다.

실행 (카메라 드라이버 usb_cam은 먼저 꺼야 카메라가 열린다)
  ros2 run webcam_vision calibrate_webcam_map
  ros2 run webcam_vision calibrate_webcam_map --image shot.jpg     # 저장해 둔 사진으로 하기
  python webcam_vision/calibrate_webcam_map.py                     # 빌드하지 않고 바로 실행

조작 (영상 창에서)
  왼쪽 클릭      점 찍기. 이어서 "x y"를 치고 Enter (예: -1.0 2.42). Esc는 취소
  u              마지막 점 지우기
  g              지도 격자(0.5 m) 겹쳐 보기 켜고 끄기
  p              지금 화면을 사진으로 저장
  q              끝내기
  마우스를 움직이면 그 자리의 지도 좌표가 화면 아래에 나온다 (4점 이상일 때).

점은 바닥에 있어야 하고, 차가 다니는 영역 전체에 넓게 퍼져 있을수록 정확하다.
한 줄로 늘어선 점들만으로는 변환을 만들 수 없다.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

try:  # ros2 run, python -m webcam_vision.calibrate_webcam_map
    from webcam_vision import paths
except ImportError:  # python webcam_vision/calibrate_webcam_map.py 로 바로 실행할 때
    import paths

# 소스 폴더의 calibration/ 에 저장한다 (paths.py 참고)
DEFAULT_OUT = paths.calibration_out()


# ---------- 계산 ----------
def fit_homography(pixels, maps):
    """픽셀 -> 지도 변환 3x3 행렬. 만들 수 없으면 None."""
    if len(pixels) < 4:
        return None
    src = np.asarray(pixels, dtype=np.float64)
    dst = np.asarray(maps, dtype=np.float64)
    H, _ = cv2.findHomography(src, dst, 0)
    if H is None or not np.all(np.isfinite(H)):
        return None
    if np.linalg.cond(H) > 1e12:   # 점들이 한 줄로 늘어선 경우
        return None
    return H


def apply_homography(H, points):
    """(N,2) 점들을 H로 옮긴다."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    hom = np.hstack([pts, np.ones((len(pts), 1))]) @ np.asarray(H).T
    w = hom[:, 2:3]
    w[np.abs(w) < 1e-12] = np.nan
    return hom[:, :2] / w


def point_errors(pixels, maps):
    """각 점의 오차(미터). (맞춤 오차, 그 점을 빼고 만든 변환으로 본 오차)."""
    H = fit_homography(pixels, maps)
    n = len(pixels)
    if H is None:
        return None, [None] * n, [None] * n
    maps_a = np.asarray(maps, dtype=np.float64)
    fit = np.linalg.norm(apply_homography(H, pixels) - maps_a, axis=1).tolist()
    loo = [None] * n
    if n >= 5:
        for i in range(n):
            px = [p for j, p in enumerate(pixels) if j != i]
            mp = [m for j, m in enumerate(maps) if j != i]
            Hi = fit_homography(px, mp)
            if Hi is not None:
                e = np.linalg.norm(apply_homography(Hi, [pixels[i]])[0] - maps_a[i])
                loo[i] = float(e) if np.isfinite(e) else None
    return H, fit, loo


def parse_xy(text):
    """"x y" 또는 "x,y"를 (x, y)로. 잘못됐으면 None."""
    parts = text.replace(",", " ").split()
    if len(parts) != 2:
        return None
    try:
        return float(parts[0]), float(parts[1])
    except ValueError:
        return None


def save(path, image_size, pixels, maps):
    H, fit, loo = point_errors(pixels, maps)
    data = {
        "comment": "pixel(u,v) -> map(x,y) [m]. calibrate_webcam_map.py가 만든 파일",
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "image_size": list(image_size),
        "points": [{"pixel": list(p), "map": list(m)} for p, m in zip(pixels, maps)],
        "H": H.tolist() if H is not None else None,
        "rms_error_m": (float(np.sqrt(np.mean(np.square(fit)))) if H is not None else None),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return H, fit, loo


def load(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    pixels = [tuple(p["pixel"]) for p in data.get("points", [])]
    maps = [tuple(p["map"]) for p in data.get("points", [])]
    return data.get("image_size"), pixels, maps


def report(pixels, maps, fit, loo):
    print(f"--- 점 {len(pixels)}개 ---")
    for i, (p, m) in enumerate(zip(pixels, maps)):
        line = f"P{i + 1}: 픽셀 ({p[0]:.0f}, {p[1]:.0f}) -> 지도 ({m[0]:.2f}, {m[1]:.2f})"
        if fit[i] is not None:
            line += f"  맞춤 오차 {fit[i] * 100:.1f} cm"
        if loo[i] is not None:
            line += f"  빼고 본 오차 {loo[i] * 100:.1f} cm"
        print(line)
    if len(pixels) < 4:
        print(f"점이 {4 - len(pixels)}개 더 필요해요.")
    elif fit[0] is None:
        print("변환을 만들 수 없어요. 점들이 한 줄로 늘어서 있지 않은지 확인하세요.")
    elif len(pixels) == 4:
        print("4점이면 오차가 항상 0으로 나와요. 5점 이상 넣어야 정확도를 알 수 있어요.")


# ---------- 화면 ----------
def draw_grid(view, H, maps, step=0.5):
    """지도 격자를 영상 위에 그린다. 격자가 바닥 테이프와 맞으면 변환이 맞는 것."""
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return
    m = np.asarray(maps)
    x0, y0 = np.floor(m.min(axis=0) / step) * step - step
    x1, y1 = np.ceil(m.max(axis=0) / step) * step + step
    h, w = view.shape[:2]

    def line(a, b):
        seg = apply_homography(Hinv, np.linspace(a, b, 30))
        seg = seg[np.all(np.isfinite(seg), axis=1)]
        seg = seg[(np.abs(seg[:, 0]) < 4 * w) & (np.abs(seg[:, 1]) < 4 * h)]
        if len(seg) >= 2:
            cv2.polylines(view, [seg.round().astype(np.int32)], False, (255, 200, 0), 1)

    for x in np.arange(x0, x1 + 1e-6, step):
        line((x, y0), (x, y1))
    for y in np.arange(y0, y1 + 1e-6, step):
        line((x0, y), (x1, y))


def put(view, text, org, color=(0, 255, 255), scale=0.6):
    cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(view, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--camera", type=int, default=2)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--image", help="카메라 대신 쓸 사진 파일")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--new", action="store_true", help="저장된 점을 버리고 새로 시작")
    args = ap.parse_args()

    cap, still = None, None
    if args.image:
        still = cv2.imread(args.image)
        if still is None:
            raise SystemExit(f"사진을 못 읽었어요: {args.image}")
    else:
        cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, _ = cap.read()
        if not ok:
            raise SystemExit(
                f"카메라 {args.camera}번을 못 열었어요. "
                "usb_cam 같은 다른 프로그램이 쓰고 있지 않은지 확인하세요.")

    print(f"저장 위치: {args.out}")
    if paths.source_root() is None and args.out == DEFAULT_OUT:
        print("주의: 소스 폴더(src/webcam_vision)를 못 찾아서 설치 폴더에 저장해요. "
              "다시 빌드하면 덮어써져요.\n      --out 으로 저장 위치를 정할 수 있어요.")
    pixels, maps = [], []
    if args.out.exists() and not args.new:
        _, pixels, maps = load(args.out)
        print(f"저장된 점 {len(pixels)}개를 불러왔어요: {args.out}")
    H, fit, loo = point_errors(pixels, maps)
    report(pixels, maps, fit, loo)

    state = {"mouse": (0, 0), "pending": None, "text": "", "grid": True}

    def on_mouse(event, x, y, flags, _):
        state["mouse"] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN and state["pending"] is None:
            state["pending"] = (float(x), float(y))
            state["text"] = ""

    win = "calibrate (click floor point, type 'x y', Enter)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                print("영상을 못 받았어요")
                break
        else:
            frame = still.copy()
        h, w = frame.shape[:2]
        view = frame.copy()

        if H is not None and state["grid"]:
            draw_grid(view, H, maps)
        for i, (p, m) in enumerate(zip(pixels, maps)):
            c = (int(p[0]), int(p[1]))
            cv2.drawMarker(view, c, (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
            label = f"P{i + 1} ({m[0]:.2f},{m[1]:.2f})"
            err = loo[i] if loo[i] is not None else fit[i]
            if err is not None and len(pixels) > 4:
                label += f" {err * 100:.0f}cm"
            put(view, label, (c[0] + 8, c[1] - 8), scale=0.5)

        if state["pending"] is not None:
            c = (int(state["pending"][0]), int(state["pending"][1]))
            cv2.drawMarker(view, c, (0, 255, 0), cv2.MARKER_CROSS, 20, 2)
            put(view, f"map x y = {state['text']}_   (Enter=ok, Esc=cancel)",
                (10, 30), (0, 255, 0), 0.8)
        else:
            put(view, f"points {len(pixels)}  click=add  u=undo  g=grid  p=photo  q=quit",
                (10, 30))
        if H is not None:
            mx, my = apply_homography(H, [state["mouse"]])[0]
            if np.isfinite(mx) and np.isfinite(my):
                put(view, f"cursor -> map ({mx:.2f}, {my:.2f})", (10, h - 12), (0, 255, 0), 0.8)

        cv2.imshow(win, view)
        key = cv2.waitKey(30) & 0xFF
        if key == 255:
            continue

        changed = False
        if state["pending"] is not None:           # 좌표 입력 중
            if key in (13, 10):
                xy = parse_xy(state["text"])
                if xy is None:
                    print(f"'{state['text']}' 는 좌표가 아니에요. 예: -1.0 2.42")
                else:
                    pixels.append(state["pending"])
                    maps.append(xy)
                    state["pending"] = None
                    changed = True
            elif key == 27:
                state["pending"] = None
            elif key in (8, 127):
                state["text"] = state["text"][:-1]
            elif chr(key) in "0123456789.- ,":
                state["text"] += chr(key)
        elif key == ord("q"):
            break
        elif key == ord("u") and pixels:
            pixels.pop()
            maps.pop()
            changed = True
        elif key == ord("g"):
            state["grid"] = not state["grid"]
        elif key == ord("p"):
            shot = args.out.parent / f"calib_{time.strftime('%m%d_%H%M%S')}.jpg"
            shot.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(shot), frame)
            print(f"사진 저장: {shot}")

        if changed:
            H, fit, loo = save(args.out, (w, h), pixels, maps)
            report(pixels, maps, fit, loo)
            print(f"저장: {args.out}")

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
