"""웹캠 화면에 RC카의 앞(빨강), 뒤(파랑) 점을 표시한다. (segment 윤곽 + pose 모델)

live_pose.py와 다른 점
  차의 기울기는 segment 윤곽이 가장 넓게 퍼진 방향(긴 축)에서 구한다.
  pose 모델의 앞, 뒤 점은 "긴 축의 어느 쪽이 앞인가"를 정하는 데만 쓴다.
  그래서 pose 점이 옆으로 조금 벗어나도 방향이 기울지 않는다.
  pose 점이 없거나, 약하거나, 서로 붙어 있는 프레임에서는 바로 전 프레임의 방향을 이어서 쓴다.
  앞뒤는 pose 의견이 몇 프레임 같은 쪽으로 모인 뒤에 표시한다.

실행 (모델을 따로 지정하지 않으면 저장소의 models/ 안의 것을 쓴다)
  source ~/yolo/bin/activate
  python live_pose_seg.py
  python live_pose_seg.py --seg "경로/seg.pt" --pose "경로/pose.pt"

화면
  초록 선 = segment 윤곽, 빨간 점 F = 앞, 파란 점 B = 뒤, 노란 화살표 = 방향
  작은 빈 동그라미 = pose 모델이 낸 원래 점 (비교용, p 키로 켜고 끈다)
  회색 선만 있고 점이 없으면 = 기울기는 알지만 어느 쪽이 앞인지 아직 모름
  direction ? = 윤곽이 정사각형에 가까워(멀리 있는 차 등) 기울기를 알 수 없음
  POSE OPPOSITE = 이번 프레임의 pose 점은 표시된 방향과 반대라고 말하고 있음
  차 옆 숫자 = 방향 각도(도). 화면 오른쪽이 0, 화면 위쪽이 +90
  q 또는 ESC = 끝내기, s = 화면 저장, p = pose 원래 점 표시 켜기/끄기

주의
  카메라는 한 프로그램만 열 수 있다. 다른 카메라 프로그램은 먼저 끈다.
"""
import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

# <저장소>/models (이 파일은 <저장소>/webcam/tools 안에 있다)
MODELS = Path(__file__).resolve().parents[2] / "models"
SEG_MODEL = str(MODELS / "yolo11n_seg.pt")
POSE_MODEL = str(MODELS / "yolo11n_pose.pt")
FRONT_COLOR = (0, 0, 255)    # 빨강 (BGR)
BACK_COLOR = (255, 80, 0)    # 파랑
ARROW_COLOR = (0, 255, 255)  # 노랑
OUTLINE_COLOR = (0, 200, 0)
UNKNOWN_COLOR = (160, 160, 160)
POINT_AT = 0.29   # 점을 중심에서 차 길이의 몇 배 떨어진 곳에 둘지 (학습 라벨과 같은 값)
NESTED_RATIO = 0.7  # 작은 검출 넓이의 이만큼이 큰 검출 안에 있으면 같은 차의 일부로 보고 버린다
CONFIRM_VOTES = 3   # 첫 방향을 표시하기 전에 모여야 하는 pose 의견 수
MIN_ASPECT = 1.15   # 윤곽의 길쭉한 정도가 이보다 작으면(정사각형에 가까우면) 긴 축을 믿지 않는다
MIN_KPT_GAP = 0.3   # pose의 앞, 뒤 점 간격이 차 길이의 이 배보다 좁으면 믿지 않는다 (정상은 약 0.58)
AXIS_JUMP_COS = math.cos(math.radians(50))  # 한 프레임에 축이 50도 넘게 돌면 믿지 않는다
RESET_BAD_FRAMES = 8  # 믿을 수 없는 프레임이 이만큼 이어지면 방향을 처음부터 다시 정한다
MAX_VOTE = 5      # 앞뒤 판정을 뒤집으려면 반대 의견이 이만큼 쌓여야 한다


def axis_of(poly):
    """윤곽의 중심, 긴 축 방향(단위 벡터), 길이, 폭, 길쭉한 정도. 픽셀 단위.

    윤곽 안쪽 넓이가 가장 넓게 퍼진 방향을 긴 축으로 본다(주축). 감싸는 상자의 긴 변을 쓰면
    멀리 있어 정사각형에 가깝게 보이는 차에서 가로, 세로가 뒤바뀌기 쉽다.
    길쭉한 정도는 긴 축과 짧은 축으로 퍼진 정도의 비율이고, 1에 가까우면 방향을 믿을 수 없다.
    """
    poly = np.float32(poly)
    m = cv2.moments(poly)
    if abs(m["m00"]) < 1:
        return None
    c = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
    cov = np.array([[m["mu20"], m["mu11"]], [m["mu11"], m["mu02"]]]) / m["m00"]
    val, vec = np.linalg.eigh(cov)          # 작은 값, 큰 값 순서
    if val[0] <= 0:
        return None
    u = vec[:, 1]
    along = (poly - c) @ u
    across = (poly - c) @ np.array([-u[1], u[0]])
    length, width = float(np.ptp(along)), float(np.ptp(across))
    if length < 1:
        return None
    return c, u, length, width, float(math.sqrt(val[1] / val[0]))


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def inside_ratio(small, big):
    """small 상자 넓이 가운데 big 상자와 겹치는 비율."""
    x1, y1, x2, y2 = max(small[0], big[0]), max(small[1], big[1]), min(small[2], big[2]), min(small[3], big[3])
    area = (small[2] - small[0]) * (small[3] - small[1])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / area if area > 0 else 0.0


def drop_nested(items, box_of, ratio=NESTED_RATIO):
    """더 큰 검출 안에 대부분 들어가는 작은 검출을 버린다.

    차 한 대의 일부(앞쪽 절반 등)가 따로 한 대로 잡혀 깜빡이는 것을 막는다.
    """
    area = lambda b: (b[2] - b[0]) * (b[3] - b[1])
    kept = []
    for it in sorted(items, key=lambda it: area(box_of(it)), reverse=True):
        if all(inside_ratio(box_of(it), box_of(k)) < ratio for k in kept):
            kept.append(it)
    return kept


def is_class(names, cls, class_name):
    return not class_name or str(names[int(cls)]).lower() == class_name


def seg_cars(result, names, class_name):
    """segment 결과에서 차마다 {상자, 신뢰도, 윤곽, 중심, 축, 길이, 폭}."""
    cars = []
    if result.masks is None or result.boxes is None:
        return cars
    boxes = result.boxes.xyxy.cpu().numpy()
    for i, (cls, conf) in enumerate(zip(result.boxes.cls.tolist(), result.boxes.conf.tolist())):
        if not is_class(names, cls, class_name):
            continue
        poly = np.asarray(result.masks.xy[i], dtype=np.float32)
        if len(poly) < 3:
            continue
        axis = axis_of(poly)
        if axis is None:
            continue
        c, u, length, width, aspect = axis
        cars.append({"box": boxes[i], "conf": conf, "poly": poly, "center": c, "u": u,
                     "length": length, "width": width, "axis_ok": aspect >= MIN_ASPECT,
                     "front": None, "back": None,
                     "heading": None, "pose_opposite": False})
    return drop_nested(cars, lambda c: c["box"])


def pose_cars(result, names, class_name, conf_kpt):
    """pose 결과에서 차마다 (상자, 앞 점, 뒤 점). 약한 점은 None."""
    out = []
    if result.keypoints is None or result.boxes is None:
        return out
    xy = result.keypoints.xy.cpu().numpy()
    if xy.ndim != 3 or xy.shape[1] < 2:
        return out
    kconf = result.keypoints.conf
    kconf = kconf.cpu().numpy() if kconf is not None else None
    boxes = result.boxes.xyxy.cpu().numpy()
    for i, cls in enumerate(result.boxes.cls.tolist()):
        if not is_class(names, cls, class_name):
            continue
        pts = []
        for k in (0, 1):  # 0: 앞, 1: 뒤
            x, y = float(xy[i, k, 0]), float(xy[i, k, 1])
            ok = (x > 0 or y > 0) and (kconf is None or kconf[i, k] >= conf_kpt)
            pts.append(np.array([x, y]) if ok else None)
        out.append((boxes[i], pts[0], pts[1]))
    return drop_nested(out, lambda p: p[0])


def pose_vote(car, poses):
    """pose 점으로 본 앞 방향. 축 방향(u)이 앞이면 +1, 반대면 -1, 알 수 없으면 0."""
    best, best_iou = None, 0.3
    for box, front, back in poses:
        v = iou(car["box"], box)
        if v > best_iou:
            best, best_iou = (front, back), v
    if best is None:
        return 0
    front, back = best
    car["front"], car["back"] = front, back
    c, u, length = car["center"], car["u"], car["length"]
    if front is not None and back is not None:
        gap = front - back
        dist = float(np.linalg.norm(gap))
        d = float(gap @ u)
        # 두 점이 붙어 있거나, 두 점을 이은 선이 긴 축과 60도 넘게 어긋나면 믿지 않는다
        if dist < MIN_KPT_GAP * length or abs(d) < 0.5 * dist:
            return 0
    else:
        if front is not None:
            d = float((front - c) @ u)
        elif back is not None:
            d = -float((back - c) @ u)
        else:
            return 0
        if abs(d) < 0.5 * MIN_KPT_GAP * length:
            return 0  # 점 하나가 중심에 너무 가까워 어느 쪽인지 알 수 없다
    return 1 if d > 0 else -1


class Tracker:
    """프레임 사이에 같은 차를 이어서, pose 점이 약한 프레임에서도 앞뒤를 유지한다.

    - 첫 방향은 pose 의견이 CONFIRM_VOTES번 같은 쪽으로 모여야 화면에 표시한다.
    - 표시 중인 방향은 반대 의견이 쌓여야 뒤집힌다.
    - 윤곽의 긴 축이 갑자기 크게 돌거나(가려짐 등) 윤곽이 정사각형에 가까우면 그 프레임은
      방향을 표시하지 않고, 이런 프레임이 이어지면 처음부터 다시 정한다.
    """

    def __init__(self, keep_sec=1.0):
        self.tracks = []  # {center, length, heading(단위 벡터 또는 None), votes, confirmed, bad, seen}
        self.keep_sec = keep_sec

    def match(self, cars):
        """차와 이전 추적을 가까운 것부터 하나씩 짝짓는다. {차 번호: 추적}"""
        pairs = sorted(
            (float(np.linalg.norm(t["center"] - c["center"])), ti, ci)
            for ti, t in enumerate(self.tracks) for ci, c in enumerate(cars))
        used_t, out = set(), {}
        for d, ti, ci in pairs:
            if ti in used_t or ci in out:
                continue
            if d > 1.5 * max(cars[ci]["length"], self.tracks[ti]["length"]):
                continue
            used_t.add(ti)
            out[ci] = self.tracks[ti]
        return out

    def update(self, cars, poses, now):
        self.tracks = [t for t in self.tracks if now - t["seen"] <= self.keep_sec]
        matched = self.match(cars)
        for ci, car in enumerate(cars):
            t = matched.get(ci)
            if t is None:
                t = {"heading": None, "votes": 0, "confirmed": False, "bad": 0}
                self.tracks.append(t)
            vote = pose_vote(car, poses)
            u = car["u"]
            cand = u * vote if vote else None   # 이번 프레임에서 pose가 말하는 앞 방향
            shape_ok = car["axis_ok"]
            show = False
            if t["heading"] is not None:
                dot = float(u @ t["heading"])
                if shape_ok and abs(dot) >= AXIS_JUMP_COS:
                    h = u if dot >= 0 else -u   # 전 프레임 방향을 이어 받는다
                    if cand is not None:
                        if float(cand @ h) > 0:
                            t["votes"] = min(t["votes"] + 1, MAX_VOTE)
                        else:
                            t["votes"] -= 1
                            if t["votes"] < 0:  # 반대 의견이 쌓였다: 앞뒤를 바꾼다
                                h, t["votes"] = -h, 1
                    t["heading"], t["bad"], show = h, 0, True
                else:
                    # 축을 믿을 수 없는 프레임: 방향을 건드리지 않는다
                    t["bad"] += 1
                    if t["bad"] >= RESET_BAD_FRAMES:
                        t.update(heading=None, votes=0, confirmed=False, bad=0)
            elif shape_ok and cand is not None:
                t.update(heading=cand, votes=1, bad=0)
                show = True
            if t["votes"] >= CONFIRM_VOTES:
                t["confirmed"] = True
            t["center"], t["length"], t["seen"] = car["center"], car["length"], now
            car["heading"] = t["heading"] if show and t["confirmed"] else None
            car["pose_opposite"] = (car["heading"] is not None and cand is not None
                                    and float(cand @ car["heading"]) < 0)
        return cars


def heading_deg(h):
    """방향 각도. 화면 오른쪽이 0도, 화면 위쪽이 +90도."""
    return math.degrees(math.atan2(-h[1], h[0]))


def points_of(car):
    """표시할 앞, 뒤 점(축 위). 방향을 모르면 None."""
    if car["heading"] is None:
        return None
    d = car["heading"] * car["length"] * POINT_AT
    return car["center"] + d, car["center"] - d


def ipt(p):
    return int(round(float(p[0]))), int(round(float(p[1])))


def draw(view, cars, show_raw=True):
    for car in cars:
        cv2.polylines(view, [np.int32(car["poly"])], True, OUTLINE_COLOR, 2, cv2.LINE_AA)
        x1, y1 = int(car["box"][0]), int(car["box"][1])
        label = f"Car {car['conf']:.2f}"
        pts = points_of(car)
        if pts is None and not car["axis_ok"]:
            label += "  direction ?"   # 윤곽이 정사각형에 가까워 기울기도 알 수 없다
        elif pts is None:
            half = car["u"] * car["length"] * POINT_AT
            cv2.line(view, ipt(car["center"] - half), ipt(car["center"] + half),
                     UNKNOWN_COLOR, 2, cv2.LINE_AA)
            label += "  front ?"
        else:
            front, back = pts
            cv2.arrowedLine(view, ipt(back), ipt(front), ARROW_COLOR, 2, cv2.LINE_AA, tipLength=0.25)
            for p, color, name in ((front, FRONT_COLOR, "F"), (back, BACK_COLOR, "B")):
                c = ipt(p)
                cv2.circle(view, c, 7, color, -1, cv2.LINE_AA)
                cv2.circle(view, c, 7, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(view, name, (c[0] + 9, c[1] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            color, 2, cv2.LINE_AA)
            label += f"  {heading_deg(car['heading']):+.0f} deg"
            if car.get("pose_opposite"):
                label += "  POSE OPPOSITE"
        if show_raw:
            for p, color in ((car["front"], FRONT_COLOR), (car["back"], BACK_COLOR)):
                if p is not None:
                    cv2.circle(view, ipt(p), 4, color, 1, cv2.LINE_AA)
        cv2.putText(view, label, (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    OUTLINE_COLOR, 2, cv2.LINE_AA)
    return view


def load(path, task, class_name):
    model = YOLO(path)
    if model.task != task:
        raise SystemExit(f"{path}\n이 모델은 {task} 모델이 아니에요(task={model.task}).")
    print(f"{task} 모델: {path}\n  클래스: {model.names}")
    if class_name and class_name not in [str(n).lower() for n in model.names.values()]:
        raise SystemExit(f"{task} 모델에 '{class_name}' 클래스가 없어요. "
                         "--class-name 으로 맞는 이름을 주거나 --class-name \"\" 로 전부 쓰세요.")
    return model


def main():
    ap = argparse.ArgumentParser(description="segment 윤곽으로 기울기를, pose로 앞뒤를 정해 점 표시")
    ap.add_argument("--seg", default=SEG_MODEL, help="segment 모델(.pt)")
    ap.add_argument("--pose", default=POSE_MODEL, help="pose 모델(.pt)")
    ap.add_argument("--camera", type=int, default=2)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--conf", type=float, default=0.25, help="차의 최소 신뢰도")
    ap.add_argument("--kpt-conf", type=float, default=0.5, help="pose 점의 최소 신뢰도")
    ap.add_argument("--imgsz", type=int, default=0, help="0이면 모델 기본값")
    ap.add_argument("--class-name", default="Car", help="점을 표시할 클래스. 비우면 전부")
    ap.add_argument("--print", action="store_true", help="점의 픽셀 좌표를 터미널에 출력")
    args = ap.parse_args()

    class_name = args.class_name.lower()
    seg = load(args.seg, "segment", class_name)
    pose = load(args.pose, "pose", class_name)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(f"카메라 {args.camera}번을 열 수 없어요. 다른 프로그램이 쓰고 있는지 확인해 주세요.")

    kwargs = {"conf": args.conf, "verbose": False}
    if args.imgsz > 0:
        kwargs["imgsz"] = args.imgsz
    tracker = Tracker()
    show_raw = True
    fps, last = 0.0, time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("영상을 못 받았어요.")
                break
            cars = seg_cars(seg(frame, **kwargs)[0], seg.names, class_name)
            poses = pose_cars(pose(frame, **kwargs)[0], pose.names, class_name, args.kpt_conf)
            now = time.monotonic()
            tracker.update(cars, poses, now)
            if args.print:
                for car in cars:
                    pts = points_of(car)
                    if pts:
                        f, b = pts
                        print(f"앞 ({f[0]:.0f}, {f[1]:.0f})  뒤 ({b[0]:.0f}, {b[1]:.0f})  "
                              f"중심 ({car['center'][0]:.0f}, {car['center'][1]:.0f})  "
                              f"방향 {heading_deg(car['heading']):+.0f}도")

            dt, last = now - last, now
            if dt > 0:
                fps = 0.9 * fps + 0.1 / dt if fps else 1.0 / dt
            view = draw(frame, cars, show_raw)
            cv2.putText(view, f"FPS {fps:.0f}  Car {len(cars)}", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow("live_pose_seg", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                name = time.strftime("pose_seg_%m%d_%H%M%S.jpg")
                cv2.imwrite(name, view)
                print(f"저장: {name}")
            if key == ord("p"):
                show_raw = not show_raw
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
