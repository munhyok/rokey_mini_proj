"""웹캠 화면에 RC카의 앞(빨강), 뒤(파랑) 점을 표시한다. (YOLO pose 모델 사용)

실행
  source ~/yolo/bin/activate
  python live_pose.py                         # 저장소의 models/yolo11n_pose.pt를 쓴다
  python live_pose.py --model 경로/best.pt     # 모델을 직접 지정
  python live_pose.py --camera 0 --conf 0.4

화면
  빨간 점 F = 앞, 파란 점 B = 뒤, 노란 화살표 = 뒤에서 앞으로 향하는 방향
  차 옆 숫자 = 방향 각도(도). 화면 오른쪽이 0, 화면 위쪽이 +90
  q 또는 ESC = 끝내기, s = 지금 화면을 사진으로 저장

주의
  카메라는 한 프로그램만 열 수 있다. webcam_detector.py 등이 켜져 있으면 먼저 끈다.
  점의 순서는 make_datasets.py의 pose 데이터셋과 같다(0: 앞, 1: 뒤).
"""
import argparse
import math
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

# <저장소>/models/yolo11n_pose.pt (이 파일은 <저장소>/webcam/tools 안에 있다)
POSE_MODEL = Path(__file__).resolve().parents[2] / "models" / "yolo11n_pose.pt"
FRONT_COLOR = (0, 0, 255)    # 빨강 (BGR)
BACK_COLOR = (255, 80, 0)    # 파랑
ARROW_COLOR = (0, 255, 255)  # 노랑
BOX_COLOR = (0, 200, 0)


def car_points(result, names, class_name, conf_kpt):
    """한 프레임의 결과에서 차마다 (상자, 신뢰도, 앞 점, 뒤 점)을 꺼낸다.

    점의 신뢰도가 conf_kpt보다 낮으면 그 점은 None이다.
    """
    cars = []
    if result.keypoints is None or result.boxes is None:
        return cars
    xy = result.keypoints.xy.cpu().numpy()            # (차 수, 점 2개, 2)
    kconf = result.keypoints.conf
    kconf = kconf.cpu().numpy() if kconf is not None else None
    boxes = result.boxes.xyxy.cpu().numpy()
    for i, (cls, conf) in enumerate(zip(result.boxes.cls.tolist(), result.boxes.conf.tolist())):
        if class_name and str(names[int(cls)]).lower() != class_name:
            continue  # dummy 등 앞뒤 점이 없는 클래스는 건너뛴다
        if xy.shape[1] < 2:
            continue
        pts = []
        for k in (0, 1):  # 0: 앞, 1: 뒤
            x, y = float(xy[i, k, 0]), float(xy[i, k, 1])
            ok = (x > 0 or y > 0) and (kconf is None or kconf[i, k] >= conf_kpt)
            pts.append((x, y) if ok else None)
        cars.append((boxes[i], conf, pts[0], pts[1]))
    return cars


def heading_deg(front, back):
    """뒤에서 앞으로 향하는 방향. 화면 오른쪽이 0도, 화면 위쪽이 +90도."""
    return math.degrees(math.atan2(-(front[1] - back[1]), front[0] - back[0]))


def draw(view, cars):
    for box, conf, front, back in cars:
        x1, y1, x2, y2 = (int(v) for v in box)
        cv2.rectangle(view, (x1, y1), (x2, y2), BOX_COLOR, 2)
        label = f"Car {conf:.2f}"
        if front and back:
            f, b = (int(front[0]), int(front[1])), (int(back[0]), int(back[1]))
            cv2.arrowedLine(view, b, f, ARROW_COLOR, 2, cv2.LINE_AA, tipLength=0.25)
            label += f"  {heading_deg(front, back):+.0f} deg"
        for p, color, name in ((front, FRONT_COLOR, "F"), (back, BACK_COLOR, "B")):
            if p is None:
                continue
            c = (int(p[0]), int(p[1]))
            cv2.circle(view, c, 7, color, -1, cv2.LINE_AA)
            cv2.circle(view, c, 7, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(view, name, (c[0] + 9, c[1] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        color, 2, cv2.LINE_AA)
        cv2.putText(view, label, (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    BOX_COLOR, 2, cv2.LINE_AA)
    return view


def main():
    ap = argparse.ArgumentParser(description="웹캠 화면에 RC카의 앞, 뒤 점 표시")
    ap.add_argument("--model", default="", help="pose 모델(.pt). 비우면 models/yolo11n_pose.pt")
    ap.add_argument("--camera", type=int, default=2)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--conf", type=float, default=0.25, help="차 상자의 최소 신뢰도")
    ap.add_argument("--kpt-conf", type=float, default=0.5, help="점의 최소 신뢰도")
    ap.add_argument("--imgsz", type=int, default=0, help="0이면 모델 기본값")
    ap.add_argument("--class-name", default="Car", help="점을 표시할 클래스. 비우면 전부")
    ap.add_argument("--print", action="store_true", help="점의 픽셀 좌표를 터미널에 출력")
    args = ap.parse_args()

    model_path = Path(args.model) if args.model else POSE_MODEL
    if not model_path.is_file():
        raise SystemExit(f"{model_path} 가 없어요. --model 로 pose 모델 경로를 알려 주세요.")
    print(f"모델: {model_path}")
    model = YOLO(str(model_path))
    if model.task != "pose":
        raise SystemExit(f"이 모델은 pose 모델이 아니에요(task={model.task}). --model 로 pose 모델을 지정해 주세요.")
    print(f"클래스: {model.names}")
    class_name = args.class_name.lower()
    if class_name and class_name not in [str(n).lower() for n in model.names.values()]:
        print(f"주의: 모델에 '{args.class_name}' 클래스가 없어서 모든 클래스에 점을 표시해요.")
        class_name = ""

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
    fps, last = 0.0, time.monotonic()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("영상을 못 받았어요.")
                break
            result = model(frame, **kwargs)[0]
            cars = car_points(result, model.names, class_name, args.kpt_conf)
            if args.print:
                for _, _, front, back in cars:
                    if front and back:
                        print(f"앞 ({front[0]:.0f}, {front[1]:.0f})  뒤 ({back[0]:.0f}, {back[1]:.0f})  "
                              f"방향 {heading_deg(front, back):+.0f}도")

            now = time.monotonic()
            dt, last = now - last, now
            if dt > 0:
                fps = 0.9 * fps + 0.1 / dt if fps else 1.0 / dt
            view = draw(frame, cars)
            cv2.putText(view, f"FPS {fps:.0f}  Car {len(cars)}", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow("live_pose", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                name = time.strftime("pose_%m%d_%H%M%S.jpg")
                cv2.imwrite(name, view)
                print(f"저장: {name}")
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
