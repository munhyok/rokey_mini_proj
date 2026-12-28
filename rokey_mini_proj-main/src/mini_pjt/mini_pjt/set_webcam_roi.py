"""Interactive tool to select the map floor ROI polygon on the USB webcam."""

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import yaml


PARAMS_FILE = (
    Path(__file__).resolve().parents[2]
    / 'amr_mission'
    / 'config'
    / 'mission_params.yaml'
)


def find_usb_webcam() -> str:
    v4l_root = Path('/sys/class/video4linux')
    if v4l_root.exists():
        candidates = sorted(
            v4l_root.glob('video*'),
            key=lambda p: int(p.name.replace('video', ''))
            if p.name.replace('video', '').isdigit()
            else 999,
        )
        for dev in candidates:
            name_file = dev / 'name'
            name = name_file.read_text(errors='ignore').strip() if name_file.exists() else ''
            if 'HP Wide Vision' in name:
                continue
            dev_path = f'/dev/{dev.name}'
            cap = cv2.VideoCapture(dev_path)
            ok = cap.isOpened()
            cap.release()
            if ok:
                return dev_path
    return '/dev/video0'


def main() -> None:
    dev = find_usb_webcam()
    cap = cv2.VideoCapture(dev)
    if not cap.isOpened():
        raise RuntimeError(f'Failed to open webcam: {dev}')

    points: List[Tuple[int, int]] = []
    win = 'Click Map ROI Corners (s=Save, r=Reset, q=Quit)'

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    print(f'Opened {dev}. Click >=3 corners of the map floor, then press "s" to save.')

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        vis = frame.copy()

        for idx, pt in enumerate(points):
            cv2.circle(vis, pt, 5, (0, 255, 255), -1)
            cv2.putText(vis, str(idx + 1), (pt[0] + 6, pt[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
        if len(points) >= 2:
            cv2.polylines(vis, [np.array(points, dtype=np.int32)], isClosed=len(points) >= 3, color=(255, 255, 0), thickness=2)

        cv2.putText(
            vis,
            f'Points: {len(points)} | Left-click=Add | s=Save | r=Reset | q=Quit',
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )
        cv2.imshow(win, vis)
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            break
        if key == ord('r'):
            points.clear()
        if key == ord('s') and len(points) >= 3:
            norm = []
            for px, py in points:
                norm.extend([round(px / float(w), 4), round(py / float(h), 4)])
            data = yaml.safe_load(PARAMS_FILE.read_text()) if PARAMS_FILE.exists() else {}
            data.setdefault('webcam_vision_node', {}).setdefault('ros__parameters', {})[
                'roi_polygon'
            ] = norm
            PARAMS_FILE.write_text(yaml.safe_dump(data, sort_keys=False))
            print(f'Saved roi_polygon={norm} to {PARAMS_FILE}')
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
