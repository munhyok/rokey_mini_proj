"""4-point interactive homography calibration tool (local USB or ROS 2 image topic + RViz Publish Point)."""

import argparse
from pathlib import Path
import queue
import sys
import threading
from typing import List, Optional, Tuple

import cv2
import numpy as np
import yaml

try:
    from mini_pjt.set_webcam_roi import find_usb_webcam
except ModuleNotFoundError:
    from set_webcam_roi import find_usb_webcam


PARAMS_FILE = (
    Path(__file__).resolve().parents[2]
    / 'amr_mission'
    / 'config'
    / 'mission_params.yaml'
)


def _grab_frames_from_ros_topic(
    topic: str, frame_queue: 'queue.Queue[np.ndarray]', stop_event: threading.Event
) -> None:
    from cv_bridge import CvBridge
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CompressedImage, Image

    def _spin() -> None:
        own_init = not rclpy.ok()
        if own_init:
            rclpy.init()
        bridge = CvBridge()
        node = Node('homography_topic_reader')
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        def _on_img(msg) -> None:
            if isinstance(msg, CompressedImage):
                bgr = bridge.compressed_imgmsg_to_cv2(msg, desired_encoding='bgr8')
            else:
                bgr = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            if frame_queue.full():
                try:
                    frame_queue.get_nowait()
                except queue.Empty:
                    pass
            frame_queue.put(bgr)

        msg_type = CompressedImage if topic.endswith('/compressed') else Image
        node.create_subscription(msg_type, topic, _on_img, qos)
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        try:
            while not stop_event.is_set() and rclpy.ok():
                executor.spin_once(timeout_sec=0.05)
        finally:
            executor.shutdown()
            node.destroy_node()
            if own_init and rclpy.ok():
                rclpy.shutdown()

    threading.Thread(target=_spin, daemon=True).start()


def _start_rviz_click_listener(click_queue: 'queue.Queue[Tuple[float, float]]') -> Optional[threading.Event]:
    try:
        from geometry_msgs.msg import PointStamped
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
    except ImportError:
        return None

    stop_event = threading.Event()

    def _spin() -> None:
        own_init = not rclpy.ok()
        if own_init:
            rclpy.init()
        node = Node('homography_click_listener')
        for topic in ('/clicked_point', '/robot4/clicked_point'):
            node.create_subscription(
                PointStamped,
                topic,
                lambda msg: click_queue.put((float(msg.point.x), float(msg.point.y))),
                10,
            )
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        try:
            while not stop_event.is_set() and rclpy.ok():
                executor.spin_once(timeout_sec=0.1)
        finally:
            executor.shutdown()
            node.destroy_node()
            if own_init and rclpy.ok():
                rclpy.shutdown()

    threading.Thread(target=_spin, daemon=True).start()
    return stop_event


def _start_stdin_reader(stdin_queue: 'queue.Queue[str]') -> None:
    def _read() -> None:
        for line in sys.stdin:
            stdin_queue.put(line.strip())

    threading.Thread(target=_read, daemon=True).start()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--topic',
        default='',
        help='Optional ROS 2 webcam topic (e.g. /webcam/image_raw). Empty = local USB webcam.',
    )
    args, _ = parser.parse_known_args()

    cap = None
    frame_queue: 'queue.Queue[np.ndarray]' = queue.Queue(maxsize=1)
    topic_stop = threading.Event()
    if args.topic:
        _grab_frames_from_ros_topic(args.topic, frame_queue, topic_stop)
        print(f'Subscribing to ROS topic {args.topic}. Waiting for image...')
    else:
        dev = find_usb_webcam()
        cap = cv2.VideoCapture(dev)
        if not cap.isOpened():
            raise RuntimeError(f'Failed to open webcam: {dev}')
        print(f'Opened {dev}. Click at least 4 floor points visible in RViz, then press Space/Enter.')

    img_pts: List[Tuple[int, int]] = []
    win = 'Click 4+ Floor Points (r=Reset, Space/Enter=Confirm, q=Quit)'

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            img_pts.append((x, y))

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    latest_frame = None
    while True:
        if cap is not None:
            ok, frame = cap.read()
            if ok:
                latest_frame = frame
        else:
            try:
                latest_frame = frame_queue.get(timeout=0.05)
            except queue.Empty:
                pass

        if latest_frame is None:
            if (cv2.waitKey(30) & 0xFF) == ord('q'):
                topic_stop.set()
                if cap is not None:
                    cap.release()
                cv2.destroyAllWindows()
                return
            continue

        vis = latest_frame.copy()
        for idx, pt in enumerate(img_pts):
            cv2.circle(vis, pt, 6, (0, 255, 0), -1)
            cv2.putText(vis, str(idx + 1), (pt[0] + 8, pt[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(
            vis,
            f'Points: {len(img_pts)} | Click>=4 | Space/Enter=Next | r=Reset | q=Quit',
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
        )
        cv2.imshow(win, vis)
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            topic_stop.set()
            if cap is not None:
                cap.release()
            cv2.destroyAllWindows()
            return
        if key == ord('r'):
            img_pts.clear()
        if key in (13, 32) and len(img_pts) >= 4:
            break

    topic_stop.set()
    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()

    click_queue: 'queue.Queue[Tuple[float, float]]' = queue.Queue()
    stdin_queue: 'queue.Queue[str]' = queue.Queue()
    stop_event = _start_rviz_click_listener(click_queue)
    _start_stdin_reader(stdin_queue)

    map_pts: List[Tuple[float, float]] = []
    print('\nRViz 상단 [Publish Point]로 각 점을 클릭하면 자동 입력됩니다 (직접 "x y" 입력도 가능):')
    try:
        for idx, (px, py) in enumerate(img_pts, start=1):
            while not click_queue.empty():
                click_queue.get_nowait()

            print(f'Point #{idx} (pixel=({px}, {py})) 대기 중... RViz Publish Point 클릭 또는 "x y" 입력:')
            while True:
                try:
                    mx, my = click_queue.get(timeout=0.1)
                    print(f'  -> RViz 자동 수신: x={mx:.3f}, y={my:.3f}')
                    map_pts.append((mx, my))
                    break
                except queue.Empty:
                    pass

                try:
                    raw = stdin_queue.get_nowait()
                    if raw:
                        x_str, y_str = raw.replace(',', ' ').split()[:2]
                        mx, my = float(x_str), float(y_str)
                        print(f'  -> 직접 입력: x={mx:.3f}, y={my:.3f}')
                        map_pts.append((mx, my))
                        break
                except queue.Empty:
                    pass
                except ValueError:
                    print('  잘못된 형식입니다. "x y" 형태로 다시 입력하세요:')
    finally:
        if stop_event is not None:
            stop_event.set()

    src = np.array(img_pts, dtype=np.float64)
    dst = np.array(map_pts, dtype=np.float64)
    H, _ = cv2.findHomography(src, dst)
    if H is None:
        raise RuntimeError('cv2.findHomography failed')

    h_list = [round(float(v), 8) for v in H.reshape(-1)]
    data = yaml.safe_load(PARAMS_FILE.read_text()) if PARAMS_FILE.exists() else {}
    data.setdefault('webcam_vision_node', {}).setdefault('ros__parameters', {})[
        'homography_matrix'
    ] = h_list
    PARAMS_FILE.write_text(yaml.safe_dump(data, sort_keys=False))
    print(f'Saved homography_matrix to {PARAMS_FILE}')


if __name__ == '__main__':
    main()
