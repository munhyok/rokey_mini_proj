"""Quick RGB-only YOLO confidence checker for /robot4/oakd/rgb/image_raw/compressed."""

import argparse
import time

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image
from ultralytics import YOLO


DEFAULT_MODEL_PATH = (
    '/home/hv-04/Desktop/Mini_project/amr_version/yolo_package/weights/yolo26s_best.pt'
)


class AmrConfidenceChecker(Node):
    """Subscribes to OAK-D compressed RGB and logs/displays YOLO detections."""

    def __init__(
        self,
        topic: str,
        model_path: str,
        conf: float,
        show_gui: bool,
    ) -> None:
        super().__init__('amr_confidence_checker')
        self._bridge = CvBridge()
        self._model = YOLO(model_path)
        self._conf = conf
        self._show_gui = show_gui
        self._last_log = 0.0
        self._frame_count = 0
        self._fps_t0 = time.monotonic()

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        self.create_subscription(CompressedImage, topic, self._cb, qos)
        self._debug_pub = self.create_publisher(Image, '/rc_car/debug_image', qos)

        self.get_logger().info(
            f'Confidence checker started | topic={topic} | model={model_path} | conf={conf}'
        )

    def _cb(self, msg: CompressedImage) -> None:
        bgr = self._bridge.compressed_imgmsg_to_cv2(msg, desired_encoding='bgr8')
        t0 = time.monotonic()
        res = self._model.predict(bgr, conf=self._conf, verbose=False)[0]
        infer_ms = (time.monotonic() - t0) * 1000.0

        self._frame_count += 1
        now = time.monotonic()
        fps = self._frame_count / max(1e-6, now - self._fps_t0)
        if now - self._fps_t0 >= 2.0:
            self._frame_count = 0
            self._fps_t0 = now

        detections = []
        vis = bgr.copy()
        if res.boxes is not None:
            for box in res.boxes:
                cls_id = int(box.cls[0].item())
                cls_name = res.names.get(cls_id, str(cls_id))
                score = float(box.conf[0].item())
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                h = y2 - y1
                detections.append((cls_name, score, h))

                color = (0, 255, 0) if cls_name == 'rc_car' else (0, 165, 255)
                cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.putText(
                    vis,
                    f'{cls_name} {score:.2f} h={h:.0f}px',
                    (int(x1), max(20, int(y1) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )

        if now - self._last_log >= 0.5:
            self._last_log = now
            if detections:
                summary = ', '.join(
                    f'{c}: {s:.3f} (h={h:.0f}px)' for c, s, h in detections
                )
            else:
                summary = 'NONE'
            self.get_logger().info(
                f'[{bgr.shape[1]}x{bgr.shape[0]}] {fps:.1f} FPS | {infer_ms:.1f}ms | {summary}'
            )

        debug_msg = self._bridge.cv2_to_imgmsg(vis, encoding='bgr8')
        debug_msg.header = msg.header
        self._debug_pub.publish(debug_msg)

        if self._show_gui:
            cv2.imshow('AMR OAK-D Confidence Check (q to quit)', vis)
            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                rclpy.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--topic', default='/robot4/oakd/rgb/image_raw/compressed'
    )
    parser.add_argument('--model', default=DEFAULT_MODEL_PATH)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--no-gui', action='store_true')
    args, _ = parser.parse_known_args()

    rclpy.init()
    node = AmrConfidenceChecker(
        topic=args.topic,
        model_path=args.model,
        conf=args.conf,
        show_gui=not args.no_gui,
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
