import json
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy
import yaml

TARGET = 'rc_car'
DUMMY = 'dummy'

# 웹캠 보정: 직접 보정한 파일이 있으면 그것을, 없으면 패키지에 든 테이프 7점 보정을 씀
USER_CALIB = Path('~/.ros/rc_car_homography.json').expanduser()
BUNDLED_CALIB = Path(get_package_share_directory('rc_car_system')) / 'config/webcam_homography.json'

USER_LENS = Path('~/.ros/webcam_lens.json').expanduser()  # calibrate_lens 가 만든 렌즈 값

# 영상은 밀린 프레임을 버리고 최신 1장만
IMAGE_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
SENSOR_QOS = qos_profile_sensor_data


def best_target(msg):
    """검출 배열에서 신뢰도가 가장 높은 rc_car. RC카는 1대이므로 하나만 고른다."""
    cars = [(r.hypothesis.score, d) for d in msg.detections for r in d.results
            if r.hypothesis.class_id == TARGET]
    return max(cars, key=lambda c: c[0])[1] if cars else None


def load_homography(path, lens_path):
    """(H, 왜곡을 펴는 함수). 렌즈 값이 있으면 보정점을 먼저 펴고 H 를 다시 구한다. 없으면 (H, None)."""
    if not path.is_file():
        return None, None
    data = yaml.safe_load(path.read_text())
    if data.get('H') is None:
        return None, None
    H, points = np.array(data['H'], dtype=float).reshape(3, 3), data.get('points')
    if not points or not lens_path.is_file():
        return H, None
    lens = json.loads(lens_path.read_text())
    K, dist = np.array(lens['K']), np.array(lens['dist'])

    def undistort(pixels):
        src = np.array(pixels, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.undistortPoints(src, K, dist, P=K).reshape(-1, 2)

    H, _ = cv2.findHomography(undistort([p['pixel'] for p in points]),
                              np.array([p['map'] for p in points], dtype=np.float64), 0)
    return H, undistort


def stamp_sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def run(node_class, executor=None):
    rclpy.init()
    node = node_class()
    try:
        rclpy.spin(node, executor=executor() if executor else None)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():  # Ctrl+C 로 종료되는 중에 난 예외만 무시
            raise
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
