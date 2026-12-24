from datetime import datetime
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Dict, Optional, Tuple

from PyQt5.QtCore import QLibraryInfo, QObject, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)
import cv2
import numpy as np

# Prevent opencv-python's bundled Qt plugins from overriding system PyQt5 plugins
os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = QLibraryInfo.location(QLibraryInfo.PluginsPath)
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image


IMAGE_TYPES = {
    'sensor_msgs/msg/Image': Image,
    'sensor_msgs/msg/CompressedImage': CompressedImage,
}


def decode_raw_image(msg: Image) -> Optional[np.ndarray]:
    """Convert a sensor_msgs/Image message into a BGR uint8 OpenCV image."""
    height = int(msg.height)
    width = int(msg.width)
    if height <= 0 or width <= 0:
        return None

    encoding = msg.encoding.lower()

    if encoding in ('bgr8', 'rgb8'):
        channels = 3
        raw = np.frombuffer(msg.data, dtype=np.uint8)
        row_bytes = width * channels
        step = max(int(msg.step), row_bytes)
        if raw.size < height * step:
            return None
        img = raw[: height * step].reshape((height, step))[:, :row_bytes].reshape(
            (height, width, channels)
        )
        if encoding == 'rgb8':
            return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img.copy()

    if encoding in ('bgra8', 'rgba8'):
        channels = 4
        raw = np.frombuffer(msg.data, dtype=np.uint8)
        row_bytes = width * channels
        step = max(int(msg.step), row_bytes)
        if raw.size < height * step:
            return None
        img = raw[: height * step].reshape((height, step))[:, :row_bytes].reshape(
            (height, width, channels)
        )
        code = cv2.COLOR_BGRA2BGR if encoding == 'bgra8' else cv2.COLOR_RGBA2BGR
        return cv2.cvtColor(img, code)

    if encoding in ('mono8', '8uc1'):
        raw = np.frombuffer(msg.data, dtype=np.uint8)
        step = max(int(msg.step), width)
        if raw.size < height * step:
            return None
        img = raw[: height * step].reshape((height, step))[:, :width]
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    if encoding in ('16uc1', 'mono16'):
        raw = np.frombuffer(msg.data, dtype=np.uint16)
        step_elems = max(int(msg.step) // 2, width)
        if raw.size < height * step_elems:
            return None
        img = raw[: height * step_elems].reshape((height, step_elems))[:, :width]
        return normalize_depth_to_bgr(img.astype(np.float32))

    if encoding == '32fc1':
        raw = np.frombuffer(msg.data, dtype=np.float32)
        step_elems = max(int(msg.step) // 4, width)
        if raw.size < height * step_elems:
            return None
        img = raw[: height * step_elems].reshape((height, step_elems))[:, :width]
        return normalize_depth_to_bgr(img)

    return None


def normalize_depth_to_bgr(depth: np.ndarray) -> np.ndarray:
    """Normalize a 2D depth array into a displayable BGR image."""
    valid = np.isfinite(depth) & (depth > 0)
    if not np.any(valid):
        return np.zeros((depth.shape[0], depth.shape[1], 3), dtype=np.uint8)

    min_val = float(np.min(depth[valid]))
    max_val = float(np.max(depth[valid]))
    if max_val <= min_val:
        norm = np.zeros_like(depth, dtype=np.uint8)
    else:
        scaled = np.clip((depth - min_val) / (max_val - min_val), 0.0, 1.0)
        norm = (scaled * 255.0).astype(np.uint8)
        norm[~valid] = 0

    return cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)


def decode_compressed_image(msg: CompressedImage) -> Optional[np.ndarray]:
    """Decode a sensor_msgs/CompressedImage message into a BGR uint8 image."""
    buf = np.frombuffer(msg.data, dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


class RosSignalBridge(QObject):
    """Qt signal bridge to pass decoded frames safely from rclpy to GUI."""

    frame_received = pyqtSignal(object, str)


class ImageViewerNode(Node):
    """ROS2 node that discovers image topics and subscribes to the selected one."""

    def __init__(self, bridge: RosSignalBridge) -> None:
        super().__init__('rqt_image_viewer_saver')
        self.bridge = bridge
        self.current_sub = None
        self.current_topic = ''
        self.qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

    def list_image_topics(self) -> Dict[str, str]:
        """Return a mapping of topic_name -> msg_type for available image topics."""
        topics: Dict[str, str] = {}
        for name, types in self.get_topic_names_and_types():
            for msg_type in types:
                if msg_type in IMAGE_TYPES:
                    topics[name] = msg_type
                    break
        return dict(sorted(topics.items()))

    def subscribe_topic(self, topic_name: str, msg_type: str) -> None:
        """Switch subscription to the specified image topic."""
        if self.current_sub is not None:
            self.destroy_subscription(self.current_sub)
            self.current_sub = None
            self.current_topic = ''

        if not topic_name or msg_type not in IMAGE_TYPES:
            return

        msg_cls = IMAGE_TYPES[msg_type]
        if msg_cls is Image:
            self.current_sub = self.create_subscription(
                Image,
                topic_name,
                self._raw_callback,
                self.qos,
            )
        else:
            self.current_sub = self.create_subscription(
                CompressedImage,
                topic_name,
                self._compressed_callback,
                self.qos,
            )
        self.current_topic = topic_name
        self.get_logger().info(f'Subscribed to {topic_name} [{msg_type}]')

    def _raw_callback(self, msg: Image) -> None:
        frame = decode_raw_image(msg)
        if frame is not None:
            info = f'{msg.width}x{msg.height} ({msg.encoding})'
            self.bridge.frame_received.emit(frame, info)

    def _compressed_callback(self, msg: CompressedImage) -> None:
        frame = decode_compressed_image(msg)
        if frame is not None:
            h, w = frame.shape[:2]
            info = f'{w}x{h} (compressed: {msg.format})'
            self.bridge.frame_received.emit(frame, info)


class ImageViewerWindow(QMainWindow):
    """rqt-style main window for viewing ROS2 image topics and saving snapshots."""

    def __init__(self, node: ImageViewerNode, bridge: RosSignalBridge) -> None:
        super().__init__()
        self.node = node
        self.bridge = bridge

        self.topic_map: Dict[str, str] = {}
        self.current_frame: Optional[np.ndarray] = None
        self.current_info: str = ''
        self.paused = False
        self.frame_count = 0
        self.last_fps_time = time.monotonic()
        self.fps = 0.0
        self.save_dir = Path.home() / 'saved_images'
        self.video_dir = Path.home() / 'saved_videos'
        self.recording = False
        self.video_writer: Optional[cv2.VideoWriter] = None
        self.record_size: Optional[Tuple[int, int]] = None
        self.record_path: Optional[Path] = None
        self.record_start_time = 0.0
        self.recorded_frames = 0

        self.setWindowTitle('ROS2 Image Viewer & Saver')
        self.resize(960, 680)

        self._build_ui()
        self.bridge.frame_received.connect(self._on_frame_received)

        # Initial topic scan and periodic auto-refresh if empty
        self.refresh_topics()
        self.topic_timer = QTimer(self)
        self.topic_timer.timeout.connect(self._auto_refresh_if_needed)
        self.topic_timer.start(2000)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # Top toolbar (rqt style)
        toolbar = QHBoxLayout()
        toolbar.addWidget(QLabel('Topic:'))

        self.topic_combo = QComboBox()
        self.topic_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.topic_combo.currentIndexChanged.connect(self._on_topic_selected)
        toolbar.addWidget(self.topic_combo)

        self.refresh_btn = QPushButton('Refresh')
        self.refresh_btn.clicked.connect(self.refresh_topics)
        toolbar.addWidget(self.refresh_btn)

        self.pause_btn = QPushButton('Pause')
        self.pause_btn.setCheckable(True)
        self.pause_btn.toggled.connect(self._on_pause_toggled)
        toolbar.addWidget(self.pause_btn)

        self.save_btn = QPushButton('Save Image')
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self._save_quick)
        toolbar.addWidget(self.save_btn)

        self.save_as_btn = QPushButton('Save As...')
        self.save_as_btn.setEnabled(False)
        self.save_as_btn.clicked.connect(self._save_as)
        toolbar.addWidget(self.save_as_btn)

        self.record_btn = QPushButton('Record')
        self.record_btn.setCheckable(True)
        self.record_btn.setEnabled(False)
        self.record_btn.toggled.connect(self._on_record_toggled)
        toolbar.addWidget(self.record_btn)

        layout.addLayout(toolbar)

        # Image display area
        self.image_label = QLabel('Select an image topic to start viewing')
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(320, 240)
        self.image_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.image_label.setStyleSheet(
            'background-color: #1e1e1e; color: #cccccc; border: 1px solid #444;'
        )
        layout.addWidget(self.image_label)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage('Ready - No topic selected')

    def refresh_topics(self) -> None:
        """Scan ROS2 graph for image topics and update the dropdown."""
        topics = self.node.list_image_topics()
        prev_topic = self.topic_combo.currentData()

        self.topic_combo.blockSignals(True)
        self.topic_combo.clear()
        self.topic_combo.addItem('-- Select Image Topic --', '')

        self.topic_map = topics
        selected_index = 0
        for idx, (name, msg_type) in enumerate(topics.items(), start=1):
            short_type = msg_type.split('/')[-1]
            self.topic_combo.addItem(f'{name}  [{short_type}]', name)
            if name == prev_topic:
                selected_index = idx

        self.topic_combo.setCurrentIndex(selected_index)
        self.topic_combo.blockSignals(False)

        if selected_index == 0 and prev_topic:
            self.node.subscribe_topic('', '')

        if not topics:
            self.status_bar.showMessage('No image topics found. Click Refresh after starting a publisher.')
        elif selected_index == 0:
            self.status_bar.showMessage(f'Found {len(topics)} image topic(s). Select one from the dropdown.')

    def _auto_refresh_if_needed(self) -> None:
        if self.topic_combo.count() <= 1:
            self.refresh_topics()

    def _on_topic_selected(self, index: int) -> None:
        if self.recording:
            self._stop_recording()
        topic_name = self.topic_combo.itemData(index)
        if not topic_name:
            self.node.subscribe_topic('', '')
            self.current_frame = None
            self.save_btn.setEnabled(False)
            self.save_as_btn.setEnabled(False)
            self.record_btn.setEnabled(False)
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText('Select an image topic to start viewing')
            self.status_bar.showMessage('No topic selected')
            return

        msg_type = self.topic_map.get(topic_name, '')
        self.frame_count = 0
        self.last_fps_time = time.monotonic()
        self.fps = 0.0
        self.node.subscribe_topic(topic_name, msg_type)
        self.status_bar.showMessage(f'Waiting for frames on {topic_name}...')

    def _on_pause_toggled(self, checked: bool) -> None:
        self.paused = checked
        self.pause_btn.setText('Resume' if checked else 'Pause')
        if checked:
            self.status_bar.showMessage(
                f'Paused | {self.node.current_topic} | {self.current_info}'
            )

    def _on_frame_received(self, frame: np.ndarray, info: str) -> None:
        if self.paused:
            return

        self.current_frame = frame
        self.current_info = info
        self.save_btn.setEnabled(True)
        self.save_as_btn.setEnabled(True)
        self.record_btn.setEnabled(True)

        if self.recording and self.video_writer is not None:
            frame_to_write = frame
            if self.record_size is not None:
                h, w = frame.shape[:2]
                if (w, h) != self.record_size:
                    frame_to_write = cv2.resize(frame, self.record_size)
            self.video_writer.write(frame_to_write)
            self.recorded_frames += 1

        self.frame_count += 1
        now = time.monotonic()
        elapsed = now - self.last_fps_time
        if elapsed >= 1.0:
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.last_fps_time = now

        self._render_frame(frame)
        status = f'Topic: {self.node.current_topic} | {info} | {self.fps:.1f} FPS'
        if self.recording:
            rec_sec = int(now - self.record_start_time)
            status = f'[REC {rec_sec // 60:02d}:{rec_sec % 60:02d} | {self.recorded_frames} frames] {status}'
        self.status_bar.showMessage(status)

    def _render_frame(self, frame: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        q_img = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        pixmap = QPixmap.fromImage(q_img)
        scaled = pixmap.scaled(
            self.image_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.image_label.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.current_frame is not None:
            self._render_frame(self.current_frame)

    def _default_filename(self) -> Tuple[Path, str]:
        topic_slug = self.node.current_topic.strip('/').replace('/', '_') or 'image'
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
        return self.save_dir, f'{topic_slug}_{timestamp}.png'

    def _save_quick(self) -> None:
        if self.current_frame is None:
            return
        target_dir, filename = self._default_filename()
        target_dir.mkdir(parents=True, exist_ok=True)
        filepath = target_dir / filename
        if cv2.imwrite(str(filepath), self.current_frame):
            self.status_bar.showMessage(f'Saved image to: {filepath}')
        else:
            self.status_bar.showMessage(f'Failed to save image to: {filepath}')

    def _save_as(self) -> None:
        if self.current_frame is None:
            return
        target_dir, filename = self._default_filename()
        target_dir.mkdir(parents=True, exist_ok=True)
        initial_path = str(target_dir / filename)
        filepath, _ = QFileDialog.getSaveFileName(
            self,
            'Save Image',
            initial_path,
            'PNG Image (*.png);;JPEG Image (*.jpg *.jpeg);;All Files (*)',
        )
        if not filepath:
            return
        if cv2.imwrite(filepath, self.current_frame):
            self.save_dir = Path(filepath).parent
            self.status_bar.showMessage(f'Saved image to: {filepath}')
        else:
            self.status_bar.showMessage(f'Failed to save image to: {filepath}')

    def _on_record_toggled(self, checked: bool) -> None:
        if checked:
            self._start_recording()
        else:
            self._stop_recording()

    def _start_recording(self) -> None:
        if self.current_frame is None:
            self.record_btn.blockSignals(True)
            self.record_btn.setChecked(False)
            self.record_btn.blockSignals(False)
            return

        self.video_dir.mkdir(parents=True, exist_ok=True)
        topic_slug = self.node.current_topic.strip('/').replace('/', '_') or 'video'
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        h, w = self.current_frame.shape[:2]
        rec_fps = self.fps if self.fps >= 5.0 else 30.0

        mp4_path = self.video_dir / f'{topic_slug}_{timestamp}.mp4'
        writer = cv2.VideoWriter(
            str(mp4_path),
            cv2.VideoWriter_fourcc(*'mp4v'),
            rec_fps,
            (w, h),
        )
        record_path = mp4_path

        if not writer.isOpened():
            avi_path = self.video_dir / f'{topic_slug}_{timestamp}.avi'
            writer = cv2.VideoWriter(
                str(avi_path),
                cv2.VideoWriter_fourcc(*'MJPG'),
                rec_fps,
                (w, h),
            )
            record_path = avi_path

        if not writer.isOpened():
            self.record_btn.blockSignals(True)
            self.record_btn.setChecked(False)
            self.record_btn.blockSignals(False)
            self.status_bar.showMessage('Failed to start video recording (VideoWriter error)')
            return

        self.video_writer = writer
        self.record_size = (w, h)
        self.record_path = record_path
        self.record_start_time = time.monotonic()
        self.recorded_frames = 0
        self.recording = True

        self.record_btn.setText('Stop Rec')
        self.record_btn.setStyleSheet('background-color: #c62828; color: white; font-weight: bold;')
        self.status_bar.showMessage(f'Recording started: {record_path}')

    def _stop_recording(self) -> None:
        self.recording = False
        if self.video_writer is not None:
            self.video_writer.release()
            self.video_writer = None

        saved_path = self.record_path
        saved_frames = self.recorded_frames
        self.record_size = None
        self.record_path = None

        self.record_btn.blockSignals(True)
        self.record_btn.setChecked(False)
        self.record_btn.blockSignals(False)
        self.record_btn.setText('Record')
        self.record_btn.setStyleSheet('')

        if saved_path is not None:
            self.status_bar.showMessage(
                f'Saved video ({saved_frames} frames) to: {saved_path}'
            )

    def closeEvent(self, event) -> None:
        if self.recording:
            self._stop_recording()
        super().closeEvent(event)


def main(args=None) -> None:
    rclpy.init(args=args)
    bridge = RosSignalBridge()
    node = ImageViewerNode(bridge)

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    app = QApplication(sys.argv)
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    window = ImageViewerWindow(node, bridge)
    window.show()

    exit_code = 0
    try:
        exit_code = app.exec_()
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        spin_thread.join(timeout=1.0)

    sys.exit(exit_code)


if __name__ == '__main__':
    main()
