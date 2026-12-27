import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image


class WebcamImagePublisher(Node):
    """Publishes frames captured from a local webcam as sensor_msgs/Image."""

    def __init__(self) -> None:
        super().__init__('webcam_image_publisher')

        self.declare_parameter('device_id', 0)
        self.declare_parameter('fps', 30.0)
        self.declare_parameter('width', 1280)
        self.declare_parameter('height', 720)
        self.declare_parameter('topic', '/webcam/image_raw')
        self.declare_parameter('frame_id', 'webcam_frame')

        device_id = int(self.get_parameter('device_id').value)
        fps = float(self.get_parameter('fps').value)
        width = int(self.get_parameter('width').value)
        height = int(self.get_parameter('height').value)
        topic = str(self.get_parameter('topic').value)
        self.frame_id = str(self.get_parameter('frame_id').value)

        self.publisher_ = self.create_publisher(Image, topic, 10)
        self.compressed_pub_ = self.create_publisher(CompressedImage, f'{topic}/compressed', 10)
        self.cap = cv2.VideoCapture(device_id)

        if not self.cap.isOpened():
            self.get_logger().error(f'Failed to open webcam device /dev/video{device_id}')
            raise RuntimeError(f'Cannot open webcam device {device_id}')

        # MJPG: 비압축(YUYV)은 USB 대역폭 때문에 1280x720 에서 FPS가 크게 떨어짐
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        # 해상도가 다르면 웹캠 보정(H)이 틀어지므로 다른 크기로는 실행하지 않음
        ret, frame = self.cap.read()
        size = (frame.shape[1], frame.shape[0]) if ret else None
        if size != (width, height):
            self.cap.release()
            raise RuntimeError(
                f'웹캠 해상도가 {width}x{height} 이어야 하는데 {size} 입니다. '
                '카메라 지원 해상도를 확인하세요 (v4l2-ctl --list-formats-ext).')

        period = 1.0 / max(fps, 1.0)
        self.timer = self.create_timer(period, self.timer_callback)
        self.frame_count = 0
        self.get_logger().info(
            f'Publishing webcam (/dev/video{device_id}) frames to {topic} at {fps:.1f} Hz'
        )

    def timer_callback(self) -> None:
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().warning('Failed to read frame from webcam')
            return

        stamp = self.get_clock().now().to_msg()
        if self.publisher_.get_subscription_count() > 0:
            msg = Image()
            msg.header.stamp = stamp
            msg.header.frame_id = self.frame_id
            msg.height, msg.width = frame.shape[:2]
            channels = frame.shape[2] if frame.ndim == 3 else 1
            msg.encoding = 'bgr8' if channels == 3 else 'mono8'
            msg.is_bigendian = 0
            msg.step = msg.width * channels
            msg.data = frame.tobytes()
            self.publisher_.publish(msg)

        if self.compressed_pub_.get_subscription_count() > 0:
            ok, enc = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                cmsg = CompressedImage()
                cmsg.header.stamp = stamp
                cmsg.header.frame_id = self.frame_id
                cmsg.format = 'jpeg'
                cmsg.data = enc.tobytes()
                self.compressed_pub_.publish(cmsg)

        self.frame_count += 1
        if self.frame_count % 30 == 0:
            h, w = frame.shape[:2]
            self.get_logger().info(f'Published frame #{self.frame_count} ({w}x{h})')

    def destroy_node(self) -> bool:
        if hasattr(self, 'cap') and self.cap is not None and self.cap.isOpened():
            self.cap.release()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = WebcamImagePublisher()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
