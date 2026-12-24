import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image


class WebcamImageSubscriber(Node):
    """Subscribes to sensor_msgs/Image frames and optionally displays them."""

    def __init__(self) -> None:
        super().__init__('webcam_image_subscriber')

        self.declare_parameter('topic', '/webcam/image_raw')
        self.declare_parameter('show_image', True)

        topic = str(self.get_parameter('topic').value)
        self.show_image = bool(self.get_parameter('show_image').value)
        self.frame_count = 0

        self.subscription = self.create_subscription(
            Image,
            topic,
            self.image_callback,
            10,
        )
        self.get_logger().info(f'Subscribed to image topic: {topic}')

    def image_callback(self, msg: Image) -> None:
        self.frame_count += 1
        if self.frame_count % 30 == 1:
            self.get_logger().info(
                f'Received image #{self.frame_count}: {msg.width}x{msg.height} ({msg.encoding})'
            )

        if not self.show_image:
            return

        channels = 3 if msg.encoding in ('bgr8', 'rgb8') else 1
        frame = np.frombuffer(msg.data, dtype=np.uint8)
        expected_size = msg.height * msg.width * channels
        if frame.size < expected_size:
            self.get_logger().warning('Received incomplete image buffer')
            return

        frame = frame[:expected_size].reshape((msg.height, msg.width, channels))
        if msg.encoding == 'rgb8':
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        try:
            cv2.imshow('Webcam Image', frame)
            cv2.waitKey(1)
        except cv2.error as exc:
            self.get_logger().warning(f'Disabling display (cv2.imshow failed): {exc}')
            self.show_image = False

    def destroy_node(self) -> bool:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WebcamImageSubscriber()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
