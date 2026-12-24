import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class DataPublisher(Node):
    """Publishes periodic status messages to a data topic."""

    def __init__(self) -> None:
        super().__init__('data_publisher')

        self.declare_parameter('topic', '/webcam/data')
        topic = str(self.get_parameter('topic').value)

        self.publisher_ = self.create_publisher(String, topic, 10)
        self.timer = self.create_timer(1.0, self.timer_callback)
        self.count = 0
        self.get_logger().info(f'Publishing data messages to {topic}')

    def timer_callback(self) -> None:
        msg = String()
        msg.data = f'Webcam data packet #{self.count}'
        self.publisher_.publish(msg)
        self.get_logger().info(f'Published: "{msg.data}"')
        self.count += 1


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DataPublisher()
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
