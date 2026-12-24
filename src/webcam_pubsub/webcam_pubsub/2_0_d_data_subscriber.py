import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class DataSubscriber(Node):
    """Subscribes to periodic status messages from the data topic."""

    def __init__(self) -> None:
        super().__init__('data_subscriber')

        self.declare_parameter('topic', '/webcam/data')
        topic = str(self.get_parameter('topic').value)

        self.subscription = self.create_subscription(
            String,
            topic,
            self.listener_callback,
            10,
        )
        self.get_logger().info(f'Subscribed to data topic: {topic}')

    def listener_callback(self, msg: String) -> None:
        self.get_logger().info(f'Received: "{msg.data}"')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DataSubscriber()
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
