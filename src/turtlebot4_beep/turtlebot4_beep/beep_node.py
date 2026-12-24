import time
import rclpy
from rclpy.node import Node
from builtin_interfaces.msg import Duration
from irobot_create_msgs.msg import AudioNote, AudioNoteVector


class CmdAudioPublisher(Node):
    def __init__(self, robot_name: str = "robot4", duration_sec: float = 4.0):
        super().__init__("cmd_audio_publisher")

        topic = f"{robot_name}/cmd_audio"
        self.publisher_ = self.create_publisher(AudioNoteVector, topic, 10)

        self.start_time = time.monotonic()
        self.duration_sec = duration_sec

        # -r 1 (1Hz)에 대응
        self.timer = self.create_timer(1.0, self.publish_audio)
        # 시작 직후 1회 즉시 발행하려면 아래 줄 유지
        self.publish_audio()

    def build_message(self) -> AudioNoteVector:
        msg = AudioNoteVector()
        msg.header.frame_id = ""
        msg.append = False

        pattern = [
            (880, 0, 300_000_000),
            (440, 0, 300_000_000),
            (880, 0, 300_000_000),
            (440, 0, 300_000_000),
        ]

        notes = []
        for freq, sec, nanosec in pattern:
            note = AudioNote()
            note.frequency = freq
            note.max_runtime = Duration(sec=sec, nanosec=nanosec)
            notes.append(note)

        msg.notes = notes
        return msg

    def publish_audio(self) -> None:
        if time.monotonic() - self.start_time >= self.duration_sec:
            self.timer.cancel()
            raise SystemExit(0)

        msg = self.build_message()
        self.publisher_.publish(msg)
        self.get_logger().info(f"Published AudioNoteVector to {self.publisher_.topic_name}")


def main(args=None) -> None:
    rclpy.init(args=args)
    # robot<n> 부분을 실제 로봇 이름(예: "robot0", "robot1")으로 변경하세요.
    node = CmdAudioPublisher(robot_name="robot4", duration_sec=4.0)
    try:
        rclpy.spin(node)
    except SystemExit:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()