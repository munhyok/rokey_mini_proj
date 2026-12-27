"""로봇(또는 시험 중에는 PC)에서 실행: 로봇 인식(A+B), 주행(D). 실제로 로봇이 움직인다."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    robot = LaunchConfiguration('robot')
    params = PathJoinSubstitution([FindPackageShare('rc_car_system'), 'config', 'params.yaml'])
    return LaunchDescription([
        DeclareLaunchArgument('robot', default_value='robot4'),
        Node(package='amr_vision', executable='amr_vision_node', output='screen',
             parameters=[params, {'robot_namespace': ['/', robot]}]),
        Node(package='rc_car_system', executable='amr_controller_node', output='screen',
             parameters=[params, {'robot_ns': ['/', robot]}],
             remappings=[('/tf', ['/', robot, '/tf']),
                         ('/tf_static', ['/', robot, '/tf_static'])]),
    ])
