"""PC에서 실행: 웹캠, 웹캠 인식(A), 좌표 변환(B), 임무 판단(C)."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    robot = LaunchConfiguration('robot')
    params = PathJoinSubstitution([FindPackageShare('rc_car_system'), 'config', 'params.yaml'])
    return LaunchDescription([
        DeclareLaunchArgument('robot', default_value='robot4'),
        DeclareLaunchArgument('device_id', default_value='0', description='웹캠 번호'),
        DeclareLaunchArgument('map_yaml', default_value='',
                              description='maps/map.yaml 절대 경로. 맵 밖 좌표를 거를 때 사용'),
        Node(package='webcam_pubsub', executable='2_0_a_image_publisher', output='screen',
             parameters=[{'device_id': ParameterValue(
                 LaunchConfiguration('device_id'), value_type=int)}]),
        Node(package='rc_car_system', executable='webcam_vision_node', output='screen',
             parameters=[params]),
        Node(package='rc_car_system', executable='map_webcam_sync_node', output='screen',
             parameters=[params, {'robot_ns': ['/', robot], 'map_yaml': ParameterValue(
                 LaunchConfiguration('map_yaml'), value_type=str)}],
             remappings=[('/tf', ['/', robot, '/tf']),
                         ('/tf_static', ['/', robot, '/tf_static'])]),
        Node(package='mission_manager', executable='mission_manager_node', output='screen',
             parameters=[params, {'dock_status_topic': ['/', robot, '/dock_status']}]),
    ])
