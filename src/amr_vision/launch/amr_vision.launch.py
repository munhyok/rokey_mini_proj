import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('amr_vision')
    default_config = os.path.join(pkg_share, 'config', 'amr_vision.yaml')

    return LaunchDescription([
        DeclareLaunchArgument(
            'robot_namespace',
            default_value='/robot4',
            description='TurtleBot4 ROS 2 namespace (e.g. /robot4)',
        ),
        DeclareLaunchArgument(
            'use_compressed',
            default_value='false',
            description='Subscribe to compressed OAK-D RGB topic to reduce Wi-Fi latency',
        ),
        DeclareLaunchArgument(
            'conf_threshold',
            default_value='0.40',
            description='YOLO confidence threshold',
        ),
        Node(
            package='amr_vision',
            executable='amr_vision_node',
            name='amr_vision_node',
            output='screen',
            parameters=[
                default_config,
                {
                    'robot_namespace': LaunchConfiguration('robot_namespace'),
                    'use_compressed': LaunchConfiguration('use_compressed'),
                    'conf_threshold': LaunchConfiguration('conf_threshold'),
                },
            ],
        ),
    ])
