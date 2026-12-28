import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('amr_mission')
    params_file = os.path.join(pkg_share, 'config', 'mission_params.yaml')

    return LaunchDescription([
        DeclareLaunchArgument('robot_namespace', default_value='/robot4'),
        DeclareLaunchArgument('use_compressed', default_value='true'),
        DeclareLaunchArgument('video_source', default_value='auto'),
        DeclareLaunchArgument('use_webcam_topic', default_value='false'),
        DeclareLaunchArgument('webcam_topic', default_value='/webcam/image_raw'),
        Node(
            package='mini_pjt',
            executable='webcam_vision_node',
            name='webcam_vision_node',
            output='screen',
            parameters=[
                params_file,
                {
                    'use_ros_topic': LaunchConfiguration('use_webcam_topic'),
                    'image_topic': LaunchConfiguration('webcam_topic'),
                    'video_source': LaunchConfiguration('video_source'),
                    'conf_threshold': 0.70,
                },
            ],
        ),
        Node(
            package='mini_pjt',
            executable='amr_vision_node',
            name='amr_vision_node',
            output='screen',
            parameters=[{
                'robot_namespace': LaunchConfiguration('robot_namespace'),
                'use_compressed': LaunchConfiguration('use_compressed'),
                'conf_threshold': 0.40,
            }],
        ),
        Node(
            package='amr_mission',
            executable='mission_manager_node',
            name='mission_manager_node',
            output='screen',
            parameters=[params_file],
        ),
        Node(
            package='amr_mission',
            executable='amr_controller_node',
            name='amr_controller_node',
            output='screen',
            parameters=[
                params_file,
                {
                    'robot_namespace': LaunchConfiguration('robot_namespace'),
                    'sim_mode': False,
                },
            ],
        ),
    ])
