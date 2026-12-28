import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('amr_mission')
    params_file = os.path.join(pkg_share, 'config', 'mission_params.yaml')

    return LaunchDescription([
        Node(
            package='amr_mission',
            executable='sim_environment_node',
            name='sim_environment_node',
            output='screen',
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
            parameters=[params_file, {'sim_mode': True}],
        ),
    ])
