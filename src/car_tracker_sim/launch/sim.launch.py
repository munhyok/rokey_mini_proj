import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    pkg_sim = get_package_share_directory('car_tracker_sim')
    pkg_tb4_gz = get_package_share_directory('turtlebot4_gz_bringup')
    pkg_tb4_desc = get_package_share_directory('turtlebot4_description')
    pkg_irobot_desc = get_package_share_directory('irobot_create_description')
    pkg_irobot_gz = get_package_share_directory('irobot_create_gz_bringup')
    pkg_tb4_gui = get_package_share_directory('turtlebot4_gz_gui_plugins')
    pkg_irobot_gui = get_package_share_directory('irobot_create_gz_plugins')
    pkg_ros_gz_sim = get_package_share_directory('ros_gz_sim')

    gz_resource_path = SetEnvironmentVariable(
        name='GZ_SIM_RESOURCE_PATH',
        value=':'.join([
            os.path.join(pkg_sim, 'models'),
            os.path.join(pkg_sim, 'worlds'),
            os.path.join(pkg_tb4_gz, 'worlds'),
            os.path.join(pkg_irobot_gz, 'worlds'),
            str(Path(pkg_tb4_desc).parent.resolve()),
            str(Path(pkg_irobot_desc).parent.resolve()),
        ]),
    )

    gz_gui_plugin_path = SetEnvironmentVariable(
        name='GZ_GUI_PLUGIN_PATH',
        value=':'.join([
            os.path.join(pkg_tb4_gui, 'lib'),
            os.path.join(pkg_irobot_gui, 'lib'),
        ]),
    )

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_ros_gz_sim, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={
            'gz_args': 'arena.sdf -r',
        }.items(),
    )

    clock_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='clock_bridge',
        arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock'],
        output='screen',
    )

    robot_spawn = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_tb4_gz, 'launch', 'turtlebot4_spawn.launch.py')
        ),
        launch_arguments={
            'namespace': 'robot4',
            'world': 'arena',
            'x': '-0.08',
            'y': '-0.01',
            'yaw': '2.80',
            'rviz': 'false',
        }.items(),
    )

    webcam_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        name='overhead_webcam_bridge',
        arguments=['/overhead_webcam/image@sensor_msgs/msg/Image[gz.msgs.Image'],
        remappings=[('/overhead_webcam/image', '/webcam/image_raw')],
        output='screen',
    )

    return LaunchDescription([
        gz_resource_path,
        gz_gui_plugin_path,
        gz_sim,
        clock_bridge,
        robot_spawn,
        webcam_bridge,
    ])
