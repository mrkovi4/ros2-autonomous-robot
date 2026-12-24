"""
Scored run: replay the recorded route, check every pedestal with the camera, deliver objects.

Starts the lidar, diff_drive, gripper, vision (frame mode) and mission. mission starts
navigation itself on START. What to take is set in ~/mission.yaml (mission.targets), which
overrides config/base_diff.yaml. The robot.service autostart must be disabled.

  ros2 launch my_robot mission.launch.py vision_port:=8080
"""

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from my_robot.launch_util import lidar_params, mission_config, robot_config, share


def nodes(context):
    vision_port = int(LaunchConfiguration('vision_port').perform(context))
    cfg = robot_config()
    extra = mission_config()  # overrides base_diff.yaml
    # camera starts paused, mission enables it at the pedestals
    cam = {'port': vision_port, 'learn': 'frame', 'max_fps': 4.0, 'start_paused': True}
    return [
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(share('launch', 'lidar.launch.py'))
        ),
        Node(
            package='my_robot',
            executable='diff_drive',
            name='diff_drive',
            output='screen',
            parameters=[cfg],
        ),
        Node(
            package='my_robot',
            executable='gripper',
            name='gripper',
            output='screen',
            parameters=[cfg] + extra,
        ),
        Node(
            package='my_robot',
            executable='vision',
            name='vision',
            output='screen',
            parameters=[cam] + extra,
        ),
        TimerAction(
            period=3.0,
            actions=[
                Node(
                    package='my_robot',
                    executable='mission',
                    name='mission',
                    output='screen',
                    parameters=[lidar_params()] + extra,
                )
            ],
        ),
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument('vision_port', default_value='0'),
            OpaqueFunction(function=nodes),
        ]
    )
