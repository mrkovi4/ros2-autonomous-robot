"""
Field coverage run in one command; also used by the autostart service.

Starts the lidar, diff_drive and cover_all. cover_all waits for START and then launches
nav.launch.py itself (fresh odometry and SLAM), so the map begins at the start pose.
The Studica driver runs separately (it needs sudo), see autostart/.

Run settings go to ~/mission.yaml, which overrides config/base_diff.yaml:
    cover_all:
      ros__parameters:
        field: [1.2, 0.75, 3.6, 0.54]   # forward, back, left, right to the field walls, m
        time_limit: 400.0

  ros2 launch my_robot competition.launch.py
"""

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

from my_robot.launch_util import mission_config, robot_config, share


def generate_launch_description():
    cfg = robot_config()
    return LaunchDescription(
        [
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
            # cover_all starts navigation on START (nav_on_start); delayed 3 s so the lidar is
            # spinning
            TimerAction(
                period=3.0,
                actions=[
                    Node(
                        package='my_robot',
                        executable='cover_all',
                        name='cover_all',
                        output='screen',
                        parameters=[cfg, {'wait_start': True, 'nav_on_start': True}]
                        + mission_config(),
                    )
                ],
            ),
        ]
    )
