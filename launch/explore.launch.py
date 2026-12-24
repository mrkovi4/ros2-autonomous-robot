"""
Autonomous tasks without a recorded route: search and collect, or a marker tour.

Starts the lidar, diff_drive, gripper, vision and the explore node. explore waits for START and
then starts navigation itself, explores the field with the coverage planner and runs the task.
Robot parameters are the cover_all section of base_diff.yaml; task settings can be put in
~/mission.yaml under `explore` (task.targets, task.order, ...).

  ros2 launch my_robot explore.launch.py task:=search targets:=red,blue
  ros2 launch my_robot explore.launch.py task:=markers vision_port:=8080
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

from my_robot.launch_util import mission_config, robot_config, section, share


def nodes(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    task = arg('task')
    targets = [t.strip() for t in arg('targets').split(',') if t.strip()]
    cfg = robot_config()
    extra = mission_config()
    prm = dict(section('cover_all'), task=task, wait_start=True, nav_on_start=True)
    if targets:
        prm['task.targets'] = targets
    # camera runs all the time: colors for search, ArUco for markers
    cam = {'port': int(arg('vision_port')), 'max_fps': 5.0, 'colors': ','.join(targets)}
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
        # delayed 3 s so the lidar is spinning
        TimerAction(
            period=3.0,
            actions=[
                Node(
                    package='my_robot',
                    executable='explore',
                    name='explore',
                    output='screen',
                    parameters=[prm] + extra,
                )
            ],
        ),
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument('task', default_value='search', description='search / markers'),
            DeclareLaunchArgument(
                'targets', default_value='', description='colors to collect, e.g. red,blue'
            ),
            DeclareLaunchArgument('vision_port', default_value='0'),
            OpaqueFunction(function=nodes),
        ]
    )
