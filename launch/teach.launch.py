"""
Route recording for the test run.

Starts the lidar, diff_drive, gamepad, gripper, vision (labels objects at the pedestals) and
teach. teach starts navigation on START, so the robot can be placed freely before that.
Result: ~/teach.yaml.

  ros2 launch my_robot teach.launch.py vision_port:=8080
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

from my_robot.launch_util import BODY_KEYS, lidar_params, mission_config, robot_config, share


def nodes(context):
    vision_port = int(LaunchConfiguration('vision_port').perform(context))
    cfg = robot_config()
    extra = mission_config()  # overrides base_diff.yaml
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
        Node(package='joy', executable='joy_node', name='joy_node', output='screen'),
        Node(
            package='my_robot',
            executable='joy_to_twist',
            name='joy_to_twist',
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
            executable='joy_gripper',
            name='joy_gripper',
            output='screen',
            parameters=[cfg],
        ),
        # 3 fps, the VMX can't do more together with SLAM
        Node(
            package='my_robot',
            executable='vision',
            name='vision',
            output='screen',
            parameters=[{'port': vision_port, 'learn': 'frame', 'max_fps': 3.0}] + extra,
        ),
        # same lidar conversion as cover_all, body size for the tight turn warning
        TimerAction(
            period=3.0,
            actions=[
                Node(
                    package='my_robot',
                    executable='teach',
                    name='teach',
                    output='screen',
                    parameters=[lidar_params(BODY_KEYS)],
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
