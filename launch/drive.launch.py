"""
Manual driving and hardware checks: motors, gamepad, gripper, lidar, optional SLAM and camera.

The robot only moves while L1 is held. Start the Studica driver first.

  ros2 launch my_robot drive.launch.py                         # motors, gamepad, gripper, lidar
  ros2 launch my_robot drive.launch.py nav:=true               # + odometry and SLAM
  ros2 launch my_robot drive.launch.py nav:=true slam:=false   # + odometry only
  ros2 launch my_robot drive.launch.py vision_port:=8080       # + camera UI
  ros2 launch my_robot drive.launch.py lidar:=false gripper:=false

Navigation starts immediately here, so place the robot first; restart to reset the map.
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

from my_robot.launch_util import mission_config, robot_config, share


def nodes(context):
    def arg(name):
        return LaunchConfiguration(name).perform(context)

    def on(name):
        return arg(name).lower() in ('true', '1', 'yes')

    cfg = robot_config()
    extra = mission_config()
    out = [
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
    ]
    if on('gripper'):
        out += [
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
        ]
    if on('lidar'):
        out.append(
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(share('launch', 'lidar.launch.py'))
            )
        )
    if on('nav'):
        # 3 s delay so SLAM gets scans right away
        out.append(
            TimerAction(
                period=3.0,
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(share('launch', 'nav.launch.py')),
                        launch_arguments={'slam': arg('slam')}.items(),
                    )
                ],
            )
        )
    vision_port = int(arg('vision_port'))
    if vision_port > 0:
        out.append(
            Node(
                package='my_robot',
                executable='vision',
                name='vision',
                output='screen',
                parameters=[{'port': vision_port}] + extra,
            )
        )
    return out


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument('lidar', default_value='true'),
            DeclareLaunchArgument('nav', default_value='false', description='одометрия + SLAM'),
            DeclareLaunchArgument(
                'slam', default_value='true', description='с nav:=true: false = только одометрия'
            ),
            DeclareLaunchArgument('gripper', default_value='true'),
            DeclareLaunchArgument(
                'vision_port', default_value='0', description='8080 — камера со страницей'
            ),
            OpaqueFunction(function=nodes),
        ]
    )
