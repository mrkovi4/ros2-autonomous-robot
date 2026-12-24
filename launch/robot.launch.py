"""
Robot side of the split setup: hardware nodes only, the brain runs on the laptop.

Starts the lidar, diff_drive, gripper, vision, the lidar TF and odometry (nav part:=robot).
Run laptop.launch.py on the laptop with the same mode. The robot.service autostart must be
disabled.

  ros2 launch my_robot robot.launch.py mode:=teach
  ros2 launch my_robot robot.launch.py mode:=mission vision_port:=8080
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from my_robot.launch_util import mission_config, robot_config, share


def nodes(context):
    mode = LaunchConfiguration('mode').perform(context)
    vision_port = int(LaunchConfiguration('vision_port').perform(context))
    cfg = robot_config()
    extra = mission_config()
    # camera: paused for mission (enabled at the pedestals), 3 fps while recording
    cam = {'max_fps': 4.0, 'start_paused': True} if mode == 'mission' else {'max_fps': 3.0}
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
            parameters=[dict(cam, port=vision_port, learn='frame')] + extra,
        ),
        # lidar TF and odometry run all the time and are reset from the laptop via /odom/reset
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(share('launch', 'nav.launch.py')),
            launch_arguments={'part': 'robot'}.items(),
        ),
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument('mode', default_value='mission'),  # mission / teach
            DeclareLaunchArgument('vision_port', default_value='0'),
            OpaqueFunction(function=nodes),
        ]
    )
