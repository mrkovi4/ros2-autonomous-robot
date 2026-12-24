"""
Laptop side of the split setup, used when the VMX can't run SLAM; the robot runs robot.launch.py.

teach or mission run here in split mode: on START they launch scan_filter + SLAM
(nav.launch part:=laptop) and reset the robot odometry via /odom/reset.
~/teach.yaml and ~/mission.yaml are read from the laptop's home directory. The laptop must stay
on the robot's Wi-Fi: diff_drive stops the motors after 0.3 s without commands.

  ros2 launch my_robot laptop.launch.py mode:=teach
  ros2 launch my_robot laptop.launch.py mode:=mission
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from my_robot.launch_util import BODY_KEYS, lidar_params, mission_config, robot_config


def nodes(context):
    mode = LaunchConfiguration('mode').perform(context)
    cfg = robot_config()
    if mode == 'teach':
        prm = dict(lidar_params(BODY_KEYS), split=True)  # body size for the tight turn warning
        return [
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
                executable='joy_gripper',
                name='joy_gripper',
                output='screen',
                parameters=[cfg],
            ),
            Node(
                package='my_robot',
                executable='teach',
                name='teach',
                output='screen',
                parameters=[prm],
            ),
        ]
    prm = dict(lidar_params(), split=True)
    return [
        Node(
            package='my_robot',
            executable='mission',
            name='mission',
            output='screen',
            parameters=[prm] + mission_config(),
        )
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument('mode', default_value='mission'),  # mission / teach
            OpaqueFunction(function=nodes),
        ]
    )
