"""
Navigation stack: lidar TF, odometry, scan filter and slam_toolbox.

All numbers come from config/base_diff.yaml. The Studica driver, lidar and motors run
separately. part:=robot / part:=laptop split the stack for the laptop setup (robot: TF + odom,
laptop: scan_filter + SLAM).

  ros2 launch my_robot nav.launch.py slam:=false   # odometry only
"""

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from my_robot.launch_util import robot_config, share


def nodes(context):
    cfg = robot_config()
    with open(cfg) as f:
        tf = (yaml.safe_load(f) or {}).get('laser_tf', {})
    tf = tf.get(
        'ros__parameters', tf
    )  # values live under ros__parameters
    laser_frame = LaunchConfiguration('laser_frame').perform(context)
    part = LaunchConfiguration('part').perform(context)

    def num(key, default):
        return str(float(tf.get(key, default)))

    out = []
    if part in ('all', 'robot'):
        out += [
            # Lidar mounting from base_diff.yaml (laser_tf). pitch = 180 deg because the lidar is
            # mounted
            # upside down; must match scan_mirror/front_offset.
            Node(
                package='tf2_ros',
                executable='static_transform_publisher',
                name='laser_tf',
                arguments=[
                    '--x',
                    num('x', 0.0),
                    '--y',
                    num('y', 0.0),
                    '--z',
                    num('z', 0.15),
                    '--roll',
                    num('roll', 0.0),
                    '--pitch',
                    num('pitch', 3.14159265),
                    '--yaw',
                    num('yaw', 0.0),
                    '--frame-id',
                    'base_link',
                    '--child-frame-id',
                    laser_frame,
                ],
            ),
            Node(
                package='my_robot',
                executable='odom',
                name='odom',
                output='screen',
                parameters=[cfg],
            ),
        ]
    if part in ('all', 'laptop'):
        out += [
            Node(
                package='my_robot',
                executable='scan_filter',
                name='scan_filter',
                output='screen',
                parameters=[cfg],
            ),
            Node(
                package='slam_toolbox',
                executable='async_slam_toolbox_node',
                name='slam_toolbox',
                output='screen',
                parameters=[share('config', 'slam.yaml')],
                condition=IfCondition(LaunchConfiguration('slam')),
            ),
        ]
    return out


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument('laser_frame', default_value='laser_frame'),
            DeclareLaunchArgument('slam', default_value='true'),
            DeclareLaunchArgument('part', default_value='all'),  # all / robot / laptop
            OpaqueFunction(function=nodes),
        ]
    )
