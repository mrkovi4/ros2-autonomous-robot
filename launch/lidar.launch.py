"""
YDLIDAR driver without the extra static TF.

The stock ydlidar_launch.py also publishes a base_link -> laser_frame TF that doesn't match our
mounting (nav.launch publishes the real one from base_diff.yaml). Two TFs for the same link make
SLAM flip between them and smear the map, so only the driver is started here.

Uses the driver's params/ydlidar.yaml (or the first .yaml in that folder).

  ros2 launch my_robot lidar.launch.py params_file:=/path/to/X4.yaml
"""

import glob
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def nodes(context):
    f = LaunchConfiguration('params_file').perform(context)
    if not f:
        pdir = os.path.join(get_package_share_directory('ydlidar_ros2_driver'), 'params')
        f = os.path.join(pdir, 'ydlidar.yaml')
        if not os.path.exists(f):
            found = sorted(glob.glob(os.path.join(pdir, '*.yaml')))
            if not found:
                raise RuntimeError(f'нет настроек лидара в {pdir}: укажи params_file:=...')
            f = found[0]
    return [
        LogInfo(msg=f'лидар: настройки {f}'),
        Node(
            package='ydlidar_ros2_driver',
            executable='ydlidar_ros2_driver_node',
            name='ydlidar_ros2_driver_node',
            output='screen',
            emulate_tty=True,
            parameters=[f],
        ),
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                'params_file',
                default_value='',
                description='настройки лидара (пусто = как у ydlidar_launch.py)',
            ),
            OpaqueFunction(function=nodes),
        ]
    )
