"""
Helpers shared by the launch files.

  robot_config()       path to config/base_diff.yaml
  mission_config()     [~/mission.yaml] if it exists (overrides base_diff.yaml)
  lidar_params(extra)  lidar-to-robot parameters from the cover_all section, plus `extra` keys,
                       so recording, replay and coverage use the same conversion
  section(name)        all parameters of one section of base_diff.yaml
"""

import os

import yaml
from ament_index_python.packages import get_package_share_directory

LIDAR_KEYS = ('front_offset', 'scan_mirror', 'body_mask', 'laser_x', 'laser_y')
BODY_KEYS = ('half_length', 'half_width', 'rear_length')


def share(*parts):
    return os.path.join(get_package_share_directory('my_robot'), *parts)


def robot_config():
    return share('config', 'base_diff.yaml')


def mission_config():
    mission = os.path.expanduser('~/mission.yaml')
    return [mission] if os.path.exists(mission) else []


def section(name):
    with open(robot_config()) as f:
        return (yaml.safe_load(f) or {}).get(name, {}).get('ros__parameters', {})


def lidar_params(extra=()):
    cover = section('cover_all')
    return {k: cover[k] for k in LIDAR_KEYS + tuple(extra) if k in cover}
