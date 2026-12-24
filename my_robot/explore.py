#!/usr/bin/env python3
"""
ROS node for the autonomous tasks: search and collect, or marker tour.

Built on the cover_all node (START button, LEDs, navigation on START, planner thread), with a
task core instead of plain coverage:
  task:=search   search_core.SearchCollect, objects from /vision/objects
  task:=markers  marker_core.MarkerTour, ArUco sightings from /vision/markers

Task parameters are prefixed with "task.", e.g. task.targets:="['red']", task.order:="[2, 1, 3]".
Gripper state comes from /gripper/state, commands go to /gripper/cmd (including camera tilt).

  ros2 launch my_robot explore.launch.py task:=search
"""
import json
import signal

import rclpy
from std_msgs.msg import String

from my_robot.cover_all import CoverAll, _sigterm
from my_robot.marker_core import MarkerTour
from my_robot.search_core import SearchCollect

TASKS = {'search': SearchCollect, 'markers': MarkerTour}


class Explore(CoverAll):
    def __init__(self):
        super().__init__('explore')
        self.grip_pub = self.create_publisher(String, '/gripper/cmd', 10)
        self.create_subscription(String, '/gripper/state', self.grip_cb, 10)
        self.create_subscription(String, '/vision/objects', self.objects_cb, 10)
        self.create_subscription(String, '/vision/markers', self.markers_cb, 10)
        self.get_logger().info(f'explore: задача {self.param("task")}')

    def declare_extra_parameters(self):
        self.declare_parameter('task', 'search')
        task = TASKS.get(self.param('task'), SearchCollect)
        for k, v in task.defaults.items():
            # empty lists can't be typed as ROS parameters
            self.declare_parameter('task.' + k, v if v != [] else [''] if k == 'targets' else [0])

    def task_params(self):
        task = TASKS.get(self.param('task'), SearchCollect)
        prm = {}
        for k in task.defaults:
            v = self.param('task.' + k)
            if isinstance(v, (list, tuple)):
                v = [x for x in v if x not in ('', 0)] if k in ('targets', 'order') else list(v)
            prm[k] = v
        return prm

    def make_core(self):
        task = TASKS.get(self.param('task'))
        if task is None:
            self.get_logger().error(f'нет такой задачи: {self.param("task")} (search / markers)')
            task = SearchCollect
        return task(dict(self.prm), self.task_params())

    def grip_cb(self, msg):
        self.core.grip_state = msg.data

    def objects_cb(self, msg):
        if self.started:
            self.core.feed_objects(json.loads(msg.data))

    def markers_cb(self, msg):
        if self.started:
            self.core.feed_markers(json.loads(msg.data))

    def after_step(self, t):
        for c in self.core.take_cmds():
            self.grip_pub.publish(String(data=c))
            self.get_logger().info(f'захват: {c}')


def main():
    signal.signal(signal.SIGTERM, _sigterm)
    rclpy.init()
    node = Explore()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.stop_nav()
        except Exception:
            pass
        try:
            node.publish(0.0, 0.0, 0.0)
            node.grip_pub.publish(String(data='stop'))
        except Exception:
            pass
        try:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except (KeyboardInterrupt, Exception):
            pass


if __name__ == '__main__':
    main()
