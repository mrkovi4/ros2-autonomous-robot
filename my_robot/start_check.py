#!/usr/bin/env python3
"""
Start pose helper: compare the current scan with the start scan from teach.yaml.

Green blinks when the robot is within 2 cm / 1.5 deg of the recorded start, red blinks otherwise
and the log says how to move it. Both LEDs on: no reference scan or the match is unreliable.
Needs only the Studica driver and the lidar.

  ros2 run my_robot start_check --ros-args --params-file config/base_diff.yaml
"""
import math
import os

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool

try:
    from my_robot.geom import parse_body_mask, robot_scan
    from my_robot.scan_match import hint, icp
    from my_robot.teach_core import TeachRecorder, scan_to_points
except ImportError:
    from geom import parse_body_mask, robot_scan
    from scan_match import hint, icp
    from teach_core import TeachRecorder, scan_to_points


class StartCheck(Node):
    def __init__(self):
        super().__init__(
            'cover_all'
        )  # same name as cover_all to reuse its lidar parameters from base_diff.yaml
        self.declare_parameter('file', '~/teach.yaml')
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('front_offset', 180.0)
        self.declare_parameter('scan_mirror', True)
        self.declare_parameter('body_mask', [0.0])
        self.declare_parameter('laser_x', 0.0)
        self.declare_parameter('laser_y', 0.0)
        self.declare_parameter('tol_xy', 0.02)  # m
        self.declare_parameter('tol_deg', 1.5)  # deg
        g = self.param
        path = os.path.expanduser(g('file'))
        self.ref = None
        try:
            d = TeachRecorder.load(path)
            if d.get('start_scan'):
                self.ref = np.array(d['start_scan'], float)
        except FileNotFoundError:
            pass
        if self.ref is None:
            self.get_logger().error(f'нет стартового скана в {path} — сначала запись (teach)')
        self.body = parse_body_mask(g('body_mask'))
        self.scans = []
        self.state = 'none'
        self.blink = 0
        self.green = self.create_publisher(Bool, '/green_led/cmd', 10)
        self.red = self.create_publisher(Bool, '/red_led/cmd', 10)
        self.create_subscription(LaserScan, g('scan_topic'), self.scan_cb, qos_profile_sensor_data)
        self.create_timer(0.5, self.check)
        self.create_timer(0.1, self.leds)

    def param(self, name):
        return self.get_parameter(name).value

    def scan_cb(self, msg):
        g = self.param
        a_r, r = robot_scan(msg, math.radians(g('front_offset')), g('scan_mirror'), self.body)
        self.scans = (self.scans + [scan_to_points(a_r, r, g('laser_x'), g('laser_y'))])[-3:]

    def check(self):
        if self.ref is None or not self.scans:
            self.state = 'none'
            return
        cur = np.vstack(self.scans)  # last 3 scans, denser and more stable
        off, q = icp(self.ref, cur)
        ok, text = hint(
            off, self.get_parameter('tol_xy').value, self.get_parameter('tol_deg').value
        )
        if q['weak'] or q['inliers'] < 0.5:
            self.state = 'none'
            self.get_logger().warn(
                f'не могу сравнить надёжно ({q}) — робот не в том углу?', throttle_duration_sec=2.0
            )
            return
        self.state = 'ok' if ok else 'move'
        self.get_logger().info(text, throttle_duration_sec=1.0)

    def leds(self):
        self.blink = (self.blink + 1) % 10
        on = self.blink < 5
        if self.state == 'ok':
            self.green.publish(Bool(data=on))
            self.red.publish(Bool(data=False))
        elif self.state == 'move':
            self.green.publish(Bool(data=False))
            self.red.publish(Bool(data=on))
        else:
            self.green.publish(Bool(data=True))
            self.red.publish(Bool(data=True))


def main():
    rclpy.init()
    node = StartCheck()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.green.publish(Bool(data=False))
            node.red.publish(Bool(data=False))
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
