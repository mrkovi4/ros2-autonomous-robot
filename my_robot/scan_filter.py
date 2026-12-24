#!/usr/bin/env python3
"""
Remove robot body points and empty beams from the scan: /scan -> /scan_filtered.

slam_toolbox would otherwise map the body as a wall moving with the robot.

The YDLIDAR returns 258-260 points per revolution, while slam_toolbox drops scans whose size
differs from the first one. With fixed_beams > 0 points are binned into that many equal sectors
(nearest point per sector). 240 beams = 1.5 deg per beam.

  ros2 run my_robot scan_filter
"""
import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from my_robot.geom import body_sectors, parse_body_mask, robot_angles


class ScanFilter(Node):
    def __init__(self):
        super().__init__('scan_filter')
        self.declare_parameter('in_topic', '/scan')
        self.declare_parameter('out_topic', '/scan_filtered')
        self.declare_parameter('front_offset', 180.0)
        self.declare_parameter('scan_mirror', True)
        self.declare_parameter('min_range', 0.12)
        self.declare_parameter('body_mask', [104.0, -157.0, 0.30])
        self.declare_parameter('fixed_beams', 240)
        g = self.param
        self.off = math.radians(g('front_offset'))
        self.mirror = g('scan_mirror')
        self.min_r = g('min_range')
        self.body = parse_body_mask(g('body_mask'))
        self.nb = int(g('fixed_beams'))
        self.mask = None  # per-sector beam masks, rebuilt when the scan layout changes
        self.key = None
        self.pub = self.create_publisher(LaserScan, g('out_topic'), qos_profile_sensor_data)
        self.create_subscription(LaserScan, g('in_topic'), self.cb, qos_profile_sensor_data)
        self.get_logger().info(f'scan_filter: маска корпуса {self.body}')

    def param(self, name):
        return self.get_parameter(name).value

    def build_mask(self, msg):
        n = len(msg.ranges)
        self.mask = body_sectors(robot_angles(msg, self.off, self.mirror), self.body)
        # output beam index for every input point
        if self.nb > 0:
            a_s = msg.angle_min + np.arange(n) * msg.angle_increment
            a_w = (a_s + math.pi) % (2 * math.pi)
            self.bins = np.minimum((a_w / (2 * math.pi / self.nb)).astype(np.int64), self.nb - 1)
        self.key = (n, msg.angle_min, msg.angle_increment)

    def cb(self, msg):
        key = (len(msg.ranges), msg.angle_min, msg.angle_increment)
        if self.mask is None or key != self.key:
            self.build_mask(msg)
        r = np.asarray(msg.ranges, dtype=np.float32)
        bad = ~np.isfinite(r) | (r <= self.min_r)
        for sec, rmax in self.mask:
            bad |= sec & (r <= rmax)
        r[bad] = np.inf
        out = LaserScan()
        out.header = msg.header
        out.range_min = msg.range_min
        out.range_max = msg.range_max
        out.scan_time = msg.scan_time
        if self.nb > 0:
            # rebin into fixed_beams beams from -pi to pi, keeping the nearest point
            fixed = np.full(self.nb, np.inf, dtype=np.float32)
            good = np.isfinite(r)
            np.minimum.at(fixed, self.bins[good], r[good])
            inc = 2 * math.pi / self.nb
            out.angle_min = -math.pi + inc / 2
            out.angle_increment = inc
            out.angle_max = out.angle_min + inc * (self.nb - 1)
            out.time_increment = (msg.scan_time / self.nb) if msg.scan_time > 0 else 0.0
            out.ranges = fixed.tolist()
            out.intensities = []
        else:
            out.angle_min = msg.angle_min
            out.angle_max = msg.angle_max
            out.angle_increment = msg.angle_increment
            out.time_increment = msg.time_increment
            out.ranges = r.tolist()
            out.intensities = msg.intensities
        self.pub.publish(out)


def main():
    rclpy.init()
    node = ScanFilter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
