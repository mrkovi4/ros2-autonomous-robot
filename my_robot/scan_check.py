#!/usr/bin/env python3
"""
Check the lidar -> robot frame conversion and find the body mask.

Prints the nearest obstacle once a second as FRONT / LEFT / RIGHT / BACK. Put a hand next to the
robot: left/right swapped -> flip scan_mirror, front/back swapped -> change front_offset.

  ros2 run my_robot scan_check

Body mask search: clear at least 40 cm around the robot and run
  ros2 run my_robot scan_check --ros-args -p dump:=true -p body_mask:="[0.0]"
It prints the sectors where the lidar sees the robot itself and a ready body_mask string.
"""
import math

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from my_robot.geom import apply_body_mask, parse_body_mask, robot_angles


class ScanCheck(Node):
    def __init__(self):
        super().__init__('scan_check')
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('front_offset', 180.0)
        self.declare_parameter('scan_mirror', True)
        self.declare_parameter('min_range', 0.12)
        self.declare_parameter('dump', False)
        # m; closer points count as body. The lidar is at the front, so the rear is 0.37-0.43 m
        # away.
        self.declare_parameter('dump_range', 0.47)
        self.declare_parameter('body_mask', [104.0, -157.0, 0.30])
        self.body = parse_body_mask(self.get_parameter('body_mask').value)
        self.close_min = None  # dump: max range seen per degree
        self.create_subscription(
            LaserScan, self.get_parameter('scan_topic').value, self.cb, qos_profile_sensor_data
        )
        self.last = 0.0

    def cb(self, msg):
        t = self.get_clock().now().nanoseconds / 1e9
        if t - self.last < 1.0:
            return
        self.last = t
        off = math.radians(self.get_parameter('front_offset').value)
        mirror = self.get_parameter('scan_mirror').value
        a_r = robot_angles(msg, off, mirror)
        r = apply_body_mask(a_r, msg.ranges, self.body)
        if self.get_parameter('dump').value:
            self.dump(a_r, r)
            return
        ok = np.isfinite(r) & (r > self.get_parameter('min_range').value)
        if not ok.any():
            self.get_logger().info('нет точек')
            return
        k = int(np.argmin(np.where(ok, r, np.inf)))
        deg = math.degrees(a_r[k])
        if abs(deg) <= 45:
            word = 'СПЕРЕДИ'
        elif 45 < deg <= 135:
            word = 'СЛЕВА'
        elif -135 <= deg < -45:
            word = 'СПРАВА'
        else:
            word = 'СЗАДИ'
        self.get_logger().info(f'ближайшее: {word:8s} угол {deg:+6.1f}°  дальность {r[k]:.2f} м')

    def dump(self, a_r, r):
        """Accumulate body points per degree and print the sectors."""
        lim = self.get_parameter('dump_range').value
        # YDLIDAR returns 0.0 for no echo, that is not the body
        close = np.isfinite(r) & (r < lim) & (r > self.get_parameter('min_range').value)
        deg = np.round(np.degrees(a_r)).astype(int)
        if self.close_min is None:
            self.close_min = {}
        for d, rr in zip(deg[close].tolist(), r[close].tolist()):
            self.close_min[d] = max(self.close_min.get(d, 0.0), rr)
        if not self.close_min:
            self.get_logger().info(f'ближе {lim} м ничего нет — корпус лидар не видит')
            return
        ds = sorted(self.close_min)
        sectors = []
        for d in ds:
            if sectors and d - sectors[-1][1] <= 3:
                sectors[-1][1] = d
                sectors[-1][2] = max(sectors[-1][2], self.close_min[d])
            else:
                sectors.append([d, d, self.close_min[d]])
        # merge a sector that crosses +-180
        if len(sectors) > 1 and sectors[0][0] <= -178 and sectors[-1][1] >= 178:
            first = sectors.pop(0)
            sectors[-1][1] = first[1]
            sectors[-1][2] = max(sectors[-1][2], first[2])
        txt = ', '.join(f'от {a:+d}° до {b:+d}° (до {m:.2f} м)' for a, b, m in sectors)
        mask = []
        for a, b, m in sectors:
            mask += [float(a - 3), float(b + 3), round(m + 0.03, 2)]
        self.get_logger().info(f'корпус: {txt}')
        self.get_logger().info('body_mask:="' + str(mask) + '"')


def main():
    rclpy.init()
    node = ScanCheck()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
