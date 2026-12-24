#!/usr/bin/env python3
"""
Differential drive for the DSK2026 base: /cmd_vel -> left (M0) and right (M1) motor commands.

The base has four parallel omni wheels, two of them driven, so it can only drive forward/back and
turn in place. linear.y is ignored.

  left  = v - w * track / 2
  right = v + w * track / 2

Wheel speeds are divided by max_speed (m/s at command 1.0) and lifted above the motor dead zone.

Calibration (results go to config/base_diff.yaml, section diff_drive):
  1. linear.x = 0.15 must drive forward; flip left_sign / right_sign for a wheel that spins back.
  2. angular.z = 0.5 must turn counter-clockwise; otherwise swap left_topic and right_topic.
  3. With max_speed = 1.0 send linear.x = 0.3 for 3 s and measure distance d: max_speed = d / 0.9.

  ros2 run my_robot diff_drive
"""
import math

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from std_msgs.msg import Float64


class DiffDrive(Node):
    def __init__(self):
        super().__init__('diff_drive')
        self.declare_parameter('left_topic', '/titan0/m_0/cmd')
        self.declare_parameter('right_topic', '/titan0/m_1/cmd')
        self.declare_parameter('left_sign', 1.0)
        self.declare_parameter('right_sign', -1.0)
        self.declare_parameter('track', 0.38)  # m, wheel track
        self.declare_parameter('max_speed', 1.0)  # m/s at motor command 1.0
        self.declare_parameter('dead_zone', 0.16)  # fraction of full power
        self.declare_parameter('zero_band', 0.02)
        self.declare_parameter('timeout', 0.3)  # s without commands -> stop
        g = self.param
        self.pub_l = self.create_publisher(Float64, g('left_topic'), 10)
        self.pub_r = self.create_publisher(Float64, g('right_topic'), 10)
        self.create_subscription(Twist, '/cmd_vel', self.cmd_cb, 10)
        self.last_cmd = Twist()
        self.last_time = self.get_clock().now()
        self.warned_vy = False
        self.create_timer(0.02, self.tick)
        self.get_logger().info(
            f'diff_drive: L={g("left_topic")} R={g("right_topic")} '
            f'колея {g("track")} м (боком не ездит: linear.y игнорируется)'
        )

    def param(self, name):
        return self.get_parameter(name).value

    def cmd_cb(self, msg):
        self.last_cmd = msg
        self.last_time = self.get_clock().now()
        if abs(msg.linear.y) > 0.01 and not self.warned_vy:
            self.warned_vy = True
            self.get_logger().warn(
                'пришёл linear.y (езда боком) — танк так не умеет, игнорирую. '
                'Для геймпада: поворот должен идти в angular.z'
            )

    def tick(self):
        g = self.param
        dt = (self.get_clock().now() - self.last_time).nanoseconds / 1e9
        if dt > g('timeout'):  # watchdog
            self.last_cmd = Twist()
        v = self.last_cmd.linear.x
        w = self.last_cmd.angular.z
        half = g('track') / 2.0
        left = (v - w * half) / g('max_speed')
        right = (v + w * half) / g('max_speed')
        # Scale both sides together so the arc stays the same when one side saturates.
        m = max(abs(left), abs(right), 1.0)
        left, right = left / m, right / m
        self.send(self.pub_l, g('left_sign') * self.comp(left))
        self.send(self.pub_r, g('right_sign') * self.comp(right))

    def comp(self, w):
        """Map a [-1, 1] command onto [dead_zone, 1]; values below zero_band give 0."""
        dead = self.get_parameter('dead_zone').value
        if abs(w) < self.get_parameter('zero_band').value:
            return 0.0
        return math.copysign(dead + min(abs(w), 1.0) * (1.0 - dead), w)

    def send(self, pub, value):
        m = Float64()
        m.data = max(-1.0, min(1.0, float(value)))
        pub.publish(m)

    def stop(self):
        self.send(self.pub_l, 0.0)
        self.send(self.pub_r, 0.0)


def main():
    rclpy.init()
    node = DiffDrive()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.stop()
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
