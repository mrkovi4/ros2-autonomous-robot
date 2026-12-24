#!/usr/bin/env python3
"""
Gamepad -> /cmd_vel for the tank base.

Hold L1 (deadman) to drive, R1 for fast mode. Left stick: forward/back and turn, right stick: turn.

  ros2 run joy joy_node
  ros2 run my_robot joy_to_twist
"""
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import Joy


class JoyToTwist(Node):
    def __init__(self):
        super().__init__('joy_to_twist')
        self.declare_parameter('max_speed', 0.20)  # m/s
        self.declare_parameter('max_turn', 0.6)  # rad/s; faster turns smear the SLAM map
        self.declare_parameter('fast_speed', 0.45)
        self.declare_parameter('fast_turn', 1.2)
        # Logitech F310 in X mode
        self.declare_parameter('deadman', 4)  # L1
        self.declare_parameter('turbo', 5)  # R1
        self.declare_parameter('axis_x', 1)
        self.declare_parameter('axis_side', 0)
        self.declare_parameter('axis_turn', 3)
        self.declare_parameter('deadzone', 0.08)
        self.pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(Joy, '/joy', self.joy_cb, 10)
        self.was_active = False
        g = self.param
        self.get_logger().info(
            f'joy_to_twist: держи L1 (кнопка {g("deadman")}); стик вбок = поворот; R1 — быстро'
        )

    def param(self, name):
        return self.get_parameter(name).value

    def axis(self, msg, i):
        if i < 0 or i >= len(msg.axes):
            return 0.0
        v = float(msg.axes[i])
        return 0.0 if abs(v) < self.get_parameter('deadzone').value else v

    def button(self, msg, i):
        return 0 <= i < len(msg.buttons) and msg.buttons[i] == 1

    def joy_cb(self, msg):
        g = self.param
        if not self.button(msg, g('deadman')):
            if self.was_active:  # send one stop after L1 is released
                self.pub.publish(Twist())
                self.was_active = False
            return
        self.was_active = True
        fast = self.button(msg, g('turbo'))
        v_max = g('fast_speed') if fast else g('max_speed')
        w_max = g('fast_turn') if fast else g('max_turn')
        cmd = Twist()
        cmd.linear.x = self.axis(msg, g('axis_x')) * v_max
        side = self.axis(msg, g('axis_side'))
        turn = self.axis(msg, g('axis_turn'))
        # either stick can turn, use the one deflected more
        t = turn if abs(turn) >= abs(side) else side
        cmd.angular.z = t * w_max
        self.pub.publish(cmd)


def main():
    rclpy.init()
    node = JoyToTwist()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.pub.publish(Twist())
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
