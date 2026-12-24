#!/usr/bin/env python3
"""
Gamepad buttons -> gripper commands on /gripper/cmd. Runs alongside joy_to_twist.

D-pad up/down: lift up/down while held; left/right: open/close.
Buttons: 0 open, 1 close, 3 lift up, 2 lift down (hold). -1 disables a button.
With hold:=false a short press drives the lift to the limit switch.
Pressed button and axis numbers are logged; mapping lives in base_diff.yaml (joy_gripper).

  ros2 run my_robot joy_gripper
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy
from std_msgs.msg import String


class JoyGripper(Node):
    def __init__(self):
        super().__init__('joy_gripper')
        self.declare_parameter('btn_open', 0)
        self.declare_parameter('btn_close', 1)
        self.declare_parameter('btn_down', 2)
        self.declare_parameter('btn_up', 3)
        self.declare_parameter('hold', True)  # lift moves only while the button is held
        self.declare_parameter('axis_lift', 7)  # D-pad up/down (+1 = up), -1 = unused
        self.declare_parameter('axis_grip', 6)  # D-pad left/right (+1 = left = open)
        self.declare_parameter('lift_axis_dir', 1.0)  # -1 if D-pad up moves the lift down
        self.prev_ax = {}
        self.pub = self.create_publisher(String, '/gripper/cmd', 10)
        self.create_subscription(Joy, '/joy', self.cb, 10)
        self.prev = []
        g = self.param
        self.get_logger().info(
            f"joy_gripper: ВВЕРХ — кнопка {g('btn_up')} или крестовина вверх (ось"
            f" {g('axis_lift')}); ВНИЗ — кнопка {g('btn_down')} или крестовина вниз; разжать"
            f" {g('btn_open')}, сжать {g('btn_close')}. Жми кнопки — в логе их номера"
        )

    def param(self, name):
        return self.get_parameter(name).value

    def send(self, cmd):
        self.pub.publish(String(data=cmd))

    def cb(self, msg):
        b = list(msg.buttons)
        if len(self.prev) != len(b):
            self.prev = [0] * len(b)
        g = self.param
        actions = {
            g('btn_open'): 'open',
            g('btn_close'): 'close',
            g('btn_up'): 'up',
            g('btn_down'): 'down',
        }
        for i, (now, was) in enumerate(zip(b, self.prev)):
            cmd = actions.get(i)
            if now and not was:  # rising edge
                self.get_logger().info(f'кнопка {i}' + (f' -> {cmd}' if cmd else ''))
                if cmd:
                    self.send(cmd)
            elif was and not now and cmd in ('up', 'down') and g('hold'):
                self.send('stop')  # lift button released
        self.prev = b
        # D-pad axes give -1/0/+1; sticks and triggers (axes 0..5) are ignored
        ax = list(msg.axes)
        for i, v in enumerate(ax):
            if i < 6 and i not in (g('axis_lift'), g('axis_grip')):
                continue
            d = 1 if v > 0.5 else (-1 if v < -0.5 else 0)
            was = self.prev_ax.get(i, 0)
            self.prev_ax[i] = d
            if d == was:
                continue
            if d != 0:
                self.get_logger().info(f'ось {i}: {"+" if d > 0 else "-"}1')
            if i == g('axis_lift'):
                if d != 0:
                    self.send('up' if d * g('lift_axis_dir') > 0 else 'down')
                elif g('hold'):
                    self.send('stop')
            elif i == g('axis_grip') and d != 0:
                self.send('open' if d > 0 else 'close')


def main():
    rclpy.init()
    node = JoyGripper()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
