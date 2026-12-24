#!/usr/bin/env python3
"""
Print gamepad button and axis numbers as you press them.

  ros2 run joy joy_node
  ros2 run my_robot joy_check

Logitech F310: the X/D switch on the back changes the numbering. The config assumes X mode.
"""
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy


class JoyCheck(Node):
    def __init__(self):
        super().__init__('joy_check')
        self.prev_b, self.prev_a = None, None
        self.create_subscription(Joy, '/joy', self.cb, 10)
        print('жду /joy (запущен ли joy_node?)... жми кнопки по одной', flush=True)

    def cb(self, m):
        b, a = list(m.buttons), [round(x, 1) for x in m.axes]
        if self.prev_b is None:
            print(f'геймпад есть: кнопок {len(b)}, осей {len(a)}', flush=True)
            self.prev_b, self.prev_a = b, a
            return
        for i, (now, was) in enumerate(zip(b, self.prev_b)):
            if now != was:
                print(f'КНОПКА {i}: {"нажата" if now else "отпущена"}', flush=True)
        for i, (now, was) in enumerate(zip(a, self.prev_a)):
            if abs(now) >= 0.9 and abs(was) < 0.9:  # axis pushed to the end
                print(f'ОСЬ {i}: {now:+.1f}', flush=True)
        self.prev_b, self.prev_a = b, a


def main():
    rclpy.init()
    n = JoyCheck()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
