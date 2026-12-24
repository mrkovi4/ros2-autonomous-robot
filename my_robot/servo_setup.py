#!/usr/bin/env python3
"""
Tune gripper and tilt servo angles from the keyboard (runs on the robot, needs the gripper node).

  ros2 run my_robot servo_setup          # tune, test, save to ~/mission.yaml
  ros2 run my_robot servo_setup center   # all servos to 0 deg before fitting the horns

Servos travel -150..+150 deg. Center them first and fit the horn so the claw is half open and the
camera looks down at about 45 deg, then tune the angles here.

Keys:
  1 / 2      select servo: 1 claw, 2 tilt
  a / d      -5 / +5 deg        z / x   -1 / +1 deg        0   center
  claw:      o = open (open_angle)       k = closed (close_angle)
  tilt:      v = down (tilt_down_angle)  f = forward (tilt_forward_angle)
  t          test: open/close or down/forward, 3 times
  s          save to ~/mission.yaml (gripper section)   q  quit
"""
import os
import re
import select
import sys
import termios
import time
import tty

import rclpy
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParameters
from rclpy.node import Node
from std_msgs.msg import String

KEYS = ('open_angle', 'close_angle', 'tilt_down_angle', 'tilt_forward_angle')
MISSION = os.path.expanduser('~/mission.yaml')


def update_yaml_text(text, section, values):
    """
    Write values into a ros__parameters section of a YAML text.

    Everything else in the text, comments included, is kept.
    """
    lines = text.splitlines()
    start = next(
        (i for i, ln in enumerate(lines) if re.match(rf'^{section}:\s*(#.*)?$', ln)), None
    )
    if start is None:  # no such section, append it
        add = ['', f'{section}:', '  ros__parameters:'] + [
            f'    {k}: {v}' for k, v in values.items()
        ]
        return '\n'.join(lines + add) + '\n'
    end = next((i for i in range(start + 1, len(lines)) if re.match(r'^\S', lines[i])), len(lines))
    rp = next(
        (i for i in range(start + 1, end) if re.match(r'^\s+ros__parameters:', lines[i])), None
    )
    if rp is None:
        lines.insert(start + 1, '  ros__parameters:')
        rp, end = start + 1, end + 1
    todo = dict(values)
    for i in range(rp + 1, end):
        m = re.match(r'^(\s+)(\w+):', lines[i])
        if m and m.group(2) in todo:
            lines[i] = f'{m.group(1)}{m.group(2)}: {todo.pop(m.group(2))}'
    ins = rp + 1
    for k, v in todo.items():
        lines.insert(ins, f'    {k}: {v}')
        ins += 1
    return '\n'.join(lines) + '\n'


class Setup(Node):
    def __init__(self):
        super().__init__('servo_setup')
        self.pub = self.create_publisher(String, '/gripper/cmd', 10)
        self.get_cli = self.create_client(GetParameters, '/gripper/get_parameters')
        self.set_cli = self.create_client(SetParameters, '/gripper/set_parameters')
        self.state = ''
        self.create_subscription(
            String, '/gripper/state', lambda m: setattr(self, 'state', m.data), 10
        )

    def spin_for(self, sec):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.02)

    def cmd(self, c):
        self.pub.publish(String(data=c))
        self.spin_for(0.05)

    def wait_service(self, cli, sec=5.0):
        end = time.monotonic() + sec
        while time.monotonic() < end:
            if cli.wait_for_service(timeout_sec=0.2):
                return True
            rclpy.spin_once(self, timeout_sec=0.0)
        return False

    def call(self, cli, req):
        fut = cli.call_async(req)
        end = time.monotonic() + 3.0
        while not fut.done() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)
        return fut.result()

    def get_angles(self):
        r = self.call(self.get_cli, GetParameters.Request(names=list(KEYS)))
        return {k: v.double_value for k, v in zip(KEYS, r.values)} if r else None

    def set_angle(self, name, value):
        p = Parameter(
            name=name,
            value=ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=float(value)),
        )
        self.call(self.set_cli, SetParameters.Request(parameters=[p]))


def read_key(timeout=0.1):
    r, _, _ = select.select([sys.stdin], [], [], timeout)
    return sys.stdin.read(1) if r else None


def main():
    rclpy.init()
    n = Setup()
    if not n.wait_service(n.get_cli):
        print(
            '!! узел gripper не отвечает — сначала: ros2 launch my_robot drive.launch.py'
            ' lidar:=false'
        )
        n.destroy_node()
        rclpy.shutdown()
        return 1
    if len(sys.argv) > 1 and sys.argv[1] == 'center':
        print(
            'ВСЕ сервы -> 0° (середина хода). Надень качалки: клешня ПОЛУРАСКРЫТА, камера'
            ' ВНИЗ-ВПЕРЁД (45°).'
        )
        for _ in range(3):
            n.cmd('grip 0')
            n.cmd('tilt 0')
            n.spin_for(0.3)
        print(
            'готово (сервы держат 0°, пока работает gripper). Дальше: ros2 run my_robot'
            ' servo_setup'
        )
        n.destroy_node()
        rclpy.shutdown()
        return 0

    ang = n.get_angles()
    if ang is None:
        print('!! узел gripper не вернул углы серв — он запущен? (ros2 param list /gripper)')
        n.destroy_node()
        rclpy.shutdown()
        return 1
    print(__doc__.split('Keys:')[1])
    print('сейчас в gripper: ' + ', '.join(f'{k} {v:.0f}' for k, v in ang.items()))
    # always start from 0 deg: right after centering a jump to the end of travel could jam the horn
    servo, cur = 'grip', {'grip': 0.0, 'tilt': 0.0}
    saved = dict(ang)
    old = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin.fileno())

    def show(msg=''):
        name = 'КЛЕШНЯ' if servo == 'grip' else 'НАКЛОН'
        sys.stdout.write(
            f'\r\033[K{name}: {cur[servo]:+.0f}°   разжато {saved["open_angle"]:.0f} / '
            f'сжато {saved["close_angle"]:.0f} | вниз {saved["tilt_down_angle"]:.0f} / '
            f'вперёд {saved["tilt_forward_angle"]:.0f}   {msg}'
        )
        sys.stdout.flush()

    def go():
        cur[servo] = max(-150.0, min(150.0, cur[servo]))
        n.cmd(f'{servo} {cur[servo]:.0f}')

    try:
        show()
        while True:
            k = read_key()
            rclpy.spin_once(n, timeout_sec=0.0)
            if k is None:
                continue
            msg = ''
            if k == 'q':
                break
            elif k in '12':
                servo = 'grip' if k == '1' else 'tilt'
                go()
            elif k in 'adzx':
                cur[servo] += {'a': -5, 'd': 5, 'z': -1, 'x': 1}[k]
                go()
            elif k == '0':
                cur[servo] = 0.0
                go()
            elif k in 'okvf':
                key = {
                    'o': 'open_angle',
                    'k': 'close_angle',
                    'v': 'tilt_down_angle',
                    'f': 'tilt_forward_angle',
                }[k]
                if (servo == 'grip') != (key in ('open_angle', 'close_angle')):
                    msg = '(сначала выбери ту серву: 1 — клешня, 2 — наклон)'
                else:
                    saved[key] = cur[servo]
                    n.set_angle(key, cur[servo])  # applied to the running gripper node
                    msg = f'{key} = {cur[servo]:.0f}'
            elif k == 't':
                a, b = ('open', 'close') if servo == 'grip' else ('tilt down', 'tilt forward')
                for _ in range(3):
                    for c in (a, b):
                        show(f'проверка: {c}')
                        n.cmd(c)
                        n.spin_for(1.0)
                go()
                msg = 'проверка закончена'
            elif k == 's':
                vals = {kk: f'{saved[kk]:.1f}' for kk in KEYS}
                text = ''
                if os.path.isfile(MISSION):
                    with open(MISSION) as f:
                        text = f.read()
                with open(MISSION, 'w') as f:
                    f.write(update_yaml_text(text, 'gripper', vals))
                msg = f'сохранено в {MISSION} (главнее base_diff.yaml)'
            show(msg)
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
        print('\nчисла для config/base_diff.yaml (раздел gripper), если надо навсегда:')
        for kk in KEYS:
            print(f'    {kk}: {saved[kk]:.1f}')
        n.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
