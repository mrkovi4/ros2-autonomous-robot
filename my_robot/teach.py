#!/usr/bin/env python3
"""
Teach node: record the route during the test run (teach.launch.py).

Recording starts on the button, so the robot can be moved freely before that:
  WAIT  green blinks slowly when the lidar is up; place the robot and press START
        (robot button or START on the gamepad)
  SCAN  2 s, don't touch: the start scan is recorded
  NAV   odometry and SLAM start fresh (3-8 s)
  REC   recording, green on

Gamepad marks (Logitech F310 in X mode, see joy_check):
  LT     pedestal (stand where the robot should grasp; the camera labels the object)
  RT     drop zone
  LOGO   marker point (the robot will look forward with the camera there)
  BACK   undo the last mark
  START  start recording / save (it also saves after every mark)
Ctrl+C saves and stops navigation. Green flash = mark saved, red flash = undo or error.

Output: ~/teach.yaml (the previous one is kept as ~/teach_prev.yaml). Poses come from TF
map -> base_link, scans are converted to the robot frame like in cover_all.
"""
import math
import os
import signal
import shutil

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Joy, LaserScan
from std_msgs.msg import Bool, Empty, String
from tf2_ros import Buffer, TransformListener

try:
    from my_robot.geom import clock_skew, parse_body_mask, robot_scan, yaw_from_quat
    from my_robot.navproc import NavProcess
    from my_robot.button_led import Button, Led
    from my_robot.teach_core import TeachRecorder, body_gap, scan_to_points
except ImportError:
    from geom import clock_skew, parse_body_mask, robot_scan, yaw_from_quat
    from navproc import NavProcess
    from button_led import Button, Led
    from teach_core import TeachRecorder, body_gap, scan_to_points


class Teach(Node):
    def __init__(self):
        super().__init__('teach')
        self.declare_parameter('file', '~/teach.yaml')
        # gamepad mapping; LT/RT are axes in ROS joy: +1 released, -1 pressed
        self.declare_parameter('axis_pedestal', 2)  # LT
        self.declare_parameter('axis_drop', 5)  # RT
        self.declare_parameter('btn_pedestal', -1)  # same as a button, -1 = none
        self.declare_parameter('btn_drop', -1)
        self.declare_parameter('btn_marker', 8)  # LOGO
        self.declare_parameter('btn_undo', 6)  # BACK
        self.declare_parameter('btn_save', 7)  # START
        self.declare_parameter('start_topic', '/start_button/state')
        self.declare_parameter('buttons_active_low', True)
        self.declare_parameter('world_frame', 'map')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('scan_topic', '/scan')
        self.declare_parameter('nav_timeout', 25.0)
        # lidar -> robot frame, teach.launch passes the cover_all values from base_diff.yaml
        self.declare_parameter('front_offset', 180.0)
        self.declare_parameter('scan_mirror', True)
        self.declare_parameter('body_mask', [0.0])
        self.declare_parameter('laser_x', 0.0)
        self.declare_parameter('laser_y', 0.0)
        self.declare_parameter(
            'label_topic', '/vision/class'
        )  # camera label, e.g. "red_cube 0.93"
        # Tight turn warning: turning in place with the body closer than tight_gap to a wall.
        # Replay
        # is only accurate to about 3 cm, so it would hit the wall there.
        self.declare_parameter('clock_tol', 0.5)  # s, max offset between robot and local clock
        self.declare_parameter('tight_gap', 0.03)
        self.declare_parameter('half_length', 0.192)  # center to the front of the frame
        self.declare_parameter('rear_length', 0.20)  # center to the rear
        self.declare_parameter('half_width', 0.215)
        g = self.param
        self.file = os.path.expanduser(g('file'))
        self.rec = TeachRecorder()
        # Split setup (brain on the laptop): odometry and the lidar TF run on the robot, here only
        # scan_filter + SLAM; odometry is reset via /odom/reset before SLAM starts.
        self.declare_parameter('split', False)
        self.split = bool(g('split'))
        self.odom_reset = self.create_publisher(Empty, '/odom/reset', 10)
        part = ' part:=laptop' if self.split else ''
        self.nav = NavProcess(
            f'ros2 launch my_robot nav.launch.py{part}', log=self.get_logger().info
        )
        # kill navigation left over from previous runs
        NavProcess.kill_leftovers(log=self.get_logger().warn)
        self.tf_buf = Buffer()
        self.tf_listener = TransformListener(self.tf_buf, self)
        self.create_subscription(Joy, '/joy', self.joy_cb, 10)
        self.create_subscription(LaserScan, g('scan_topic'), self.scan_cb, qos_profile_sensor_data)
        self.create_subscription(String, g('label_topic'), self.label_cb, 10)
        self.create_subscription(Bool, g('start_topic'), self.start_cb, qos_profile_sensor_data)
        self.green = Led(self.create_publisher(Bool, '/green_led/cmd', 10))
        self.red = Led(self.create_publisher(Bool, '/red_led/cmd', 10))
        self.btn = Button('СТАРТ')
        self.body = parse_body_mask(g('body_mask'))
        self.mode = 'WAIT'  # WAIT -> SCAN -> NAV -> REC
        self.cur_scan = None  # latest (angles, ranges) in the robot frame
        self.turn_prev = None  # (t, x, y, yaw) to detect turning in place
        self.tight_t = -9.0
        self.scans = []  # scans for the start scan
        self.scan_t = None
        self.skews = []  # local time minus scan stamp (robot clock)
        self._last_p = None  # previous pose, to detect jumps
        self.mode_t = 0.0
        self.prev_btn = []
        self.prev_trig = {}  # trigger state on the previous message
        self.label, self.label_t = None, 0.0
        self.flash_led, self.flash_until = None, 0.0
        self.start_request = False
        self.create_timer(0.05, self.tick)
        self.get_logger().info(
            'teach: ЖДУ. Выставь робота на старт и нажми СТАРТ (или START на геймпаде). '
            'До этого робота можно двигать — навигация ещё не запущена.'
        )

    def param(self, name):
        return self.get_parameter(name).value

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def pose(self):
        try:
            tf = self.tf_buf.lookup_transform(
                self.get_parameter('world_frame').value,
                self.get_parameter('base_frame').value,
                Time(),
            )
        except Exception:
            return None
        t, q = tf.transform.translation, tf.transform.rotation
        return t.x, t.y, yaw_from_quat(q)

    # inputs
    def start_cb(self, msg):
        v = bool(msg.data)
        self.btn.update(
            (not v) if self.get_parameter('buttons_active_low').value else v, self.now()
        )

    def scan_cb(self, msg):
        self.scan_t = self.now()
        st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9  # clock offset check
        self.skews = (self.skews + [self.scan_t - st])[-20:]
        if self.mode not in ('SCAN', 'REC'):
            return
        g = self.param
        a_r, r = robot_scan(msg, math.radians(g('front_offset')), g('scan_mirror'), self.body)
        order = np.argsort(a_r)
        if self.mode == 'REC':
            self.cur_scan = (a_r, r)
            return
        self.scans.append((a_r[order], r[order]))

    def label_cb(self, msg):
        parts = msg.data.split()
        if parts and parts[0] not in ('none', 'unknown'):
            self.label, self.label_t = parts[0], self.now()

    def joy_cb(self, msg):
        b = list(msg.buttons)
        if len(self.prev_btn) != len(b):
            self.prev_btn = [0] * len(b)
        for i, (now, was) in enumerate(zip(b, self.prev_btn)):
            if now and not was:
                self.button(i)
        self.prev_btn = b
        g = self.param
        # trigger pressed = axis below -0.5 (rising edge)
        for name in ('axis_pedestal', 'axis_drop'):
            ax = g(name)
            if 0 <= ax < len(msg.axes):
                pressed = msg.axes[ax] < -0.5
                if pressed and not self.prev_trig.get(name, False):
                    self.button(None, kind=name.split('_')[1])
                self.prev_trig[name] = pressed

    def button(self, i, kind=None):
        """Handle button `i`, or a trigger mark of `kind` ('pedestal' / 'drop')."""
        g = self.param
        if kind is None and i in (g('btn_pedestal'), g('btn_drop')) and i >= 0:
            kind = 'pedestal' if i == g('btn_pedestal') else 'drop'
        if i is not None and i == g('btn_save'):
            if self.mode == 'WAIT':
                self.start_request = True
            elif self.mode == 'REC':
                self.save()
            return
        if kind is None and i not in (g('btn_undo'), g('btn_marker')):
            return
        if self.mode != 'REC':
            self.get_logger().warn('запись ещё не идёт — сначала СТАРТ')
            self.flash(self.red)
            return
        if kind is None and i == g('btn_undo'):
            self.get_logger().info(self.rec.undo())
            self.flash(self.red)
            self.save()
            return
        p = self.pose()
        if p is None:
            self.get_logger().warn('нет позы (SLAM?) — метка НЕ записана')
            self.flash(self.red)
            return
        if kind is None:
            kind = 'marker'  # the marker button is the only one left
        label = self.label if (kind == 'pedestal' and self.now() - self.label_t < 1.0) else None
        self.get_logger().info(self.rec.mark(kind, *p, label=label))
        self.flash(self.green)
        self.save()

    # main loop, 20 Hz
    def tick(self):
        t = self.now()
        g = self.param
        pressed = self.btn.pressed(t, 0.3) or self.start_request
        self.start_request = False
        lidar_ok = self.scan_t is not None and t - self.scan_t < 1.0

        if self.mode == 'WAIT':
            if pressed:
                sk = clock_skew(self.skews)
                if lidar_ok and abs(sk) > g('clock_tol'):
                    self.get_logger().error(
                        f'часы робота и этого компьютера расходятся на {sk:+.1f} с — '
                        'запись выйдет мусором. Синхронизируй часы (date -s на роботе)'
                    )
                    self.flash(self.red)
                elif not lidar_ok:
                    self.get_logger().warn('нет лидара — не могу начать')
                else:
                    self.mode, self.mode_t, self.scans = 'SCAN', t, []
                    self.get_logger().info('СТАРТ: 2 с НЕ ТРОГАТЬ — пишу стартовый скан')
        elif self.mode == 'SCAN':
            if len(self.scans) >= 15 or (t - self.mode_t > 4.0 and len(self.scans) >= 5):
                a = self.scans[-1][0]
                rs = [s[1] for s in self.scans if len(s[1]) == len(a)]
                pts = scan_to_points(
                    a, np.median(np.array(rs), axis=0), g('laser_x'), g('laser_y')
                )
                self.rec = TeachRecorder()
                self.rec.set_start_scan(pts)
                self.get_logger().info(f'стартовый скан записан ({len(pts)} точек)')
                try:
                    self.tf_buf.clear()
                except Exception:
                    pass
                if self.split:
                    # reset odometry on the robot; SLAM takes seconds to start, the reset arrives
                    # first
                    self.odom_reset.publish(Empty())
                self.nav.start()
                self.mode, self.mode_t = 'NAV', t
        elif self.mode == 'NAV':
            p = self.pose()
            if p is not None:
                self.rec.add_pose(*p)  # the first pose is the start (about 0, 0, 0)
                self.mode = 'REC'
                self.get_logger().info(
                    f'ЗАПИСЬ ИДЁТ (навигация поднялась за {t - self.mode_t:.1f} с). '
                    'Метки: LT пьедестал, RT сброс, LOGO маркер, BACK отмена, START сохранить'
                )
            elif self.nav.died() or t - self.mode_t > g('nav_timeout'):
                self.get_logger().error(
                    'навигация не поднялась — смотри ~/.ros/nav_run.log. '
                    'Снова ЖДУ: нажми СТАРТ ещё раз'
                )
                self.nav.stop()
                self.mode = 'WAIT'
        elif self.mode == 'REC':
            p = self.pose()
            if p is not None:
                lp = self._last_p
                if lp is not None and math.hypot(p[0] - lp[0], p[1] - lp[1]) > 0.3:
                    self.get_logger().error(
                        f'ПОЗА ПРЫГНУЛА на {math.hypot(p[0] - lp[0], p[1] - lp[1]):.2f} м — '
                        'SLAM/часы? Запись, скорее всего, испорчена: перезапиши'
                    )
                    self.flash(self.red)
                self._last_p = p
                self.rec.add_pose(*p)
                self.check_tight(t, p)
            if pressed:
                self.save()
        self.leds(t, lidar_ok)

    def check_tight(self, t, p):
        """
        Warn when turning in place (> 15 deg/s, < 3 cm/s) with the body too close to a wall.

        The rear is hidden from the lidar by the mast (body_mask), check it by eye.
        """
        g = self.param
        prev, self.turn_prev = self.turn_prev, (t, p[0], p[1], p[2])
        if prev is None or self.cur_scan is None or t - prev[0] <= 0:
            return
        dt = t - prev[0]
        rate = abs(math.atan2(math.sin(p[2] - prev[3]), math.cos(p[2] - prev[3]))) / dt
        speed = math.hypot(p[0] - prev[1], p[1] - prev[2]) / dt
        if rate < math.radians(15) or speed > 0.03:
            return
        pts = scan_to_points(*self.cur_scan, g('laser_x'), g('laser_y'))
        gap = body_gap(pts, g('half_length'), g('rear_length'), g('half_width'))
        if gap < g('tight_gap') and t - self.tight_t > 2.0:
            self.tight_t = t
            self.get_logger().warn(
                f'ТЕСНО: крутишься на месте, а до стены {gap * 100:.0f} см — при повторе '
                '(±3 см) заденет. Отъедь от стены и развернись там'
            )
            self.flash(self.red)

    def leds(self, t, lidar_ok):
        if self.flash_led is not None:
            if t < self.flash_until:
                self.flash_led.set(True)
                other = self.red if self.flash_led is self.green else self.green
                other.set(False)
                return
            self.flash_led = None
        if self.mode == 'WAIT':
            if lidar_ok and self.btn.alive(t):
                self.green.blink(10)
                self.red.set(False)
            else:
                self.green.set(False)
                self.red.blink(10)
        elif self.mode == 'SCAN':
            self.green.blink(2)  # fast: don't touch
            self.red.set(False)
        else:
            self.green.set(True)
            self.red.set(False)

    def flash(self, led):
        self.flash_led, self.flash_until = led, self.now() + 0.4

    def save(self):
        if not self.rec.path and not self.rec.start_scan:
            return
        if os.path.exists(self.file):
            shutil.copy(self.file, os.path.splitext(self.file)[0] + '_prev.yaml')
        d = self.rec.save(self.file)
        ped = sum(1 for m in d['marks'] if m['kind'] == 'pedestal')
        drop = sum(1 for m in d['marks'] if m['kind'] == 'drop')
        mk = sum(1 for m in d['marks'] if m['kind'] == 'marker')
        self.get_logger().info(
            f'сохранено {self.file}: след {len(d["path"])} точек, '
            f'пьедесталов {ped}, сброс {drop}, точек маркера {mk}, стартовый скан '
            f'{"есть" if d["start_scan"] else "НЕТ!"}'
        )


def _sigterm(*_):
    # launch sends SIGTERM on shutdown; turn it into KeyboardInterrupt so finally stops navigation
    raise KeyboardInterrupt


def main():
    signal.signal(signal.SIGTERM, _sigterm)
    rclpy.init()
    node = Teach()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if node.mode == 'REC':
                node.save()
        except Exception:
            pass
        try:
            node.nav.stop()  # separately, see mission.py
        except Exception:
            pass
        for f in (lambda: node.green.set(False), lambda: node.red.set(False)):
            try:
                f()
            except Exception:
                pass
        try:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except (KeyboardInterrupt, Exception):
            pass  # second Ctrl+C during shutdown


if __name__ == '__main__':
    main()
