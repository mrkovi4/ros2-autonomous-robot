#!/usr/bin/env python3
"""
Mission node for the scored run: replays the recorded route and runs mission_core.

All logic is in mission_core.py (tested in sim/sim_mission.py). This node feeds it lidar, pose,
camera and gripper state, publishes /cmd_vel and /gripper/cmd, and handles the button and LEDs.

Needs ~/teach.yaml from the test run; what to take is set in ~/mission.yaml (mission.targets).

States:
  WAIT  green blinks slowly when ready (lidar spinning, IMU settled, teach.yaml loaded)
  SCAN  2 s, don't touch: the start scan is matched to the recording (ICP)
  NAV   odometry and SLAM start fresh, wait for a pose and the first map
  RUN   green on; pressing START again is an emergency stop
  END   green blinks (done) or red on (stuck, lift failed, time out)

  ros2 launch my_robot mission.launch.py
"""
import math
import os
import signal

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import Bool, Empty, String
from tf2_ros import Buffer, TransformListener

try:
    from my_robot.geom import (
        clock_skew,
        imu_drift_deg_s,
        parse_body_mask,
        robot_scan,
        scan_rate_hz,
        yaw_from_quat,
    )
    from my_robot.mission_core import DEFAULTS, Mission
    from my_robot.navproc import NavProcess
    from my_robot.replay import DEFAULTS as REPLAY_DEFAULTS
    from my_robot.route import Route
    from my_robot.scan_match import icp
    from my_robot.button_led import Button, Led
    from my_robot.teach_core import TeachRecorder, scan_to_points
except ImportError:
    from geom import (
        clock_skew,
        imu_drift_deg_s,
        parse_body_mask,
        robot_scan,
        scan_rate_hz,
        yaw_from_quat,
    )
    from mission_core import DEFAULTS, Mission
    from navproc import NavProcess
    from replay import DEFAULTS as REPLAY_DEFAULTS
    from route import Route
    from scan_match import icp
    from button_led import Button, Led
    from teach_core import TeachRecorder, scan_to_points


def teach_broken(d, max_start=0.3, max_step=0.5):
    """
    Sanity check of a recording; returns the reason it looks broken, or ''.

    The start pose must be near zero and path points ~5 cm apart. Big jumps mean the robot and
    laptop clocks were not in sync during recording.
    """
    sp = d.get('start_pose') or [0, 0, 0]
    if math.hypot(sp[0], sp[1]) > max_start:
        return f'старт записан в ({sp[0]:.2f}, {sp[1]:.2f}) м, а должен быть около (0, 0)'
    pts = np.array([q[:2] for q in d['path']], float)
    if len(pts) > 1:
        jump = np.hypot(*np.diff(pts, axis=0).T)
        if jump.max() > max_step:
            return f'след прыгает на {jump.max():.2f} м ({int((jump > max_step).sum())} раз)'
    return ''


class MissionNode(Node):
    def __init__(self):
        super().__init__('mission')
        dp = self.declare_parameter
        dp('file', '~/teach.yaml')
        dp('start_topic', '/start_button/state')
        dp('buttons_active_low', True)
        dp('world_frame', 'map')
        dp('base_frame', 'base_link')
        dp('scan_topic', '/scan')
        dp('label_topic', '/vision/class')
        dp('nav_timeout', 25.0)
        dp('nav_settle', 2.0)  # s after the first SLAM map, the first run smears it otherwise
        dp('scan_min_rate', 6.0)  # Hz, lidar spun up
        dp('imu_topic', '/imu')
        dp('imu_check', True)
        dp('imu_drift_max', 0.5)  # deg/s
        dp('imu_window', 3.0)
        dp('icp_min_inliers', 0.5)  # lower -> start place not recognized
        dp('clock_tol', 0.5)  # s, max offset between robot and local clock
        # lidar -> robot frame, mission.launch passes the cover_all values from base_diff.yaml
        dp('front_offset', 180.0)
        dp('scan_mirror', True)
        dp('body_mask', [0.0])
        dp('laser_x', 0.0)
        dp('laser_y', 0.0)
        # mission_core.DEFAULTS, and replay.DEFAULTS as replay.<name>
        for k, v in DEFAULTS.items():
            if k in ('targets', 'marker_targets'):
                dp(k, [''])
            elif k == 'order':
                dp(k, [0])
            else:
                dp(k, v)
        for k, v in REPLAY_DEFAULTS.items():
            if k not in ('laser_x', 'laser_y'):
                dp('replay.' + k, v)
        g = self.param

        self.file = os.path.expanduser(g('file'))
        self.teach = None
        self.load_teach()
        # Split setup (brain on the laptop): odometry and the lidar TF run on the robot, here only
        # scan_filter + SLAM; odometry is reset via /odom/reset before SLAM starts.
        self.declare_parameter('split', False)
        self.split = bool(g('split'))
        self.odom_reset = self.create_publisher(Empty, '/odom/reset', 10)
        part = ' part:=laptop' if self.split else ''
        self.nav = NavProcess(
            f'ros2 launch my_robot nav.launch.py{part}', log=self.get_logger().info
        )
        # kill navigation left over from previous runs, two SLAM instances break everything
        NavProcess.kill_leftovers(log=self.get_logger().warn)
        self.tf_buf = Buffer()
        self.tf_listener = TransformListener(self.tf_buf, self)
        self.create_subscription(LaserScan, g('scan_topic'), self.scan_cb, qos_profile_sensor_data)
        self.create_subscription(Bool, g('start_topic'), self.start_cb, qos_profile_sensor_data)
        self.create_subscription(String, g('label_topic'), self.label_cb, 10)
        self.create_subscription(String, '/vision/marker', self.marker_cb, 10)
        self.create_subscription(String, '/vision/spot', self.spot_cb, 10)
        self.create_subscription(String, '/gripper/state', self.grip_cb, 10)
        self.create_subscription(Imu, g('imu_topic'), self.imu_cb, qos_profile_sensor_data)
        self.create_subscription(OccupancyGrid, '/map', self.map_cb, 1)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.grip_pub = self.create_publisher(String, '/gripper/cmd', 10)
        self.cam_pub = self.create_publisher(
            Bool, '/vision/enable', 10
        )  # camera runs only at the pedestals
        self.spot_pub = self.create_publisher(
            Bool, '/vision/spot_only', 10
        )  # blob-only mode during alignment
        self.cam_on, self.cam_t = None, 0.0
        self.spot_on = None
        self.green = Led(self.create_publisher(Bool, '/green_led/cmd', 10))
        self.red = Led(self.create_publisher(Bool, '/red_led/cmd', 10))
        self.btn = Button('СТАРТ')
        self.body = parse_body_mask(g('body_mask'))

        self.mode = 'WAIT'  # WAIT -> SCAN -> NAV -> RUN -> END
        self.mode_t = 0.0
        self.scan = None  # latest (angles, ranges) in the robot frame
        self.scans = []  # scans for the start scan
        self.scan_times = []
        self.skews = []  # local time minus scan stamp (robot clock)
        self.imu_hist = []
        self.labels = []  # camera messages since the last tick
        self.markers = []
        self.spots = []
        self.grip_state, self.grip_t = None, None
        self.map_t = None
        self.pose_t0 = None
        self.offset = (0.0, 0.0, 0.0)
        self.core = None
        self.why_not = ''
        self.end_ok = False
        self.create_timer(0.05, self.tick)
        self.get_logger().info(
            'mission: ЖДУ. Поставь робота на старт (как при записи) и жми СТАРТ, '
            'когда зелёный мигает медленно.'
        )

    # inputs
    def param(self, name):
        return self.get_parameter(name).value

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def load_teach(self):
        try:
            self.teach = TeachRecorder.load(self.file)
        except FileNotFoundError:
            self.teach = None
        if not self.teach or not self.teach.get('start_scan') or not self.teach.get('path'):
            self.get_logger().error(
                f'нет записи {self.file} (или в ней нет стартового скана/следа) — '
                'сначала тестовая попытка: teach.launch.py'
            )
            self.teach = None
            return
        bad = teach_broken(self.teach)
        if bad:
            self.get_logger().error(
                f'запись {self.file} ИСПОРЧЕНА: {bad} — перезапиши (teach). '
                'Причина обычно: часы робота и ноута не синхронизированы'
            )
            self.teach = None
            return
        ped = sum(1 for m in self.teach['marks'] if m['kind'] == 'pedestal')
        drop = sum(1 for m in self.teach['marks'] if m['kind'] == 'drop')
        lbl = ', '.join(
            f'П{m["id"]}:{m.get("label") or "?"}'
            for m in self.teach['marks']
            if m['kind'] == 'pedestal'
        )
        mk = sum(1 for m in self.teach['marks'] if m['kind'] == 'marker')
        self.get_logger().info(
            f'запись {self.file}: пьедесталов {ped} ({lbl}), меток сброса {drop}'
            + (f', точек маркера {mk}' if mk else '')
        )

    def start_cb(self, msg):
        v = bool(msg.data)
        self.btn.update(
            (not v) if self.get_parameter('buttons_active_low').value else v, self.now()
        )

    def scan_cb(self, msg):
        g = self.param
        t = self.now()
        # Clock offset: the Pi has no RTC, so with the brain on the laptop its clock can be off by
        # seconds or days and SLAM mixes poses from different times.
        st = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.skews = (self.skews + [t - st])[-20:]
        self.scan_times = [x for x in self.scan_times if x > t - 3.0] + [t]
        a_r, r = robot_scan(msg, math.radians(g('front_offset')), g('scan_mirror'), self.body)
        order = np.argsort(a_r)
        self.scan = (a_r[order], r[order])
        if self.mode == 'SCAN':
            self.scans.append(self.scan)

    def label_cb(self, msg):
        self.labels.append(msg.data)

    def marker_cb(self, msg):
        self.markers.append(msg.data)

    def spot_cb(self, msg):
        self.spots.append(msg.data)

    def grip_cb(self, msg):
        self.grip_state, self.grip_t = msg.data, self.now()

    def imu_cb(self, msg):
        self.imu_hist.append((self.now(), yaw_from_quat(msg.orientation)))
        if len(self.imu_hist) > 400:
            self.imu_hist = self.imu_hist[-300:]

    def map_cb(self, msg):
        self.map_t = self.now()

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

    def ready(self, t):
        """Can START be accepted? Returns (ok, reason)."""
        g = self.param
        if self.teach is None:
            return False, f'нет записи {self.file}'
        if self.scan is None:
            return False, 'нет скана лидара'
        sk = clock_skew(self.skews)
        if abs(sk) > g('clock_tol'):
            return (
                False,
                (
                    f'часы робота и этого компьютера расходятся на {sk:+.1f} с — синхронизируй '
                    'часы (date -s на роботе), иначе поза SLAM неверная'
                ),
            )
        rate = scan_rate_hz(self.scan_times, t)
        if rate < g('scan_min_rate'):
            return False, f'лидар ещё раскручивается ({rate:.1f} скан/с)'
        if self.grip_t is None or t - self.grip_t > 2.0:
            return False, 'нет /gripper/state — узел захвата не запущен?'
        if g('imu_check'):
            if not self.imu_hist or t - self.imu_hist[-1][0] > 1.0:
                return False, 'нет IMU (/imu) — драйвер Studica?'
            d = imu_drift_deg_s(self.imu_hist, g('imu_window'))
            if d is None:
                return False, 'смотрю IMU...'
            if d > g('imu_drift_max'):
                return (
                    False,
                    f'IMU плывёт {d:.2f}°/с (калибруется после включения) — не трогай робота',
                )
        return True, ''

    # main loop, 20 Hz
    def tick(self):
        t = self.now()
        g = self.param
        pressed = self.btn.pressed(t, 0.3)
        labels, self.labels = self.labels, []
        markers, self.markers = self.markers, []
        spots, self.spots = self.spots, []

        if self.mode == 'WAIT':
            self.drive(0.0, 0.0)
            self.camera(t, False)
            ok, why = self.ready(t)
            if why != self.why_not and why:
                self.get_logger().info(f'не готов: {why}')
            self.why_not = why
            if pressed:
                if not ok:
                    self.get_logger().warn(f'СТАРТ не принят: {why}')
                else:
                    self.mode, self.mode_t, self.scans = 'SCAN', t, []
                    self.get_logger().info('СТАРТ: 2 с НЕ ТРОГАТЬ — сравниваю со стартом записи')
            self.leds(t, ok)
            return

        if pressed and self.mode in ('SCAN', 'NAV', 'RUN'):
            self.get_logger().warn('СТАРТ ещё раз — АВАРИЙНЫЙ СТОП')
            self.finish(False)
            return

        if self.mode == 'SCAN':
            self.drive(0.0, 0.0)
            if len(self.scans) >= 15 or (t - self.mode_t > 4.0 and len(self.scans) >= 5):
                a = self.scans[-1][0]
                rs = [s[1] for s in self.scans if len(s[1]) == len(a)]
                cur = scan_to_points(
                    a, np.median(np.array(rs), axis=0), g('laser_x'), g('laser_y')
                )
                off, q = icp(np.array(self.teach['start_scan'], float), cur)
                if q['weak'] or q['inliers'] < g('icp_min_inliers'):
                    self.get_logger().error(
                        f'НЕ УЗНАЛ место старта ({q}) — поставь робота как при '
                        'записи и жми СТАРТ снова'
                    )
                    self.mode = 'WAIT'
                    return
                self.offset = off
                self.get_logger().info(
                    f'старт сдвинут от записи на {off[0] * 100:+.1f} {off[1] * 100:+.1f} см '
                    f'{math.degrees(off[2]):+.1f}° — учту. Запускаю навигацию'
                )
                try:
                    self.tf_buf.clear()
                except Exception:
                    pass
                self.map_t, self.pose_t0 = None, None
                if self.split:
                    # reset odometry on the robot; SLAM takes seconds to start, the reset arrives
                    # first
                    self.odom_reset.publish(Empty())
                self.nav.start()
                self.mode, self.mode_t = 'NAV', t
        elif self.mode == 'NAV':
            self.drive(0.0, 0.0)
            pose = self.pose()
            if pose is not None and self.map_t is not None:
                if self.pose_t0 is None:
                    self.pose_t0 = t
                    self.get_logger().info(
                        f'поза и первая карта есть через {t - self.mode_t:.1f} с — '
                        f'стою {g("nav_settle"):.0f} с'
                    )
                elif t - self.pose_t0 > g('nav_settle'):
                    self.begin(t, pose)
            elif self.nav.died() or t - self.mode_t > g('nav_timeout'):
                self.get_logger().error('навигация не поднялась — ~/.ros/nav_run.log. Снова ЖДУ')
                self.nav.stop()
                self.mode = 'WAIT'
        elif self.mode == 'RUN':
            v, w, st = self.core.step(
                t, self.pose(), self.scan, self.grip_state, labels, markers, spots
            )
            for c in self.core.take_cmds():
                self.grip_pub.publish(String(data=c))
                self.get_logger().info(f'захват: {c}')
            self.camera(t, self.core.camera)
            if self.core.spot_only != self.spot_on or t - self.cam_t < 0.05:
                self.spot_pub.publish(Bool(data=bool(self.core.spot_only)))
                self.spot_on = self.core.spot_only
            self.drive(v, w)
            if st != 'run':
                self.finish(st == 'done')
                return
        self.leds(t, True)

    def begin(self, t, pose):
        g = self.param
        route = Route(self.teach, start_offset=self.offset, start_now=pose)
        prm = {k: g(k) for k in DEFAULTS}
        prm['targets'] = [x for x in prm['targets'] if str(x).strip()]
        prm['marker_targets'] = [x for x in prm['marker_targets'] if str(x).strip()]
        prm['order'] = [int(x) for x in prm['order'] if int(x) > 0]
        rp = {k: g('replay.' + k) for k in REPLAY_DEFAULTS if k not in ('laser_x', 'laser_y')}
        rp['laser_x'], rp['laser_y'] = g('laser_x'), g('laser_y')
        self.core = Mission(route, params=prm, replay_params=rp, log=self.get_logger().info)
        self.mode, self.mode_t = 'RUN', t
        self.get_logger().info('ЕДУ. СТАРТ ещё раз = аварийный стоп')

    def finish(self, ok):
        self.drive(0.0, 0.0)
        self.camera(self.now(), False)
        if self.core is not None:
            self.get_logger().info('ИТОГ: ' + self.core.summary())
        self.mode, self.end_ok = 'END', ok
        self.get_logger().info('КОНЕЦ. Навигация остаётся (карта видна). Ctrl+C — выход')

    def camera(self, t, on):
        """Switch the camera on/off: immediately on change, otherwise repeat every second."""
        if on != self.cam_on or t - self.cam_t > 1.0:
            self.cam_pub.publish(Bool(data=bool(on)))
            if on != self.cam_on:
                self.get_logger().info('камера: ' + ('ВКЛ' if on else 'выкл'))
            self.cam_on, self.cam_t = on, t

    def drive(self, v, w):
        m = Twist()
        m.linear.x, m.angular.z = float(v), float(w)
        self.cmd_pub.publish(m)

    def leds(self, t, ok):
        if self.mode == 'WAIT':
            if ok and self.btn.alive(t):
                self.green.blink(10)
                self.red.set(False)
            else:
                self.green.set(False)
                self.red.blink(10)
        elif self.mode == 'SCAN':
            self.green.blink(2)
            self.red.set(False)
        elif self.mode in ('NAV', 'RUN'):
            self.green.set(True)
            self.red.set(False)
        else:
            if self.end_ok:
                self.green.blink(10)
                self.red.set(False)
            else:
                self.green.set(False)
                self.red.set(True)


def _sigterm(*_):
    # launch sends SIGTERM on shutdown; turn it into KeyboardInterrupt so finally stops navigation
    raise KeyboardInterrupt


def main():
    signal.signal(signal.SIGTERM, _sigterm)
    rclpy.init()
    node = MissionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, RuntimeError):
        pass  # Ctrl+C while receiving a message
    finally:
        # Stop navigation first and separately: after Ctrl+C publishing may already fail, and then
        # nav.stop() would never run, leaving SLAM and odometry behind.
        try:
            node.nav.stop()
        except Exception:
            pass
        for f in (
            lambda: node.drive(0.0, 0.0),
            lambda: node.green.set(False),
            lambda: node.red.set(False),
        ):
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
