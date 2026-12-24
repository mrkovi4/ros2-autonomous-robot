#!/usr/bin/env python3
"""
ROS node for the cover_all task: cover the reachable field and return to the start.

The logic is in cover_core.py. This node reads the pose from TF (world_frame -> base_frame),
converts scans to the robot frame, runs the core and publishes /cmd_vel, plus /cover_map,
/cover_path and /cover_goal for RViz.

world_frame 'map' uses the SLAM pose, 'odom' only odometry (drifts). Don't run it together
with another node publishing /cmd_vel.

With nav_on_start (competition.launch / autostart) odometry and SLAM are not running while
waiting for the button. START launches nav.launch.py with fresh odometry and an empty map, so
the map begins exactly at the start even if the robot was carried around after power-on.
Every new run starts with a fresh map too. Navigation log: ~/.ros/nav_run.log

  ros2 run my_robot cover_all --ros-args -p world_frame:=odom -p speed:=0.2
"""
import atexit
import math
import signal
import threading
import time

from geometry_msgs.msg import PointStamped, PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Path
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformListener

from my_robot.button_led import Button, Led
from my_robot.cover_core import CoverCore, DEFAULTS, FREE, OCC
from my_robot.geom import (
    imu_drift_deg_s,
    parse_body_mask,
    robot_scan,
    scan_rate_hz,
    wrap,
    yaw_from_quat,
)
from my_robot.navproc import NavProcess


class CoverAll(Node):
    def __init__(self, name='cover_all'):
        super().__init__(name)
        self.declare_extra_parameters()

        self.declare_parameter('world_frame', 'map')  # 'map' (SLAM) or 'odom'
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('scan_topic', '/scan')
        # lidar mounting, see geom.py
        self.declare_parameter('front_offset', 180.0)  # deg
        self.declare_parameter('scan_mirror', True)
        self.declare_parameter('rate', 20.0)  # Hz, control rate
        # The planner (map, target, path) runs in its own thread; the driver keeps following the
        # old
        # path meanwhile.
        self.declare_parameter('threaded', True)
        self.declare_parameter('plan_rate', 5.0)  # Hz
        # SLAM corrects the pose in jumps. For control the map -> odom correction is low-pass
        # filtered
        # with this time constant (s, 0 = off); the map itself uses the raw pose.
        self.declare_parameter('pose_smooth', 0.7)
        self.declare_parameter('odom_frame', 'odom')
        # START button and LEDs. With wait_start the node waits for START: green blinks slowly
        # while
        # waiting (red: no lidar/SLAM/button), green is on during a run (START again = emergency
        # stop),
        # green blinks fast when done (START = wait for the next run).
        self.declare_parameter('wait_start', False)
        self.declare_parameter('start_topic', '/start_button/state')
        self.declare_parameter('green_topic', '/green_led/cmd')
        self.declare_parameter('red_topic', '/red_led/cmd')
        self.declare_parameter('buttons_active_low', True)
        # start nav.launch.py (odometry + SLAM) only when START is pressed
        self.declare_parameter('nav_on_start', False)
        self.declare_parameter('nav_cmd', 'ros2 launch my_robot nav.launch.py')
        # s to wait for a pose after starting navigation
        self.declare_parameter('nav_timeout', 25.0)
        # Start readiness: right after power-on the gyro is still settling and smears the first
        # map.
        self.declare_parameter('imu_topic', '/imu')
        self.declare_parameter('imu_check', True)  # wait until the IMU stops drifting
        self.declare_parameter('imu_drift_max', 0.5)  # deg/s while standing
        self.declare_parameter('imu_window', 3.0)  # s
        self.declare_parameter('scan_min_rate', 6.0)  # Hz, lidar spun up (YDLIDAR ~11)
        self.declare_parameter('nav_settle', 2.0)  # s to stand after the first SLAM map
        self.declare_parameter('need_map', True)  # wait for the first /map from SLAM
        # No gripper in this task, START goes straight to navigation.
        # Body mask: flat list of [angle_from, angle_to, max_range, ...] triples where the lidar
        # sees
        # the robot itself (deg in the robot frame, m). Find it with scan_check dump:=true.
        self.declare_parameter('body_mask', [104.0, -157.0, 0.30])

        # core parameters, all from cover_core.DEFAULTS
        for k, v in DEFAULTS.items():
            if k == 'bounds':
                # [xmin, xmax, ymin, ymax] in the start frame, empty = no bounds
                self.declare_parameter('bounds', [0.0])
            else:
                self.declare_parameter(k, v)
        # Simpler way to set the bounds: distances from the robot center at the start to the field
        # walls [forward, back, left, right], m, e.g. -p field:="[3.6, 0.3, 1.5, 0.3]".
        self.declare_parameter('field', [0.0])

        g = self.param
        prm = {k: g(k) for k in DEFAULTS if k != 'bounds'}
        b = list(g('bounds'))
        f = list(g('field'))
        if len(f) == 4:
            fw, bk, lf, rt = f
            pad = 0.05  # wall thickness
            b = [-(bk + pad), fw + pad, -(rt + pad), lf + pad]
        prm['bounds'] = b if len(b) == 4 else None
        if prm['bounds']:
            self.get_logger().info(
                f'границы поля от старта: x {b[0]:.2f}..{b[1]:.2f}, y {b[2]:.2f}..{b[3]:.2f}'
            )
        self.prm = prm
        self.core = self.make_core()
        self.world = g('world_frame')
        self.base = g('base_frame')
        self.off = math.radians(g('front_offset'))
        self.mirror = g('scan_mirror')
        self.body = parse_body_mask(g('body_mask'))
        if self.body:
            self.get_logger().info(f'маска корпуса: {self.body}')

        # pub/sub
        self.tf_buf = Buffer()
        self.tf_listener = TransformListener(self.tf_buf, self)
        self.create_subscription(LaserScan, g('scan_topic'), self.scan_cb, qos_profile_sensor_data)
        self.create_subscription(Imu, g('imu_topic'), self.imu_cb, qos_profile_sensor_data)
        self.create_subscription(OccupancyGrid, '/map', self.slam_map_cb, 1)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.imu_hist = []  # (t, IMU yaw) for the last seconds
        self.scan_times = []  # scan arrival times (lidar rate)
        self.map_t = None  # last /map from SLAM
        self.why_not = ''
        self.map_pub = self.create_publisher(OccupancyGrid, '/cover_map', 1)
        self.path_pub = self.create_publisher(Path, '/cover_path', 1)
        self.goal_pub = self.create_publisher(PointStamped, '/cover_goal', 1)

        self.scan = None  # latest unused scan (angles, ranges)
        self.scan_stamp = None
        self.scan_time = None  # arrival time of the latest scan (node clock)
        self.started = False
        self.done_sent = 0
        self.last_viz = 0.0
        self.threaded = g('threaded')
        self.plan_dt = 1.0 / g('plan_rate')
        self.pose_now = None
        self.smooth_tau = g('pose_smooth')
        self.odom_frame = g('odom_frame')
        self.m2o = None  # filtered SLAM correction map -> odom (x, y, yaw)
        self.m2o_t = None
        # button and LEDs
        self.wait_start = g('wait_start')
        self.active_low = g('buttons_active_low')
        self.btn = Button('СТАРТ')
        self.create_subscription(Bool, g('start_topic'), self.button_cb, qos_profile_sensor_data)
        self.green = Led(self.create_publisher(Bool, g('green_topic'), 10))
        self.red = Led(self.create_publisher(Bool, g('red_topic'), 10))
        self.mode = 'WAIT' if self.wait_start else 'RUN'
        if self.wait_start:
            self.get_logger().info('жду кнопку СТАРТ (зелёный мигает)')
        # navigation on START
        self.nav_on_start = g('nav_on_start') and self.wait_start
        self.nav = NavProcess(g('nav_cmd'), log=self.get_logger().info)
        self.nav_t0 = 0.0
        self.pose_t0 = None
        if self.nav_on_start:
            atexit.register(self.stop_nav)
            # kill navigation left over from previous runs (launch kills this node 5 s after
            # Ctrl+C)
            NavProcess.kill_leftovers(log=self.get_logger().warn)
            self.get_logger().info(
                'навигация (одометрия + SLAM) запустится ПО КНОПКЕ СТАРТ — '
                'карта начнётся с места старта'
            )

        self.timer = self.create_timer(1.0 / g('rate'), self.tick)
        if self.threaded:
            self.planner = threading.Thread(target=self.plan_loop, daemon=True)
            self.planner.start()
        self.get_logger().info(
            f'cover_all: поза из TF {self.world}->{self.base}, жду TF и скан...'
        )
        # with nav_on_start the TF appears only after START

    def param(self, name):
        return self.get_parameter(name).value

    # hooks for tasks built on this node (explore.py)
    def declare_extra_parameters(self):
        pass

    def make_core(self):
        return CoverCore(dict(self.prm))

    def after_step(self, t):
        pass

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def scan_cb(self, msg):
        a_r, r = robot_scan(msg, self.off, self.mirror, self.body)
        self.scan = (a_r, r)
        self.scan_time = self.now()
        self.scan_times.append(self.scan_time)
        if len(self.scan_times) > 60:
            self.scan_times = self.scan_times[-40:]
        if self.started:
            self.core.last_scan = (a_r, r)  # newest scan for the driver's safety checks
        self.scan_stamp = msg.header.stamp  # scan time, to look up the pose at that moment

    def imu_cb(self, msg):
        self.imu_hist.append((self.now(), yaw_from_quat(msg.orientation)))
        if len(self.imu_hist) > 400:
            self.imu_hist = self.imu_hist[-300:]

    def slam_map_cb(self, msg):
        self.map_t = self.now()

    def start_ready(self, t):
        """Can START be accepted (lidar spinning, IMU settled)? Returns (ok, reason)."""
        g = self.param
        if not self.scan_ready(t):
            return False, 'нет скана лидара'
        rate = scan_rate_hz(self.scan_times, t)
        if rate < g('scan_min_rate'):
            return False, f'лидар ещё раскручивается ({rate:.1f} скан/с)'
        if g('imu_check'):
            if not self.imu_hist or t - self.imu_hist[-1][0] > 1.0:
                return False, 'нет IMU (/imu) — драйвер Studica?'
            d = imu_drift_deg_s(self.imu_hist, g('imu_window'))
            if d is None:
                return False, 'смотрю IMU...'
            if d > g('imu_drift_max'):
                return (
                    False,
                    (
                        f'IMU плывёт {d:.2f}°/с (калибруется после включения или робота '
                        'двигают) — не трогай робота'
                    ),
                )
        return True, ''

    def lookup(self, parent, child, stamp=None):
        """TF parent -> child as (x, y, yaw); stamp None means the latest."""
        try:
            when = Time() if stamp is None else Time.from_msg(stamp)
            tf = self.tf_buf.lookup_transform(parent, child, when)
        except Exception:
            return None
        t = tf.transform.translation
        return (t.x, t.y, yaw_from_quat(tf.transform.rotation))

    def get_pose(self, stamp=None):
        """Robot pose from TF, latest or at `stamp`."""
        return self.lookup(self.world, self.base, stamp)

    def get_ctrl_pose(self):
        """Pose for control: smooth odometry plus the low-pass filtered SLAM correction."""
        if self.smooth_tau <= 0 or self.world == self.odom_frame:
            return self.get_pose()
        o2b = self.lookup(self.odom_frame, self.base)
        m2o = self.lookup(self.world, self.odom_frame)
        if o2b is None or m2o is None:
            return self.get_pose()
        now = time.monotonic()
        if self.m2o is None:
            self.m2o = m2o
        else:
            sx, sy, syaw = self.m2o
            jump = math.hypot(m2o[0] - sx, m2o[1] - sy)
            dyaw = wrap(m2o[2] - syaw)
            if jump > 0.30 or abs(dyaw) > math.radians(20):
                self.m2o = m2o  # big correction (relocalization): apply at once
            else:
                a = 1.0 - math.exp(-(now - self.m2o_t) / self.smooth_tau)
                self.m2o = (sx + a * (m2o[0] - sx), sy + a * (m2o[1] - sy), syaw + a * dyaw)
        self.m2o_t = now
        mx, my, myaw = self.m2o
        ox, oy, oyaw = o2b
        c, s_ = math.cos(myaw), math.sin(myaw)
        return (mx + c * ox - s_ * oy, my + s_ * ox + c * oy, wrap(myaw + oyaw))

    def button_cb(self, msg):
        v = bool(msg.data)
        self.btn.update((not v) if self.active_low else v, self.now())

    # navigation on START
    def start_nav(self):
        try:
            self.tf_buf.clear()  # forget poses from the previous run
        except Exception:
            pass
        self.m2o = None
        self.m2o_t = None
        self.nav.start()  # own process group, stop() kills all of it
        self.nav_t0 = self.now()
        self.pose_t0 = None
        self.map_t = None  # wait for the first map of the new SLAM

    def stop_nav(self):
        self.nav.stop()

    def scan_ready(self, t):
        return self.scan_time is not None and t - self.scan_time < 1.0

    def begin(self, t, pose):
        """Start a new run with a fresh core: own map, home at the current pose."""
        self.core = self.make_core()
        self.core.start(t, pose)
        self.done_sent = 0
        self.started = True
        self.mode = 'RUN'

    def tick(self):
        t = self.now()
        pose = self.get_ctrl_pose()
        pressed = self.btn.pressed(t, 0.3) if self.wait_start else False
        if self.nav_on_start and self.mode == 'WAIT':
            ready, self.why_not = self.start_ready(
                t
            )  # navigation not started yet: lidar and IMU checks only
        else:
            ready = pose is not None and (self.scan is not None or self.started)

        if self.mode == 'NAV':  # START pressed, navigation is coming up
            self.publish(0.0, 0.0, 0.0)
            self.green.set(True)
            self.red.set(False)
            if pressed:
                self.get_logger().warn('отмена кнопкой')
                self.stop_nav()
                self.mode = 'STOP'
                return
            if self.nav.died():
                self.get_logger().error('навигация упала — смотри ~/.ros/nav_run.log')
                self.nav.stop()
                self.mode = 'STOP'
                return
            have_map = self.map_t is not None or not self.get_parameter('need_map').value
            if pose is not None and self.scan_ready(t) and have_map:
                if self.pose_t0 is None:
                    self.pose_t0 = t
                    self.get_logger().info(
                        f'поза и первая карта SLAM есть через {t - self.nav_t0:.1f} с — '
                        f'стою {self.get_parameter("nav_settle").value:.0f} с'
                    )
                elif t - self.pose_t0 > self.get_parameter('nav_settle').value:  # let SLAM settle
                    self.get_logger().info('СТАРТ: карта с нуля, дом = здесь')
                    self.begin(t, pose)
                return
            if t - self.nav_t0 > self.get_parameter('nav_timeout').value:
                self.get_logger().error(
                    'навигация не дала позу — ~/.ros/nav_run.log (odom? SLAM?)'
                )
                self.stop_nav()
                self.mode = 'STOP'
            return

        if self.mode == 'WAIT':
            self.publish(0.0, 0.0, 0.0)
            if ready:
                self.green.blink(10)
            else:
                self.green.set(False)
            if ready and self.btn.alive(t):
                self.red.set(False)
            else:
                self.red.blink(10)
                why = (self.why_not or 'нет позы/скана (SLAM, лидар)') if not ready else ''
                self.get_logger().warn(
                    'не готов: '
                    + why
                    + (' нет кнопки (драйвер Studica)' if not self.btn.alive(t) else ''),
                    throttle_duration_sec=3.0,
                )
            if pressed and not ready:
                self.get_logger().warn(
                    'СТАРТ нажали, но не готов: ' + (self.why_not or '?') + ' — подожди'
                )
            if pressed and ready:
                self.get_logger().info('СТАРТ кнопкой')
                if self.nav_on_start:
                    self.start_nav()
                    self.mode = 'NAV'
                else:
                    self.begin(t, pose)
            return
        if self.mode == 'STOP':
            self.publish(0.0, 0.0, 0.0)
            self.green.set(False)
            self.red.set(True)
            if pressed:
                self.mode = 'WAIT'
            return
        if self.mode == 'DONE':
            if self.done_sent < 10:
                self.publish(0.0, 0.0, 0.0)
                self.done_sent += 1
            self.green.blink(2)
            self.red.set(False)
            if pressed:
                self.mode = 'WAIT'
            return
        # RUN
        if self.wait_start:
            self.green.set(True)
            self.red.set(False)
            if pressed:
                self.get_logger().warn('АВАРИЙНЫЙ СТОП кнопкой')
                self.started = False
                self.mode = 'STOP'
                self.publish(0.0, 0.0, 0.0)
                return

        if pose is None or (not self.started and self.scan is None):
            self.get_logger().warn(
                'нет TF позы или скана — одометрия/SLAM/лидар запущены?', throttle_duration_sec=3.0
            )
            self.publish(0.0, 0.0, 0.0)
            return

        if not self.started:
            self.core.start(t, pose)  # field bounds are relative to this pose
            self.started = True

        self.pose_now = (t, pose)
        if self.threaded:
            vx, vy, wz = self.core.follow_step(t, pose)  # driver only
        else:
            scan, self.scan = self.scan, None
            scan_pose = self.get_pose(self.scan_stamp) if scan is not None else None
            vx, vy, wz = self.core.step(t, pose, scan, scan_pose)
        self.after_step(t)

        while self.core.log:  # core messages from both threads
            self.get_logger().info(self.core.log.pop(0))

        if self.core.state == 'DONE':
            if self.wait_start:
                self.started = False
                self.mode = 'DONE'  # green blinks fast: done
                return
            if self.done_sent < 10:  # a few zero commands, then quiet
                self.publish(0.0, 0.0, 0.0)
                self.done_sent += 1
            return
        self.publish(vx, vy, wz)

        if t - self.last_viz > 1.0:
            self.last_viz = t
            self.publish_debug()

    def plan_loop(self):
        """Planner thread: map update, target selection and path at ~plan_rate Hz."""
        while rclpy.ok():
            t0 = time.monotonic()
            if self.started and self.pose_now is not None and self.core.state != 'DONE':
                t, pose = self.pose_now
                scan, stamp = self.scan, self.scan_stamp
                self.scan = None
                # pose at the scan time, otherwise the map smears during turns
                scan_pose = self.get_pose(stamp) if scan is not None else None
                try:
                    self.core.plan_step(self.now(), pose, scan, scan_pose)
                except Exception as e:  # a planner error must not kill the node
                    self.get_logger().error(f'ошибка планирования: {e!r}')
            time.sleep(max(0.005, self.plan_dt - (time.monotonic() - t0)))

    def publish(self, vx, vy, wz):
        msg = Twist()
        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        msg.angular.z = float(wz)
        self.cmd_pub.publish(msg)

    def publish_debug(self):
        core = self.core
        stamp = self.get_clock().now().to_msg()
        m = core.map
        st = m.states()
        grid = OccupancyGrid()
        grid.header.frame_id = self.world
        grid.header.stamp = stamp
        grid.info.resolution = float(m.res)
        grid.info.width = m.n
        grid.info.height = m.n
        grid.info.origin.position.x = float(m.ox)
        grid.info.origin.position.y = float(m.oy)
        data = np.full(st.shape, -1, dtype=np.int8)
        data[st == FREE] = 0
        data[st == OCC] = 100
        # OccupancyGrid is row-major in y, our grid is [i=x, j=y]
        grid.data = data.T.flatten().tolist()
        self.map_pub.publish(grid)

        path = Path()
        path.header.frame_id = self.world
        path.header.stamp = stamp
        for x, y in core.path:
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x = float(x)
            ps.pose.position.y = float(y)
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        self.path_pub.publish(path)

        if core.goal is not None:
            gp = PointStamped()
            gp.header = path.header
            gp.point.x = float(core.goal[0])
            gp.point.y = float(core.goal[1])
            self.goal_pub.publish(gp)

        s = core.stats()
        self.get_logger().info(
            f"[{s['core_state']}] посещено {s['visited']}/{s['targets']} пропущено {s['skipped']}",
            throttle_duration_sec=5.0,
        )


def _sigterm(*_):
    # launch sends SIGTERM on shutdown; turn it into KeyboardInterrupt so finally stops navigation
    raise KeyboardInterrupt


def main():
    signal.signal(signal.SIGTERM, _sigterm)
    rclpy.init()
    node = CoverAll()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.stop_nav()
        except Exception:
            pass
        try:
            node.publish(0.0, 0.0, 0.0)
            off = Bool()
            off.data = False
            node.green.pub.publish(off)
            node.red.pub.publish(off)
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
