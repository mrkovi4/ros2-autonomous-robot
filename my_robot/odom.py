#!/usr/bin/env python3
"""
Wheel odometry for the tank base, with heading from the IMU.

Publishes /odom and the odom -> base_link transform (used by slam_toolbox and cover_all).
Heading comes from the IMU; the wheel-based heading is a fallback and is used to reject IMU jumps.

Calibration: drive straight ~1 m, measure it, then m_per_tick *= measured / reported_x.

  ros2 run my_robot odom --ros-args --params-file config/base_diff.yaml
"""
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Float64, Empty
from sensor_msgs.msg import Imu
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped
from tf2_ros import TransformBroadcaster

from my_robot.geom import wrap, yaw_from_quat


class Odom(Node):
    def __init__(self):
        super().__init__('odom')
        # pi * wheel_diameter / ticks_per_rev (Studica: 1464 ticks, 100 mm wheel)
        self.declare_parameter('m_per_tick', 0.0002146)
        # per wheel: +1 if the count grows when driving forward
        self.declare_parameter('enc_sign', [1.0, -1.0])
        self.declare_parameter(
            'enc_topics', ['/titan0/m_0/encoder', '/titan0/m_1/encoder']
        )  # [left, right]
        self.declare_parameter('track', 0.38)  # m
        self.declare_parameter('use_imu', True)
        self.declare_parameter('imu_topic', '/imu')
        self.declare_parameter('imu_sign', 1.0)
        # Ignore yaw jumps faster than the robot can turn (navX resets yaw after calibration).
        self.declare_parameter('imu_jump_rate', 4.0)  # rad/s
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('rate', 30.0)

        g = self.param
        self.k = g('m_per_tick')
        self.sign = list(g('enc_sign'))
        self.track = g('track')
        topics = list(g('enc_topics'))
        if len(topics) != 2 or len(self.sign) != 2:
            self.get_logger().error(
                'нужно 2 энкодера [левый, правый] в enc_topics и enc_sign, '
                f'а дано {len(topics)} и {len(self.sign)}'
            )
        self.use_imu = g('use_imu')
        self.imu_sign = g('imu_sign')
        self.odom_frame = g('odom_frame')
        self.base_frame = g('base_frame')

        self.enc = [None] * len(topics)
        self.prev = None
        self.imu_yaw = None
        self.imu_yaw0 = None  # IMU yaw that maps to odom yaw 0
        self.imu_t = None
        self.x = 0.0
        self.y = 0.0
        self.th = 0.0
        self.last_t = None
        self.last_log = 0.0

        for i, topic in enumerate(topics):
            self.create_subscription(Float64, topic, lambda m, i=i: self.enc_cb(i, m), 10)
        if self.use_imu:
            self.create_subscription(Imu, g('imu_topic'), self.imu_cb, qos_profile_sensor_data)
        self.pub = self.create_publisher(Odometry, '/odom', 10)
        # With the split setup odometry runs on the robot all the time; teach/mission reset it at
        # start.
        self.create_subscription(Empty, '/odom/reset', self.reset_cb, 10)
        self.tf = TransformBroadcaster(self)
        self.create_timer(1.0 / g('rate'), self.tick)
        self.get_logger().info(
            f'odom: m_per_tick={self.k:.7f}, imu={self.use_imu}, энкодеры {topics}'
        )

    def param(self, name):
        return self.get_parameter(name).value

    def reset_cb(self, _msg):
        self.x = self.y = self.th = 0.0
        self.prev = None  # next tick takes new zeros
        self.get_logger().info('одометрия ОБНУЛЕНА (/odom/reset)')

    def enc_cb(self, i, msg):
        self.enc[i] = msg.data

    def imu_cb(self, msg):
        self.imu_yaw = self.imu_sign * yaw_from_quat(msg.orientation)
        self.imu_t = self.now()

    def now(self):
        return self.get_clock().now().nanoseconds / 1e9

    def tick(self):
        t = self.now()
        if None in self.enc or (self.use_imu and self.imu_yaw is None):
            self.get_logger().warn(
                'жду энкодеры'
                + (' и IMU' if self.use_imu else '')
                + ' — драйвер Studica запущен?',
                throttle_duration_sec=3.0,
            )
            return
        if self.prev is None:
            self.prev = list(self.enc)
            self.imu_yaw0 = self.imu_yaw
            self.last_t = t
            return

        d = [(self.enc[i] - self.prev[i]) * self.k * self.sign[i] for i in range(len(self.enc))]
        self.prev = list(self.enc)
        dt = max(1e-3, t - self.last_t)
        self.last_t = t

        dl, dr = d[0], d[1]
        dx = (dl + dr) / 2.0
        dy = 0.0
        dth_wheels = (dr - dl) / self.track

        th_old = self.th
        imu_fresh = self.use_imu and self.imu_t is not None and t - self.imu_t < 0.5
        if imu_fresh:
            th_imu = wrap(self.imu_yaw - self.imu_yaw0)
            d_imu = wrap(th_imu - th_old)
            if (
                abs(d_imu) > self.get_parameter('imu_jump_rate').value * dt + 0.05
                and abs(d_imu - dth_wheels) > 0.1
            ):
                # Shift the IMU zero so the heading continues from the wheels.
                self.imu_yaw0 = wrap(self.imu_yaw0 + d_imu - dth_wheels)
                th_imu = wrap(self.imu_yaw - self.imu_yaw0)
                self.get_logger().warn(
                    f'IMU скачок {math.degrees(d_imu):+.1f}° за {dt * 1000:.0f} мс — '
                    'не верю, продолжаю по колёсам'
                )
            self.th = th_imu
        else:
            if self.use_imu and self.prev is not None:
                self.get_logger().warn('IMU молчит — угол по колёсам', throttle_duration_sec=5.0)
            self.th = wrap(self.th + dth_wheels)
        dth = wrap(self.th - th_old)

        # integrate with the mid-step heading
        mid = th_old + dth / 2.0
        c, s = math.cos(mid), math.sin(mid)
        self.x += dx * c - dy * s
        self.y += dx * s + dy * c

        self.publish(dx / dt, dy / dt, dth / dt)

        if t - self.last_log > 2.0:
            self.last_log = t
            self.get_logger().info(
                f'x={self.x:+.3f} y={self.y:+.3f} yaw={math.degrees(self.th):+.1f}°'
            )

    def publish(self, vx, vy, wz):
        stamp = self.get_clock().now().to_msg()
        qz, qw = math.sin(self.th / 2.0), math.cos(self.th / 2.0)

        tf = TransformStamped()
        tf.header.stamp = stamp
        tf.header.frame_id = self.odom_frame
        tf.child_frame_id = self.base_frame
        tf.transform.translation.x = self.x
        tf.transform.translation.y = self.y
        tf.transform.rotation.z = qz
        tf.transform.rotation.w = qw
        self.tf.sendTransform(tf)

        od = Odometry()
        od.header.stamp = stamp
        od.header.frame_id = self.odom_frame
        od.child_frame_id = self.base_frame
        od.pose.pose.position.x = self.x
        od.pose.pose.position.y = self.y
        od.pose.pose.orientation.z = qz
        od.pose.pose.orientation.w = qw
        od.twist.twist.linear.x = vx
        od.twist.twist.linear.y = vy
        od.twist.twist.angular.z = wz
        self.pub.publish(od)


def main():
    rclpy.init()
    node = Odom()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
