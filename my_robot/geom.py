"""
Geometry helpers and LaserScan conversion shared by nodes, cores and simulators (no ROS deps).

The lidar may be mounted backwards and/or mirrored, so scan angles are converted as:
  robot_angle = front_offset - scan_angle   (scan_mirror = true)
  robot_angle = scan_angle - front_offset   (scan_mirror = false)
"""

import math

import numpy as np


def wrap(a):
    """Wrap an angle to [-pi, pi)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_from_quat(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def parse_body_mask(flat):
    """
    Parse the body mask parameter: flat list of [angle_from, angle_to, max_range, ...] triples.

    Angles are in degrees in the robot frame, ranges in meters. [0.0] means no mask.
    """
    bm = list(flat)
    return [bm[i:i + 3] for i in range(0, len(bm) - 2, 3)]


def robot_angles(msg, off, mirror):
    """Beam angles in the robot frame, wrapped to [-pi, pi). `off` is front_offset in radians."""
    a_s = msg.angle_min + np.arange(len(msg.ranges)) * msg.angle_increment
    a_r = (off - a_s) if mirror else (a_s - off)
    return (a_r + math.pi) % (2 * math.pi) - math.pi


def body_sectors(a_r, body):
    """Per-sector beam masks for the body mask. A sector may cross +-180 deg."""
    deg = np.degrees(a_r)
    out = []
    for a1, a2, rmax in body:
        sec = ((deg >= a1) & (deg <= a2)) if a1 <= a2 else ((deg >= a1) | (deg <= a2))
        out.append((sec, rmax))
    return out


def apply_body_mask(a_r, r, body):
    """Return a copy of `r` with points on the robot body set to inf."""
    r = np.array(r, dtype=np.float64)
    for sec, rmax in body_sectors(a_r, body):
        r[sec & (r <= rmax)] = np.inf
    return r


def robot_scan(msg, off, mirror, body):
    """Convert a LaserScan to (robot-frame angles, ranges with the body masked out)."""
    a_r = robot_angles(msg, off, mirror)
    return a_r, apply_body_mask(a_r, msg.ranges, body)


def imu_drift_deg_s(samples, window):
    """
    IMU yaw drift in deg/s over the last `window` seconds of (time, yaw) samples.

    Returns None if the samples cover less than 80% of the window.
    """
    if len(samples) < 5:
        return None
    t_end = samples[-1][0]
    pts = [(t, y) for t, y in samples if t >= t_end - window]
    if len(pts) < 5 or pts[-1][0] - pts[0][0] < 0.8 * window:
        return None
    tot = sum(
        wrap(y2 - y1) for (_, y1), (_, y2) in zip(pts[:-1], pts[1:])
    )
    return abs(math.degrees(tot)) / (pts[-1][0] - pts[0][0])


def clock_skew(skews):
    """Return the median clock offset between this machine and scan stamps (0 without scans)."""
    return sorted(skews)[len(skews) // 2] if skews else 0.0


def scan_rate_hz(times, now, window=2.0):
    """Return scans per second over the last `window` seconds."""
    return sum(1 for t in times if t >= now - window) / window
