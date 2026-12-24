#!/usr/bin/env python3
"""
Route recording for teach-and-repeat (no ROS, used by teach.py and the simulators).

Recorded data, saved to ~/teach.yaml:
  path        poses [x, y, yaw, dir] every step_m meters or step_deg degrees;
              dir is +1 forward, -1 reverse, 0 turning in place
  marks       button marks: pedestal (where to stand to grasp), drop (where to put objects),
              marker (where to look at an ArUco marker); each keeps its path_index
  start_scan  lidar points at the start, used later to check the start placement (ICP)

Poses are in the SLAM map of this recording, which starts at the start pose.
"""
import math
import time

import numpy as np
import yaml

try:
    from my_robot.geom import wrap
except ImportError:
    from geom import wrap


class TeachRecorder:
    def __init__(self, step_m=0.05, step_deg=15.0):
        self.step_m = step_m
        self.step_rad = math.radians(step_deg)
        self.path = []  # [x, y, yaw, dir]
        self.marks = []
        self.start_scan = None  # [[x, y], ...] in the robot frame
        self.start_pose = None

    def add_pose(self, x, y, yaw):
        """Call every tick; returns True if the pose was added to the path."""
        if self.start_pose is None:
            self.start_pose = [x, y, yaw]
        if not self.path:
            self.path.append([x, y, yaw, 0])
            return True
        lx, ly, lyaw = self.path[-1][:3]
        d = math.hypot(x - lx, y - ly)
        dyaw = abs(wrap(yaw - lyaw))
        if d < self.step_m and dyaw < self.step_rad:
            return False
        # Direction is the projection of the step on the heading. Turning in place with SLAM noise
        # (1-2 cm) also counts as 0: the heading changes much more than the position.
        if d < 0.03 or dyaw > 5.0 * d:
            mv = 0
        else:
            mid = lyaw + wrap(yaw - lyaw) / 2
            mv = 1 if (x - lx) * math.cos(mid) + (y - ly) * math.sin(mid) >= 0 else -1
        self.path.append([x, y, yaw, mv])
        return True

    def mark(self, kind, x, y, yaw, label=None):
        """
        Add a mark at the given pose and return a log line.

        kind is pedestal, drop or marker.
        """
        self.add_pose(x, y, yaw)
        # make sure the mark points at the latest pose
        lx, ly, lyaw = self.path[-1][:3]
        if math.hypot(x - lx, y - ly) > 0.005 or abs(wrap(yaw - lyaw)) > 0.01:
            self.path.append([x, y, yaw, 0])
        n = sum(1 for m in self.marks if m['kind'] == kind) + 1
        m = {
            'kind': kind,
            'id': n,
            'pose': [round(x, 4), round(y, 4), round(yaw, 4)],
            'path_index': len(self.path) - 1,
            'label': label,
        }
        self.marks.append(m)
        name = {'pedestal': 'ПЬЕДЕСТАЛ', 'drop': 'ЗОНА СБРОСА', 'marker': 'ТОЧКА МАРКЕРА'}.get(
            kind, kind
        )
        return f'{name} {n} — метка: ({x:.2f}, {y:.2f}, {math.degrees(yaw):.0f}°)' + (
            f', предмет: {label}' if label else ''
        )

    def undo(self):
        if not self.marks:
            return 'нечего отменять'
        m = self.marks.pop()
        return f'отменена метка {m["kind"]} {m["id"]}'

    def set_start_scan(self, pts):
        self.start_scan = [[round(float(x), 4), round(float(y), 4)] for x, y in pts]

    def to_dict(self):
        return {
            'created': time.strftime('%Y-%m-%d %H:%M:%S'),
            'start_pose': [round(v, 4) for v in (self.start_pose or [0, 0, 0])],
            'path': [
                [round(p[0], 4), round(p[1], 4), round(p[2], 4), int(p[3])] for p in self.path
            ],
            'marks': self.marks,
            'start_scan': self.start_scan or [],
        }

    def save(self, path):
        d = self.to_dict()
        with open(path, 'w') as f:
            f.write(
                '# teach.yaml — запись проезда (teach). path: [x, y, курс(рад), ход +1/-1/0]\n'
            )
            f.write(f'# точек следа: {len(d["path"])}, меток: {len(d["marks"])}\n')
            yaml.safe_dump(
                d, f, allow_unicode=True, default_flow_style=None, sort_keys=False, width=120
            )
        return d

    @staticmethod
    def load(path):
        with open(path) as f:
            return yaml.safe_load(f)


def scan_to_points(angles, ranges, laser_x=0.0, laser_y=0.0, min_r=0.12, max_r=6.0, step=1):
    """Scan with robot-frame angles -> (x, y) points in the robot frame."""
    a = np.asarray(angles, dtype=float)[::step]
    r = np.asarray(ranges, dtype=float)[::step]
    ok = np.isfinite(r) & (r > min_r) & (r < max_r)
    return np.c_[laser_x + r[ok] * np.cos(a[ok]), laser_y + r[ok] * np.sin(a[ok])]


def body_gap(pts, front, rear, half_width):
    """
    Return the gap from the robot rectangle to the nearest point, m.

    0 inside the rectangle, 9 if there are no points.
    """
    p = np.asarray(pts, dtype=float).reshape(-1, 2)
    if len(p) == 0:
        return 9.0
    x, y = p[:, 0], p[:, 1]
    dx = np.where(x > front, x - front, np.where(x < -rear, -rear - x, 0.0))
    dy = np.maximum(np.abs(y) - half_width, 0.0)
    return float(np.min(np.hypot(dx, dy)))
