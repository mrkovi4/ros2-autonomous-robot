"""
Base class for autonomous tasks built on top of the coverage planner (no ROS).

A task owns a CoverCore for mapping, exploration and point-to-point planning, and runs its own
script as a generator that yields (v, w) every control tick. It exposes the same interface as
CoverCore (start, plan_step, follow_step, step, state, log, map, path, goal, stats), so the
cover_all node and sim_cover can host it unchanged.

Inputs from the host: grip_state (string from /gripper/state), feed_objects() for camera
detections and feed_markers() for ArUco sightings. Gripper and camera commands are collected
with take_cmds().
"""

import math

import numpy as np

try:
    from my_robot.cover_core import CoverCore
    from my_robot.geom import wrap
    from my_robot.mission_core import parse_grip
except ImportError:
    from cover_core import CoverCore
    from geom import wrap
    from mission_core import parse_grip

CAMERA = {
    'cam_x': 0.25,  # m, camera ahead of the robot center (gripper up, tilted forward)
    'cam_height': 0.30,  # m above the floor
    'cam_pitch_deg': 35.0,  # deg below horizontal
    'cam_hfov_deg': 60.0,
    'cam_vfov_deg': 45.0,
}


class TaskBase:
    defaults = {}

    def __init__(self, cover_params=None, params=None):
        self.p = dict(CAMERA)
        self.p.update(self.defaults)
        if params:
            self.p.update({k: v for k, v in params.items() if k in self.p})
        self.core = CoverCore(cover_params)
        self.trail = self.core.trail
        self.cmds = []
        self.task_state = 'IDLE'
        self.t = self.t0 = 0.0
        self.pose = None
        self.grip_state = None
        self.frames = []  # camera detections not processed yet: [(detections, pose)]
        self.marker_frames = []  # ArUco sightings not processed yet: [(sightings, pose, scan)]
        self._gen = None

    # interface shared with CoverCore
    @property
    def state(self):
        return 'DONE' if self.task_state == 'DONE' else self.core.state

    @property
    def log(self):
        return self.core.log

    @property
    def map(self):
        return self.core.map

    @property
    def path(self):
        return self.core.path

    @property
    def goal(self):
        return self.core.goal

    @property
    def last_scan(self):
        return self.core.last_scan

    @last_scan.setter
    def last_scan(self, scan):
        self.core.last_scan = scan

    def say(self, msg):
        self.core.say(msg)

    def start(self, t, pose):
        self.core.start(t, pose)
        self.t = self.t0 = t
        self.pose = pose
        self.task_state = 'RUN'
        self._gen = self._script()

    def plan_step(self, t, pose, scan=None, scan_pose=None):
        self.core.plan_step(t, pose, scan, scan_pose)

    def follow_step(self, t, pose):
        self.t, self.pose = t, pose
        if self.task_state != 'RUN':
            self.core.follow_step(t, pose)
            return 0.0, 0.0, 0.0
        try:
            v, w = next(self._gen)
        except StopIteration:
            self.task_state = 'DONE'
            self.core.hold()
            v, w = 0.0, 0.0
        return v, 0.0, w

    def step(self, t, pose, scan=None, scan_pose=None):
        self.plan_step(t, pose, scan, scan_pose)
        return self.follow_step(t, pose)

    def feed_objects(self, detections):
        """Queue a camera frame: detections with color/label, x, bottom, area (see vision.py)."""
        if self.pose is not None:
            self.frames = (self.frames + [(list(detections), self.pose)])[-10:]

    def feed_markers(self, sightings):
        """Queue ArUco sightings: dicts with code, num (or None) and x (-1..1)."""
        if self.pose is not None:
            frame = (list(sightings), self.pose, self.core.last_scan)
            self.marker_frames = (self.marker_frames + [frame])[-10:]

    def take_cmds(self):
        c, self.cmds = self.cmds, []
        return c

    def stats(self):
        return self.core.stats()

    def elapsed(self):
        return self.t - self.t0

    def _script(self):
        yield 0.0, 0.0

    # building blocks (generators)
    def _wait(self, sec):
        t_end = self.t + sec
        while self.t < t_end:
            yield 0.0, 0.0

    def _drive_core(self):
        """One tick of the planner's driver."""
        vx, _, wz = self.core.follow_step(self.t, self.pose)
        return vx, wz

    def _goto(self, x, y, tol=0.08, timeout=90.0):
        """Drive to (x, y) on the map. Returns True if reached within 0.25 m."""
        self.core.go_to(x, y, tol)
        t_end = self.t + timeout
        while self.core.state == 'GOTO' and self.t < t_end:
            yield self._drive_core()
        ok = self.core.state == 'ARRIVED' and (self.core.goto_err or 0.0) < 0.25
        self.core.hold()
        return ok

    def _go_home(self, timeout=180.0):
        self.core.go_home()
        t_end = self.t + timeout
        while self.core.state == 'HOME' and self.t < t_end:
            yield self._drive_core()
        return self.core.state == 'DONE'

    def _spin(self, w=0.5):
        """Turn in place by one full revolution (if there is room)."""
        if self.core.last_scan is not None and not self.core._can_rotate(self.core.last_scan):
            return False
        turned, prev = 0.0, self.pose[2]
        t_end = self.t + 2 * math.pi / w + 6.0
        while turned < 2 * math.pi and self.t < t_end:
            yield 0.0, w
            turned += abs(wrap(self.pose[2] - prev))
            prev = self.pose[2]
        yield 0.0, 0.0
        return True

    def _face(self, x, y, tol_deg=4.0, timeout=8.0):
        """Turn in place towards (x, y)."""
        t_end = self.t + timeout
        while self.t < t_end:
            err = wrap(math.atan2(y - self.pose[1], x - self.pose[0]) - self.pose[2])
            if abs(err) < math.radians(tol_deg):
                break
            yield 0.0, math.copysign(max(0.4, min(0.6, 1.5 * abs(err))), err)
        yield 0.0, 0.0

    def _drive_by(self, d, speed=0.08, timeout=None):
        """Drive straight by d m (negative = reverse). Returns the distance actually driven."""
        x0, y0, yaw0 = self.pose
        c, s = math.cos(yaw0), math.sin(yaw0)
        t_end = self.t + (timeout or 2.0 + abs(d) / (0.7 * speed))
        done = 0.0
        while self.t < t_end:
            done = (self.pose[0] - x0) * c + (self.pose[1] - y0) * s
            if abs(d - done) < 0.01:
                break
            if self.blocked(d - done < 0):
                self.say('препятствие по ходу — останавливаюсь')
                break
            yield math.copysign(speed, d - done), 0.0
        yield 0.0, 0.0
        return done

    def _lift(self, cmd, timeout=10.0):
        """Send a lift command ('up', 'down', 'lift 0.3') and wait until it is done."""
        self.cmds.append(cmd)
        goal = 1.0 if cmd == 'up' else 0.0 if cmd == 'down' else float(cmd.split()[1])
        t0 = self.t
        while self.t - t0 < timeout:
            yield 0.0, 0.0
            if self.t - t0 < 0.3:
                continue  # state is still from before the command
            _, lift, h = parse_grip(self.grip_state)
            if self.grip_state is None:
                return True  # no gripper connected
            if goal >= 0.999 and (lift == 'up' or (h is not None and h >= 0.99)):
                return True
            if goal <= 0.001 and (lift == 'down' or (h is not None and h <= 0.01)):
                return True
            if (
                0.001 < goal < 0.999
                and h is not None
                and abs(h - goal) < 0.06
                and not (lift or '').startswith(('moving', 'homing'))
            ):
                return True
        self.say(f'подъём: "{cmd}" не доехал за {timeout:.0f} с ({self.grip_state})')
        return False

    # helpers
    def free_spot(self, x, y):
        """Check that the robot can stand and turn in place at (x, y) on the current map."""
        core, m = self.core, self.core.map
        grid = core.rot_ok if core.rot_ok is not None else None
        i, j = m.cell(x, y)
        return grid is not None and m.inside(i, j) and bool(grid[i, j])

    def clearance(self, x, y, rmax=1.0):
        """Distance from (x, y) to the nearest wall or known object on the map, capped at rmax."""
        m = self.core.map
        st = self.core.st if self.core.st is not None else m.states()
        ci, cj = m.cell(x, y)
        k = int(math.ceil(rmax / m.res))
        i0, i1 = max(0, ci - k), min(m.n, ci + k + 1)
        j0, j1 = max(0, cj - k), min(m.n, cj + k + 1)
        best = rmax
        for i in range(i0, i1):
            for j in range(j0, j1):
                if st[i, j] == 2:  # OCC
                    wx, wy = m.world(i, j)
                    best = min(best, math.hypot(wx - x, wy - y))
        return best

    def _reachable(self, trav):
        """Cells reachable from the robot over `trav` (4-connected flood fill)."""
        m = self.core.map
        i, j = m.cell(*self.pose[:2])
        seed = np.zeros_like(trav)
        if not m.inside(i, j):
            return seed
        seed[max(0, i - 3):i + 4, max(0, j - 3):j + 4] = True
        reach = seed & trav
        while True:
            grown = reach.copy()
            grown[1:, :] |= reach[:-1, :]
            grown[:-1, :] |= reach[1:, :]
            grown[:, 1:] |= reach[:, :-1]
            grown[:, :-1] |= reach[:, 1:]
            grown &= trav
            if (grown == reach).all():
                return reach
            reach = grown

    def blocks_passage(self, x, y, radius, keep=()):
        """
        Check whether an object of `radius` at (x, y) would cut off part of the field.

        `keep` are points (e.g. home) that must stay reachable.
        """
        core, m = self.core, self.core.map
        if core.clr is None:
            return False
        # traversable in narrow mode: the planner squeezes through passages that way
        r = core.p['narrow_radius'] or core.p['robot_radius']
        trav = (core.st == 1) & (
            core.clr >= max(1, int(round((r + core.p['narrow_margin']) / m.res)))
        )
        disc = m._disc(x, y, radius + r)
        before = self._reachable(trav)
        after = self._reachable(trav & ~disc)
        for kx, ky in keep:
            i, j = m.cell(kx, ky)
            near = (slice(max(0, i - 3), i + 4), slice(max(0, j - 3), j + 4))
            if before[near].any() and not after[near].any():
                return True
        return int((before & ~after & ~disc).sum()) > 10

    def blocked(self, reverse=False):
        scan = self.core.last_scan
        return scan is not None and self.core._blocked(math.pi if reverse else 0.0, scan)

    def to_world(self, fwd, left, pose=None):
        x, y, yaw = pose or self.pose
        c, s = math.cos(yaw), math.sin(yaw)
        return x + fwd * c - left * s, y + fwd * s + left * c

    def to_robot(self, wx, wy):
        x, y, yaw = self.pose
        dx, dy = wx - x, wy - y
        c, s = math.cos(yaw), math.sin(yaw)
        return dx * c + dy * s, -dx * s + dy * c

    def ground_point(self, det):
        """
        Project a camera detection onto the floor: (forward, left) in the robot frame, or None.

        Uses the bottom edge of the blob and a pinhole model of the forward-tilted camera.
        """
        p = self.p
        below = math.radians(p['cam_pitch_deg']) + (det['bottom'] - 0.5) * math.radians(
            p['cam_vfov_deg']
        )
        if below <= math.radians(2.0):
            return None  # at or above the horizon
        dist = p['cam_height'] / math.tan(below)
        bearing = -det['x'] * math.radians(p['cam_hfov_deg']) / 2.0
        return p['cam_x'] + dist * math.cos(bearing), dist * math.sin(bearing)

    def marker_bearing(self, m):
        """Bearing of an ArUco sighting from the camera (rad, + = left)."""
        return -m['x'] * math.radians(self.p['cam_hfov_deg']) / 2.0

    def camera_ray_hit(self, bearing, scan, half_width_deg=3.0, flat=0.08):
        """
        Intersect the camera ray at `bearing` with a flat lidar surface: (fwd, left) or None.

        The camera is cam_x ahead of the center, so lidar points are compared by their bearing from
        the camera. None if the beams around the ray disagree by more than `flat` m (an edge or a
        corner, where the camera and the lidar may see different things).
        """
        if scan is None:
            return None
        a, r = scan
        lx, cx = self.core.p['laser_x'], self.p['cam_x']
        ds = []
        for ai, ri in zip(a, r):
            if not math.isfinite(ri) or ri < self.core.p['min_range']:
                continue
            px, py = lx + ri * math.cos(ai) - cx, ri * math.sin(ai)
            if abs(wrap(math.atan2(py, px) - bearing)) < math.radians(half_width_deg):
                ds.append(math.hypot(px, py))
        if len(ds) < 3 or max(ds) - min(ds) > flat:
            return None
        d = sorted(ds)[len(ds) // 2]
        return cx + d * math.cos(bearing), d * math.sin(bearing)
