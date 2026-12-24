#!/usr/bin/env python3
"""
Route follower for teach-and-repeat (no ROS). Drives the tank along poses from route.py.

Input: route poses [(x, y, yaw, dir)], dir +1 forward, -1 reverse, 0 turn in place.
step(t, pose, scan) -> (v, w, state), state is 'run', 'done' or 'blocked'.

Turn-in-place poses are reached by rotating to their heading. Driving segments use pure pursuit
on a carrot `look` meters ahead within the same direction; the robot stops and turns if the
heading error exceeds 40 deg. The final pose is reached within final_tol_m and then aligned to
its heading.

Safety: stop for obstacles inside the body corridor. Pedestals are below the lidar beam, so they
are passed in as `obstacles` (map frame) and treated like lidar points. In narrow passages the
robot slows down and keeps to the middle.
"""
import math

import numpy as np

try:
    from my_robot.geom import wrap
except ImportError:
    from geom import wrap

DEFAULTS = {
    'speed': 0.15,  # m/s
    'narrow_speed': 0.10,  # m/s in narrow passages
    'look': 0.25,  # m, carrot distance
    'accel': 0.4,  # m/s^2
    'ang_accel': 2.0,  # rad/s^2
    'k_yaw': 1.8,
    'max_wz': 0.6,
    'min_wz': 0.4,  # motors don't turn the robot below this
    'turn_tol_deg': 3.0,  # deg, intermediate turns
    'final_tol_m': 0.03,  # m, final position
    'final_tol_deg': 2.0,
    'half_length': 0.192,  # incl. the gripper
    'half_width': 0.215,
    'stop_dist': 0.05,  # m from the body to an obstacle ahead
    'narrow_gap': 0.10,  # walls closer than this on both sides = narrow
    'k_center': 2.0,
    'block_timeout': 3.0,  # s waiting at an obstacle before 'blocked'
    'turn_radius': 0.30,  # m, turning circle (center to the far corner + 1 cm)
    'stall_time': 2.5,  # s turning without heading change -> nudge 5 cm
    'stall_tries': 3,  # nudges before 'blocked'
    'slip_time': 2.5,  # s with |v| >= 4 cm/s ...
    'slip_dist': 0.03,  # m ... and moved less than this on the map -> wheel slip, 'blocked'
    'laser_x': 0.0,
    'laser_y': 0.0,
    'min_range': 0.12,
    'block_margin': 0.0,  # m added to each side of the stop corridor
    'self_margin': 0.01,  # m, lidar points inside the body + margin are the robot itself
    'corner_ext': 0.045,  # m, front corners: own points up to this far ahead of the frame ...
    'corner_strip': 0.03,  # m ... within this strip at the side edge
    'sweep_margin': 0.015,  # m clearance for the swept rectangle when turning
    'prep_dist': 0.6,  # m before a turn-in-place pose to check the space
    'prep_max': 0.06,  # m, max shift of a turn point
    'prep_blend': 0.35,  # m of approach used to blend the shift in
    'mem_time': 3.0,  # s to remember lidar points (the rear is blind)
}


class ReplayDriver:
    def __init__(self, poses, params=None, obstacles=None):
        self.p = dict(DEFAULTS)
        if params:
            self.p.update(params)
        self.obst = (
            np.array(obstacles, float).reshape(-1, 2)
            if obstacles is not None and len(obstacles)
            else None
        )
        self.pose = None
        self._last_scan = None
        self.poses = list(poses)
        self.k = 1 if len(self.poses) > 1 else 0
        self.v = 0.0
        self.w = 0.0
        self.last_t = None
        self.blocked_since = None
        self.final_phase = False
        self.state = 'run'
        self.log = []
        self.turn_t0 = None  # detect turning without heading change
        self.turn_yaw0 = 0.0
        self.stall_n = 0
        self.nudge_until = -1.0
        self.nudge_v = 0.0
        self.preturn_key = None  # turn we already looked for space for
        self.slip_ref = None  # (t, x, y) for slip detection
        self.mem = []  # (t, points in map frame) for mem_time
        self.mem_n = 0
        self.prep_done = set()  # turn points already shifted
        self._n_lidar = 0  # first N points of _pts() are lidar, the rest are pedestals
        self.block_pt = None  # (x, y, dir) of the blocking point in the robot frame
        self.block_why = ''  # reason for the mission log

    # lidar
    def _pts(self, scan):
        p = self.p
        a, r = scan
        ok = np.isfinite(r) & (r > p['min_range']) & (r < 1.2)
        px, py = p['laser_x'] + r[ok] * np.cos(a[ok]), p['laser_y'] + r[ok] * np.sin(a[ok])
        # Points inside the body (+ self_margin) are the robot itself, e.g. the front right corner.
        m = p['self_margin']
        own = (np.abs(px) <= p['half_length'] + m) & (np.abs(py) <= p['half_width'] + m)
        # The beam edge also hits the front corners (wheels, frame) a bit ahead of the body. Treat
        # a
        # narrow strip along the side edges up to corner_ext ahead as our own; the center stays
        # visible.
        W = p['half_width']
        own |= (
            (px > 0)
            & (px <= p['half_length'] + p['corner_ext'])
            & (np.abs(py) >= W - p['corner_strip'])
            & (np.abs(py) <= W + m)
        )
        px, py = px[~own], py[~own]
        self._n_lidar = len(px)  # lidar first, pedestals after
        if self.obst is not None and self.pose is not None:  # pedestals -> robot frame
            x, y, yaw = self.pose
            dx, dy = self.obst[:, 0] - x, self.obst[:, 1] - y
            c, s_ = math.cos(yaw), math.sin(yaw)
            ox, oy = dx * c + dy * s_, -dx * s_ + dy * c
            near = np.hypot(ox, oy) < 1.2
            px, py = np.r_[px, ox[near]], np.r_[py, oy[near]]
        return px, py

    # point memory and turn checks
    def _remember(self, t, scan):
        """
        Store points within 1.2 m in the map frame on every 2nd scan.

        Points older than mem_time are dropped.
        """
        self.mem_n += 1
        if scan is None or self.pose is None or self.mem_n % 2:
            return
        p = self.p
        a, r = scan
        ok = np.isfinite(r) & (r > p['min_range']) & (r < 1.2)
        lx, ly = p['laser_x'] + r[ok] * np.cos(a[ok]), p['laser_y'] + r[ok] * np.sin(a[ok])
        x, y, yaw = self.pose
        c, s_ = math.cos(yaw), math.sin(yaw)
        w = np.c_[x + lx * c - ly * s_, y + lx * s_ + ly * c][::2]
        self.mem = [m for m in self.mem if t - m[0] <= p['mem_time']] + [(t, w)]

    def _world_pts(self):
        parts = [m[1] for m in self.mem]
        if self.obst is not None:
            parts.append(self.obst)
        return np.vstack(parts) if parts else np.zeros((0, 2))

    def _sweep_free(self, cx, cy, yaw0, dyaw, pts):
        """
        Check that the body rectangle turning in place at (cx, cy) from yaw0 by dyaw misses `pts`.

        Only the swept area is checked, not the full turning circle.
        """
        p = self.p
        if len(pts) == 0:
            return True
        d = pts - (cx, cy)
        near = np.hypot(d[:, 0], d[:, 1]) < p['turn_radius'] + 0.05
        d = d[near]
        if len(d) == 0:
            return True
        m = p['sweep_margin']
        L, W = p['half_length'] + m, p['half_width'] + m
        for a in np.linspace(yaw0, yaw0 + dyaw, max(2, int(abs(dyaw) / math.radians(5)) + 2)):
            c, s_ = math.cos(a), math.sin(a)
            u = d[:, 0] * c + d[:, 1] * s_
            v = -d[:, 0] * s_ + d[:, 1] * c
            if np.any((np.abs(u) <= L) & (np.abs(v) <= W)):
                return False
        return True

    def _turn_run(self, j):
        n = len(self.poses)
        while j + 1 < n and self.poses[j + 1][3] == 0:
            j += 1
        return j

    def _prep_turn(self, k, mv):
        """
        Before a turn-in-place pose, check the swept area and shift the turn point if needed.

        Arriving 3 cm off the recorded path can put a body corner into a wall. Within prep_dist
        of the turn, look for a free point up to prep_max away and blend the approach towards it.
        """
        p = self.p
        n = len(self.poses)
        e = k
        while e + 1 < n and self.poses[e + 1][3] == mv:
            e += 1
        if e in self.prep_done or e + 1 >= n or self.poses[e + 1][3] != 0:
            return
        j = self._turn_run(e + 1)
        if j == n - 1:
            return  # don't move the final mark
        ex, ey, eyaw, _ = self.poses[e]
        x, y, _ = self.pose
        if math.hypot(ex - x, ey - y) > p['prep_dist']:
            return
        self.prep_done.add(e)
        dyaw = wrap(self.poses[j][2] - eyaw)
        if abs(dyaw) < math.radians(10):
            return
        pts = self._world_pts()
        if self._sweep_free(ex, ey, eyaw, dyaw, pts):
            return
        step = 0.01
        cand = [
            (dx, dy)
            for dx in np.arange(-p['prep_max'], p['prep_max'] + 1e-9, step)
            for dy in np.arange(-p['prep_max'], p['prep_max'] + 1e-9, step)
            if math.hypot(dx, dy) <= p['prep_max'] + 1e-9
        ]
        for dx, dy in sorted(cand, key=lambda c: math.hypot(*c)):
            if self._sweep_free(ex + dx, ey + dy, eyaw, dyaw, pts):
                self._shift(k, e, j, dx, dy)
                self.log.append(
                    'тесно для разворота впереди -> подруливаю на'
                    f' {dx * 100:+.0f} {dy * 100:+.0f} см'
                )
                return
        self.log.append('тесно для разворота впереди, рядом свободнее нет')

    def _shift(self, k, e, j, dx, dy):
        """
        Shift the end of segment k..e and the turn poses e+1..j.

        The segment end is blended over prep_blend m, the turn poses move as a whole.
        """
        blend = self.p['prep_blend']
        arc = 0.0
        for i in range(e, k - 1, -1):
            if i < e:
                arc += math.hypot(
                    self.poses[i + 1][0] - self.poses[i][0],
                    self.poses[i + 1][1] - self.poses[i][1],
                )
            wgt = max(0.0, 1.0 - arc / blend)
            if wgt <= 0.0:
                break
            x, y, yaw, mv = self.poses[i]
            self.poses[i] = (x + dx * wgt, y + dy * wgt, yaw, mv)
        for i in range(e + 1, j + 1):
            x, y, yaw, mv = self.poses[i]
            self.poses[i] = (x + dx, y + dy, yaw, mv)

    def _blocked(self, scan, sgn):
        if scan is None:
            return False
        p = self.p
        px, py = self._pts(scan)
        u = px * sgn  # along the motion direction
        # Corridor = body width + block_margin. A larger margin kept the robot stuck next to
        # objects
        # it had passed closely during recording.
        hit = (
            (u > 0)
            & (u < p['half_length'] + p['stop_dist'])
            & (np.abs(py) < p['half_width'] + p['block_margin'])
        )
        if hit.any():
            # log what blocks us
            i = int(np.argmin(np.where(hit, u, 9.0)))
            src = 'лидар' if i < self._n_lidar else 'пьедестал/предмет из записи'
            self.block_pt = (float(px[i]), float(py[i]), float(sgn))  # used to back off
            self.block_why = (
                f'{"задом" if sgn < 0 else "передом"}: {src} в {px[i] * 100:+.0f} см '
                f'вперёд, {py[i] * 100:+.0f} см влево от центра (точек {int(hit.sum())})'
            )
        return bool(hit.any())

    def _side(self, scan, sgn):
        """Return (left, right) side gaps along the motion if it is narrow on both sides."""
        if scan is None:
            return None
        p = self.p
        px, py = self._pts(scan)
        u, w = px * sgn, py * sgn  # motion frame: everything flips when reversing
        band = (u > -0.10) & (u < p['half_length'] + 0.10)
        left, right = w[band & (w > 0)], -w[band & (w < 0)]
        lim = p['half_width'] + p['narrow_gap']
        if left.size and right.size and left.min() < lim and right.min() < lim:
            return float(left.min()), float(right.min())
        return None

    # smoothing
    def _out(self, t, v, w):
        dt = 0.05 if self.last_t is None else min(0.2, max(1e-3, t - self.last_t))
        self.last_t = t
        p = self.p
        dv, dw = p['accel'] * dt, p['ang_accel'] * dt
        v = self.v + max(-dv, min(dv, v - self.v))
        if abs(v) < 0.02 and abs(w) >= p['min_wz'] and abs(self.w) < p['min_wz']:
            self.w = math.copysign(p['min_wz'], w)  # start turning at min_wz (motor dead zone)
        w = self.w + max(-dw, min(dw, w - self.w))
        self.v, self.w = v, w
        return v, w

    def _preturn(self, t, key, dyaw):
        """
        Before turning in place by dyaw, nudge along our axis (+-10 cm) if the swept area is busy.

        Only the swept area (plus remembered points) is checked: checking the full circle reports
        "no space" almost everywhere and moves the robot away from the mark.
        Returns True if a nudge started.
        """
        if self.preturn_key == key or self.pose is None:
            return False
        self.preturn_key = key
        x, y, yaw = self.pose
        pts = self._world_pts()
        if self._sweep_free(x, y, yaw, dyaw, pts):
            return False
        c, s_ = math.cos(yaw), math.sin(yaw)
        for s in sorted(np.arange(-0.10, 0.101, 0.01), key=abs):
            if self._sweep_free(x + s * c, y + s * s_, yaw, dyaw, pts):
                if abs(s) < 0.005:
                    return False
                self.nudge_v = math.copysign(0.08, s)
                self.nudge_until = t + abs(s) / 0.08
                self.log.append(f'тесно для разворота -> сдвиг {s * 100:+.0f} см')
                return True
        self.log.append('тесно для разворота, места рядом нет — пробую как есть')
        return False

    def _turn(self, t, err, tol, total=None):
        p = self.p
        if abs(err) < math.radians(tol):
            self.turn_t0 = None
            return None
        if abs(err) > math.radians(10) and self._preturn(
            t, (self.k, self.final_phase), err if total is None else total
        ):
            return self._out(t, 0.0, 0.0)
        # stuck on a corner: turning but the heading doesn't change
        yaw = self.pose[2] if self.pose else 0.0
        if self.turn_t0 is None or abs(wrap(yaw - self.turn_yaw0)) > math.radians(3):
            self.turn_t0, self.turn_yaw0 = t, yaw
        elif t - self.turn_t0 > p['stall_time']:
            self.stall_n += 1
            self.turn_t0 = None
            if self.stall_n > p['stall_tries']:
                self.state = 'blocked'
                self.log.append('не могу развернуться — упираюсь')
                return self._out(t, 0.0, 0.0)
            # nudge ~5 cm towards the freer side, alternating direction
            self.nudge_v = 0.10 * (1 if self.stall_n % 2 else -1) * self._roomier_side()
            self.nudge_until = t + 0.5
            self.log.append(
                f'упёрся при развороте -> сдвиг {"вперёд" if self.nudge_v > 0 else "назад"}'
            )
        w = math.copysign(max(p['min_wz'], min(p['max_wz'], p['k_yaw'] * abs(err))), err)
        return self._out(t, 0.0, w)

    def _roomier_side(self):
        """+1 if there is more room in front, -1 if behind (last scan)."""
        if self._last_scan is None:
            return -1
        px, py = self._pts(self._last_scan)
        near = np.hypot(px, py) < 0.45
        return 1 if np.sum(near & (px < 0)) > np.sum(near & (px > 0)) else -1

    # main step
    def step(self, t, pose, scan=None):
        p = self.p
        x, y, yaw = pose
        self.pose = pose
        self._last_scan = scan
        self._remember(t, scan)
        if t < self.nudge_until:  # nudge in progress
            return self.nudge_v, 0.0, 'run'
        n = len(self.poses)
        if self.state != 'run' or n == 0:
            v, w = self._out(t, 0.0, 0.0)
            return v, w, self.state
        # final pose reached: rotate to its heading
        if self.final_phase:
            fx, fy, fyaw, _ = self.poses[-1]
            r = self._turn(t, wrap(fyaw - yaw), p['final_tol_deg'])
            if r is None:
                self.state = 'done'
                self.log.append(
                    f'приехал: ошибка {math.hypot(fx - x, fy - y) * 100:.1f} см, '
                    f'{math.degrees(wrap(fyaw - yaw)):+.1f}°'
                )
                return 0.0, 0.0, 'done'
            return r[0], r[1], 'run'
        # skip poses we have already passed
        while self.k < n:
            tx, ty, tyaw, mv = self.poses[self.k]
            if mv == 0:
                break
            px, py = self.poses[self.k - 1][:2]
            dx, dy = tx - px, ty - py
            L = math.hypot(dx, dy) or 1e-6
            along = ((x - tx) * dx + (y - ty) * dy) / L  # > 0: already past it
            last = self.k == n - 1
            if (not last and along > -0.01) or (
                last and (along > -0.005 or math.hypot(tx - x, ty - y) < p['final_tol_m'])
            ):
                if last:
                    self.final_phase = True
                    return self.step(t, pose, scan)
                self.k += 1
                continue
            break
        if self.k >= n:
            self.final_phase = True
            return self.step(t, pose, scan)
        tx, ty, tyaw, mv = self.poses[self.k]
        # turn in place
        if mv == 0:
            r = self._turn(
                t,
                wrap(tyaw - yaw),
                p['turn_tol_deg'],
                total=wrap(self.poses[self._turn_run(self.k)][2] - yaw),
            )
            if r is None:
                self.k += 1
                if self.k >= n:
                    self.final_phase = True
                return self.step(t, pose, scan) if self.k < n else (0.0, 0.0, 'run')
            return r[0], r[1], 'run'
        # drive: carrot on the route ahead (same direction)
        self._prep_turn(self.k, mv)
        tx, ty, tyaw, mv = self.poses[self.k]  # may have been shifted
        sgn = float(mv)
        cx, cy = tx, ty
        arc, prev = math.hypot(tx - x, ty - y), (tx, ty)
        for j in range(self.k + 1, n):
            qx, qy, _, qmv = self.poses[j]
            if qmv != mv:
                break
            arc += math.hypot(qx - prev[0], qy - prev[1])
            prev = (qx, qy)
            if arc > p['look']:
                break
            cx, cy = qx, qy
        motion = yaw if sgn > 0 else wrap(yaw + math.pi)
        err = wrap(math.atan2(cy - y, cx - x) - motion)
        if math.hypot(cx - x, cy - y) < 0.03:
            err = wrap((tyaw if sgn > 0 else wrap(tyaw + math.pi)) - motion)
        # far off heading: stop and turn
        if abs(err) > math.radians(40):
            r = self._turn(t, err, 1.0)
            return (r[0], r[1], 'run') if r else (0.0, 0.0, 'run')
        # safety
        if self._blocked(scan if scan is not None else (np.zeros(0), np.zeros(0)), sgn):
            if self.blocked_since is None:
                self.blocked_since = t
                self.log.append('препятствие по ходу — жду')
            if t - self.blocked_since > p['block_timeout']:
                self.state = 'blocked'
            self.v = self.w = 0.0  # stopped: accelerate from zero later
            self.last_t = t
            return 0.0, 0.0, self.state
        self.blocked_since = None
        speed = p['speed']
        w = p['k_yaw'] * err
        side = self._side(scan, sgn)
        if side is not None:
            dl, dr = side
            speed = p['narrow_speed']
            # More room on the left of the motion direction -> steer left. Same sign forward and
            # reverse.
            w += max(-0.3, min(0.3, p['k_center'] * (dl - dr)))
        w = max(-p['max_wz'], min(p['max_wz'], w))
        v = sgn * speed * max(0.3, math.cos(err))
        # slow down for the last pose
        if self.k == n - 1:
            v = sgn * min(abs(v), max(0.05, 0.8 * math.hypot(tx - x, ty - y)))
        v, w = self._out(t, v, w)
        # Wheel slip: we command motion but the SLAM pose doesn't change (e.g. reversing into a
        # wall
        # the lidar can't see).
        if abs(v) >= 0.04:
            if self.slip_ref is None:
                self.slip_ref = (t, x, y)
            elif t - self.slip_ref[0] > p['slip_time']:
                if math.hypot(x - self.slip_ref[1], y - self.slip_ref[2]) < p['slip_dist']:
                    self.state = 'blocked'
                    self.block_pt = (0.0, 0.0, 1.0 if v > 0 else -1.0)
                    self.block_why = (
                        f'буксую: команда ехать {"задом" if v < 0 else "передом"} '
                        f'{p["slip_time"]:.1f} с, а по карте сдвинулся меньше '
                        f'{p["slip_dist"] * 100:.0f} см (стена сзади? колёса?)'
                    )
                    return self._out(t, 0.0, 0.0) + ('blocked',)
                self.slip_ref = (t, x, y)
        else:
            self.slip_ref = None
        return v, w, 'run'
