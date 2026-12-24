#!/usr/bin/env python3
"""
Coverage planner for the cover_all task: visit all reachable parts of the field and return home.

Pure Python + numpy, no ROS: runs in sim_cover.py and inside the cover_all node.

Algorithm:
  1. Build an occupancy grid from the lidar (5 cm cells, log-odds).
  2. Split the field into coverage cells (default 40 cm); each gets a target point with the
     largest clearance from walls.
  3. Drive to the nearest unvisited target by path length (Dijkstra on the grid).
  4. A target is visited when the robot center passes close to it.
  5. No reachable targets left: drive to frontiers (free/unknown border) to explore.
  6. Nothing left: go home. A time limit, unreachable-target skipping and an emergency stop
     are on top of that.

The base is a tank (forward/back and turn in place, vy is always 0). The planner decides where
to go, the driver turns towards the carrot first and may reverse to targets behind it when there
is no room to turn. robot_radius is the turning circle radius (center to the farthest corner).

Frames: world x, y in meters and yaw in radians (odometry/SLAM pose); robot frame x forward,
y left. Scans are passed in the robot frame (angles, ranges); the node does the lidar mounting
conversion.

  core = CoverCore(params)              # params override DEFAULTS
  core.start(t, pose)                   # once, pose = (x, y, yaw)
  vx, vy, wz = core.step(t, pose, scan) # every tick, scan = (angles, ranges) or None
  core.state                            # 'IDLE', 'SPIN', 'COVER', 'HOME', 'DONE'

Tasks built on top can also send the robot to a point with go_to() (state 'GOTO', then
'ARRIVED') or take over driving with hold() while the map keeps updating; resume() goes back
to coverage.
"""

import heapq
import math

import numpy as np

try:
    from my_robot.geom import wrap
except ImportError:
    from geom import wrap


DEFAULTS = {
    # robot
    'robot_radius': 0.21,  # m, center to the farthest body point
    'hard_margin': 0.02,  # m, minimum wall clearance in normal mode
    # m, how much farther a target behind a narrow passage may be to take it right away
    'narrow_detour': 1.5,
    # m, clearance for the second (narrow) pass once everything else is covered
    'narrow_margin': 0.0,
    # m, preferred clearance on top of hard_margin (driving inside it costs more)
    'safety_margin': 0.08,
    'laser_x': 0.155,  # m, lidar position relative to the robot center
    'laser_y': 0.0,  # m
    'min_range': 0.12,  # m, closer points are the body or noise
    'max_range': 5.0,  # m
    # map
    'map_size': 12.0,  # m, map side, the start is in the center
    'map_res': 0.05,  # m, cell size
    # Field bounds in the start frame [xmin, xmax, ymin, ymax] (x = initial heading). Everything
    # outside is treated as a wall. cover_all accepts the simpler `field` parameter instead.
    'bounds': None,
    # coverage
    # m, coverage cell size; smaller = denser and slower
    'cover_cell': 0.40,
    'visit_tol': 0.20,  # m, a target counts as visited when the robot center passes this close
    'min_frontier': 4,  # cells, smaller frontiers are noise
    'edge_bonus': 0.15,  # m per unvisited neighbour (avoids leaving holes behind)
    # motion
    'speed': 0.18,  # m/s; 0.18 keeps the SLAM map clean
    'min_speed': 0.06,  # m/s, motor dead zone
    'lookahead': 0.55,  # m, carrot distance along the path
    'k_yaw': 1.5,  # heading P gain
    'accel': 0.4,  # m/s^2
    'k_turn': 0.25,  # m per rad: penalty for targets that need a turn, keeps paths straight
    'max_wz': 0.6,  # rad/s; faster turns smear the SLAM map
    'min_wz': 0.5,  # rad/s, minimum turn rate the motors can do
    'yaw_deadband': 8.0,  # deg, smaller heading errors are ignored
    'stop_dist': 0.06,  # m from the body to an obstacle ahead -> stop
    'narrow_gap': 0.10,  # m, walls closer than this on both sides = narrow passage
    'narrow_speed': 0.12,  # m/s
    'k_center': 2.5,  # centering gain in narrow passages
    'spin_at_start': True,  # turn 360 deg at start to see everything
    'spin_wz': 0.5,  # rad/s
    # tank driver
    'rot_thresh': 35.0,  # deg, carrot further to the side -> turn in place first
    # reverse to targets behind when there is no room to turn or the target is close
    'allow_reverse': True,
    'reverse_max': 0.5,  # m, reverse only to close targets; farther ones need a turn first
    # (the lidar sees poorly behind: mast and body mask)
    # always face a narrow passage forward; False picks the closer of forward/reverse
    'narrow_forward': False,
    'reverse_wait': 4.0,  # s without room to turn -> reverse anyway
    'ang_accel': 2.0,  # rad/s^2
    # m, turning circle (0 = robot_radius); lidar points inside it forbid turning
    'turn_radius': 0.0,
    'half_length': 0.0,  # m, center to front/back incl. the gripper; 0 = robot_radius
    'half_width': 0.0,  # m, center to the side incl. wheels; 0 = robot_radius
    'front_length': 0.0,  # m, center to the frontmost point; 0 = half_length
    'rear_length': 0.0,  # m, center to the rear edge; 0 = half_length
    # m, robot "radius" in the narrow pass (half width + skew allowance); 0 = robot_radius
    'narrow_radius': 0.0,
    # reliability
    'time_limit': 720.0,  # s, then go home
    'goal_timeout': 15.0,  # s per target before skipping it
    'replan_period': 1.0,  # s
    'home_tol': 0.08,  # m
    'home_direct': 0.5,  # m, closer than this drive straight to the start point
    'home_timeout': 60.0,  # s; within 25 cm of home after this counts as home
    # Dead-end ban: after ban_after back-offs at the same spot (ban_near) the area in front is
    # blocked for ban_time s, so the planner routes around it.
    'ban_after': 3,
    'ban_near': 0.10,  # m
    'ban_radius': 0.12,  # m
    'ban_time': 30.0,  # s
}

UNKNOWN, FREE, OCC = 0, 1, 2
# goal kinds that lead to a fixed point (home or an external go_to target)
POINT_GOALS = ('home', 'home_near', 'goto', 'goto_near')


class GridMap:
    """Log-odds occupancy grid: > 0 likely wall, < 0 likely free, 0 unknown."""

    HIT, MISS, CLAMP, THR = 0.9, 0.35, 4.0, 0.6

    def __init__(self, cx, cy, size, res, bounds=None, frame=None):
        self.res = res
        self.n = int(round(size / res))
        self.ox = cx - size / 2.0  # world coordinates of the map corner
        self.oy = cy - size / 2.0
        self.lo = np.zeros((self.n, self.n), dtype=np.float32)
        # cells outside the field bounds count as walls
        self.outside = np.zeros((self.n, self.n), dtype=bool)
        self.objects = np.zeros((self.n, self.n), dtype=bool)  # see add_obstacle()
        if bounds is not None:
            # bounds are given in the start frame
            x0, y0, yaw0 = frame if frame is not None else (0.0, 0.0, 0.0)
            xmin, xmax, ymin, ymax = bounds
            xs = self.ox + (np.arange(self.n) + 0.5) * res
            ys = self.oy + (np.arange(self.n) + 0.5) * res
            X, Y = np.meshgrid(xs - x0, ys - y0, indexing='ij')
            c, s = math.cos(yaw0), math.sin(yaw0)
            u = X * c + Y * s
            v = -X * s + Y * c
            self.outside = (u < xmin) | (u > xmax) | (v < ymin) | (v > ymax)

    def cell(self, x, y):
        return int((x - self.ox) / self.res), int((y - self.oy) / self.res)

    def world(self, i, j):
        return self.ox + (i + 0.5) * self.res, self.oy + (j + 0.5) * self.res

    def inside(self, i, j):
        return 0 <= i < self.n and 0 <= j < self.n

    def states(self):
        s = np.full((self.n, self.n), UNKNOWN, dtype=np.int8)
        s[self.lo < -self.THR] = FREE
        s[self.lo > self.THR] = OCC
        s[self.outside | self.objects] = OCC
        return s

    def update(self, pose, angles, ranges, laser_xy, min_r, max_r):
        x, y, yaw = pose
        ok = np.isfinite(ranges) & (ranges > min_r) & (ranges < max_r)
        a = angles[ok]
        r = ranges[ok]
        if r.size == 0:
            return
        # lidar position in the world
        lx = x + laser_xy[0] * math.cos(yaw) - laser_xy[1] * math.sin(yaw)
        ly = y + laser_xy[0] * math.sin(yaw) + laser_xy[1] * math.cos(yaw)
        wa = a + yaw
        ca, sa = np.cos(wa), np.sin(wa)

        # free cells along each beam, up to (not including) the hit
        step = self.res * 0.5
        k = np.arange(int(max_r / step) + 1, dtype=np.float32) * step
        d = k[None, :]  # (1, K)
        mask = d < (r[:, None] - self.res)  # (N, K)
        px = (lx + ca[:, None] * d)[mask]
        py = (ly + sa[:, None] * d)[mask]
        self._add(px, py, -self.MISS)

        # hits
        hx = lx + ca * r
        hy = ly + sa * r
        self._add(hx, hy, +self.HIT)
        np.clip(self.lo, -self.CLAMP, self.CLAMP, out=self.lo)

    def _add(self, px, py, val):
        i = ((px - self.ox) / self.res).astype(np.int64)
        j = ((py - self.oy) / self.res).astype(np.int64)
        ok = (i >= 0) & (i < self.n) & (j >= 0) & (j < self.n)
        lin = np.unique(i[ok] * self.n + j[ok])  # each cell once per scan
        self.lo.flat[lin] += val

    def _disc(self, x, y, radius):
        xs = self.ox + (np.arange(self.n) + 0.5) * self.res
        ys = self.oy + (np.arange(self.n) + 0.5) * self.res
        X, Y = np.meshgrid(xs, ys, indexing='ij')
        return (X - x) ** 2 + (Y - y) ** 2 <= radius**2

    def add_obstacle(self, x, y, radius):
        """Mark a disc as a wall: objects below the lidar beam that the robot must not run over."""
        self.objects |= self._disc(x, y, radius)

    def remove_obstacle(self, x, y, radius):
        self.objects &= ~self._disc(x, y, radius)

    def clear_disc(self, x, y, radius):
        """Mark a disc under the robot as free (the lidar can't see below itself)."""
        ci, cj = self.cell(x, y)
        rc = int(math.ceil(radius / self.res))
        for di in range(-rc, rc + 1):
            for dj in range(-rc, rc + 1):
                if di * di + dj * dj <= rc * rc:
                    i, j = ci + di, cj + dj
                    if self.inside(i, j):
                        self.lo[i, j] = min(self.lo[i, j], -self.CLAMP)

    def clear_rect(self, x, y, yaw, front, rear, half_w):
        """
        Mark the robot rectangle as free.

        Only the body, not the turning circle: with the long gripper a circle would erase real
        walls.
        """
        c, s = math.cos(yaw), math.sin(yaw)
        st = self.res * 0.5
        for u in np.arange(-rear, front + 1e-6, st):
            for w in np.arange(-half_w, half_w + 1e-6, st):
                i, j = self.cell(x + u * c - w * s, y + u * s + w * c)
                if self.inside(i, j):
                    self.lo[i, j] = min(self.lo[i, j], -self.CLAMP)


def clearance_cells(occ, kmax):
    """
    Distance in cells to the nearest wall, capped at kmax + 1.

    Walls are grown layer by layer, alternating 4- and 8-neighbourhoods to approximate a circle.
    """
    n0, n1 = occ.shape
    dist = np.full(occ.shape, kmax + 1, dtype=np.int16)
    dist[occ] = 0
    cur = occ.copy()
    for k in range(1, kmax + 1):
        grown = cur.copy()
        grown[1:, :] |= cur[:-1, :]
        grown[:-1, :] |= cur[1:, :]
        grown[:, 1:] |= cur[:, :-1]
        grown[:, :-1] |= cur[:, 1:]
        if k % 2 == 0:  # diagonals every other layer
            grown[1:, 1:] |= cur[:-1, :-1]
            grown[:-1, :-1] |= cur[1:, 1:]
            grown[1:, :-1] |= cur[:-1, 1:]
            grown[:-1, 1:] |= cur[1:, :-1]
        new = grown & ~cur
        dist[new] = k
        cur = grown
    return dist


class CoverCore:
    def __init__(self, params=None):
        self.p = dict(DEFAULTS)
        if params:
            self.p.update({k: v for k, v in params.items() if v is not None or k == 'bounds'})
        self.state = 'IDLE'
        self.log = []  # messages for the ROS node
        self.trail = []  # trajectory for the simulator

    def say(self, msg):
        self.log.append(msg)

    def start(self, t, pose):
        p = self.p
        self.home = (pose[0], pose[1], pose[2])
        self.t0 = t
        self.map = GridMap(pose[0], pose[1], p['map_size'], p['map_res'], p['bounds'], self.home)
        self._clear_body(pose, 1.0)
        self.visited = set()  # visited coverage cells
        self.blacklist = set()  # coverage cells we failed to reach
        self.bad_frontier = []  # frontier points that didn't open up
        self.goal = None  # (x, y, kind, key), kind is 'cover', 'frontier' or one of POINT_GOALS
        self.goal_t = t
        self.path = []  # [(x, y), ...]
        self.last_plan = -1e9
        self.spin_acc = 0.0
        self.prev_yaw = pose[2]
        self.blocked_since = None
        self.n_targets = 0
        self.attempts = {}  # how many times each coverage cell was chosen
        self._done_since = None  # first time no targets were found
        self.margin = p['hard_margin']  # current wall clearance (lowered in narrow mode)
        self._last_vw = (0.0, 0.0)  # last world velocity, used for smoothing and target choice
        self._last_v = 0.0
        self._last_w = 0.0
        self._reverse = False
        self._noroom_t = None  # since when the target is behind and there is no room to turn
        self._align = None  # narrow passage entry maneuver, see _diff_align
        self._last_t = None
        self._turn_sign = 0
        self._narrow_chk = -1e9  # last search for targets behind narrow passages
        self._narrow_goal = None  # target that enabled narrow mode
        self._plan_msg = (0, [])  # (version, path) from planner to driver
        self._plan_used = 0
        self.fnow = t
        # stuck detection; initialized here because the driver may run before the first plan
        self._prog = (t, pose[0], pose[1], pose[2])
        self._esc_until = -1.0
        self._esc_dir = (0.0, 0.0)
        self.bans = []  # [(x, y, until)]
        self._stuck_log = []  # [(t, x, y)] back-offs in front of obstacles
        self._ban_new = False
        self.st = None  # cell states, set by _recompute
        self.clr = None  # clearance in cells, set by _recompute
        self.rot_ok = None  # cells where turning in place is possible
        self.targets_cache = {}  # coverage cell -> target cell
        self.last_scan = None  # latest scan, for collision checks
        self._pose_now = None  # pose at the last driver tick
        self._narrow_now = False  # near a narrow spot
        self._rev_goal = None  # target we decided to reverse to
        # nudge direction when there is no room to turn
        self._nudge_dir, self._nudge_until = 0, -1.0
        self.goto_pt = None  # target of go_to()
        self.goto_tol = 0.08
        self.goto_err = None  # distance left when the go_to() target was reached
        self.state = 'SPIN' if p['spin_at_start'] else 'COVER'
        self.say(f'старт cover_all: дом=({pose[0]:.2f},{pose[1]:.2f}) состояние {self.state}')

    # traversability
    def _recompute(self):
        p, m = self.p, self.map
        self.st = m.states()
        occ = self.st == OCC
        base_r = p['robot_radius']
        if self.margin < p['hard_margin'] and p['narrow_radius'] > 0:
            # narrow mode: the tank drives straight through, half width is enough
            base_r = p['narrow_radius']
        hard = base_r + self.margin
        # round, not ceil: a wall surface is on average in the middle of its cell, so passages of
        # about two radii + 8 cm stay traversable
        lethal_c = max(1, int(round(hard / m.res)))
        soft_c = max(lethal_c + 1, int(round((hard + p['safety_margin']) / m.res)))
        # approximate turn-in-place cells; the live lidar check is in _can_rotate
        rot_c = max(1, int(round(self._turn_r() / m.res)))
        self.clr = clearance_cells(occ, max(soft_c, rot_c))
        free = self.st == FREE
        self.lethal_c = lethal_c
        self.soft_c = soft_c
        self.trav = free & (self.clr >= lethal_c)  # the robot center may be here
        # dead-end bans
        now = self.fnow
        for bx, by, until in list(self.bans):
            if until < now:
                continue
            bi, bj = m.cell(bx, by)
            br = max(1, int(round(p['ban_radius'] / m.res)))
            self.trav[max(0, bi - br): bi + br + 1, max(0, bj - br): bj + br + 1] = False
        # Targets come only from comfortable cells even in narrow mode: narrow mode is for getting
        # through passages, not for reaching into corners.
        normal_c = max(1, int(round((p['robot_radius'] + p['hard_margin']) / m.res)))
        self.target_ok = free & (self.clr >= normal_c)
        if self.margin < p['hard_margin']:
            # in the narrow pass also allow targets in pockets the tank can only enter straight and
            # leave in reverse
            self.target_ok = self.target_ok | (free & (self.clr >= lethal_c + 1))
        self.soft = self.trav & (self.clr < soft_c)  # traversable but close to a wall
        # cells where the turning circle is free; elsewhere drive straight along the passage axis
        self.rot_ok = free & (self.clr >= rot_c)
        # the start area is always traversable
        hi, hj = m.cell(self.home[0], self.home[1])
        rc = max(1, int(0.10 / m.res))
        self.trav = self.trav.copy()
        self.trav[max(0, hi - rc): hi + rc + 1, max(0, hj - rc): hj + rc + 1] = True

    def _nearest_trav(self, ci, cj, rmax):
        """Nearest traversable cell within a square of radius rmax, or None."""
        n = self.map.n
        i0, i1 = max(0, ci - rmax), min(n, ci + rmax + 1)
        j0, j1 = max(0, cj - rmax), min(n, cj + rmax + 1)
        ii, jj = np.nonzero(self.trav[i0:i1, j0:j1])
        if ii.size == 0:
            return None
        ii, jj = ii + i0, jj + j0
        k = int(np.argmin((ii - ci) ** 2 + (jj - cj) ** 2))
        return int(ii[k]), int(jj[k])

    def _dijkstra(self, si, sj):
        """Path lengths from the robot to all reachable cells (8-connected)."""
        n = self.map.n
        trav, soft = self.trav, self.soft
        dist = {(si, sj): 0.0}
        prev = {}
        pq = [(0.0, si, sj)]
        steps = [
            (1, 0, 1.0),
            (-1, 0, 1.0),
            (0, 1, 1.0),
            (0, -1, 1.0),
            (1, 1, 1.414),
            (1, -1, 1.414),
            (-1, 1, 1.414),
            (-1, -1, 1.414),
        ]
        while pq:
            d, i, j = heapq.heappop(pq)
            if d > dist.get((i, j), 1e18):
                continue
            for di, dj, c in steps:
                a, b = i + di, j + dj
                if not (0 <= a < n and 0 <= b < n) or not trav[a, b]:
                    continue
                if di and dj and not (trav[i + di, j] and trav[i, j + dj]):
                    continue  # no corner cutting
                nd = d + c * (4.0 if soft[a, b] else 1.0)  # cells near walls cost more
                if nd < dist.get((a, b), 1e18):
                    dist[(a, b)] = nd
                    prev[(a, b)] = (i, j)
                    heapq.heappush(pq, (nd, a, b))
        return dist, prev

    def _cover_targets(self):
        """Target point for every coverage cell: the cell with the largest clearance."""
        m, p = self.map, self.p
        k = max(1, int(round(p['cover_cell'] / m.res)))
        ii, jj = np.nonzero(self.trav & self.target_ok)
        best = {}
        clr = self.clr
        for i, j in zip(ii.tolist(), jj.tolist()):
            key = (i // k, j // k)
            c = clr[i, j]
            # prefer the middle of the coverage cell on ties
            ci, cj = key[0] * k + k / 2.0, key[1] * k + k / 2.0
            score = (c, -((i - ci) ** 2 + (j - cj) ** 2))
            if key not in best or score > best[key][0]:
                best[key] = (score, i, j)
        return {key: (v[1], v[2]) for key, v in best.items()}

    def _frontier_mask(self):
        """Traversable cells next to unknown ones."""
        unk = self.st == UNKNOWN
        nb = np.zeros_like(unk)
        nb[1:, :] |= unk[:-1, :]
        nb[:-1, :] |= unk[1:, :]
        nb[:, 1:] |= unk[:, :-1]
        nb[:, :-1] |= unk[:, 1:]
        return self.trav & nb

    def _frontiers(self):
        ii, jj = np.nonzero(self._frontier_mask())
        return list(zip(ii.tolist(), jj.tolist()))

    def _path_to(self, prev, gi, gj, si, sj):
        cells = [(gi, gj)]
        while cells[-1] != (si, sj):
            cells.append(prev[cells[-1]])
        cells.reverse()
        return [self.map.world(i, j) for i, j in cells]

    # target selection
    def _plan(self, t, pose):
        p, m = self.p, self.map
        self._recompute()
        si, sj = m.cell(pose[0], pose[1])
        if not (m.inside(si, sj) and self.trav[si, sj]):
            # The robot may stand in a cell that looks blocked (noise, touching a wall). Start the
            # search
            # from the nearest traversable cell, otherwise nothing is reachable and coverage would
            # end.
            near = self._nearest_trav(si, sj, int(0.4 / m.res))
            if near is not None:
                si, sj = near
        dist, prev = self._dijkstra(si, sj)
        self.last_plan = t

        if self.state in ('HOME', 'GOTO'):
            hx, hy = self.home[:2] if self.state == 'HOME' else self.goto_pt
            kind = 'home' if self.state == 'HOME' else 'goto'
            gi, gj = m.cell(hx, hy)
            dh = math.hypot(pose[0] - hx, pose[1] - hy)
            if dh < p['home_direct']:
                # Close to home: drive straight to the start point. We stood there, so it is free
                # even if
                # the map has grown over it; the live lidar check (_blocked) still applies.
                n = max(2, int(dh / 0.05))
                self._publish(
                    [
                        (
                            pose[0] + (hx - pose[0]) * k / n,
                            pose[1] + (hy - pose[1]) * k / n,
                        )
                        for k in range(1, n + 1)
                    ]
                )
                self._set_goal(t, (hx, hy, kind, None))
                return
            if (gi, gj) not in dist and self.margin > p['narrow_margin']:
                # not reachable with the normal clearance, try narrow mode
                self.margin = p['narrow_margin']
                self._recompute()
                si, sj = m.cell(pose[0], pose[1])
                if not (m.inside(si, sj) and self.trav[si, sj]):
                    near = self._nearest_trav(si, sj, int(0.4 / m.res))
                    if near is not None:
                        si, sj = near
                dist, prev = self._dijkstra(si, sj)
            if (gi, gj) in dist:
                self._publish(self._path_to(prev, gi, gj, si, sj))
                self._set_goal(t, (hx, hy, kind, None))
            else:
                # Home is unreachable on the map (e.g. a dead end has grown closed): drive to the
                # reachable
                # cell closest to home instead of straight through walls.
                best = min(dist, key=lambda c: (c[0] - gi) ** 2 + (c[1] - gj) ** 2)
                self._publish(self._path_to(prev, best[0], best[1], si, sj))
                x, y = m.world(*best)
                if self.goal is None or self.goal[2] != kind + '_near':
                    self.say(
                        f'цель недостижима по карте, еду в ближайшую точку ({x:.2f},{y:.2f}), до'
                        f' цели {math.hypot(x - hx, y - hy):.2f} м'
                    )
                self._set_goal(t, (x, y, kind + '_near', None))
            return

        targets = self._cover_targets()
        self.targets_cache = targets
        self.n_targets = len(targets)

        # 0) keep the current target while it is valid, only replan the path
        g = self.goal
        if (
            g is not None
            and g[2] == 'cover'
            and g[3] in targets
            and g[3] not in self.visited
            and g[3] not in self.blacklist
        ):
            i, j = targets[g[3]]
            if (i, j) in dist:
                self._publish(self._path_to(prev, i, j, si, sj))
                x, y = m.world(i, j)
                self.goal = (x, y, 'cover', g[3])  # the target point may have moved
                return
        if g is not None and g[2] == 'frontier':
            gi, gj = m.cell(g[0], g[1])
            if (gi, gj) in dist and self.st[gi, gj] == FREE and (self._frontier_mask()[gi, gj]):
                self._publish(self._path_to(prev, gi, gj, si, sj))
                return

        # 1) Nearest unvisited coverage cell, with a small bonus for cells at the edge of the
        # unvisited area so no holes are left behind. Cells chosen 3 times without success are
        # dropped (usually points flickering at a wall end).
        todo = {
            k
            for k in targets
            if k not in self.visited and k not in self.blacklist and self.attempts.get(k, 0) < 3
        }
        lvx, lvy = self._last_vw
        # current heading of motion
        hd = math.atan2(lvy, lvx) if math.hypot(lvx, lvy) > 0.05 else None
        best = None
        for key, (i, j) in targets.items():
            if key not in todo:
                continue
            d = dist.get((i, j))
            if d is None:
                continue
            nb = sum(
                (key[0] + a, key[1] + b) in todo for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b
            )
            d = d * m.res + p['edge_bonus'] * nb
            # prefer targets ahead
            if hd is not None:
                tx, ty = m.world(i, j)
                ang = abs(wrap(math.atan2(ty - pose[1], tx - pose[0]) - hd))
                d += p['k_turn'] * ang
            if best is None or d < best[0]:
                best = (d, key, i, j)
        # 1b) A target behind a narrow passage that is almost as close as the best normal one:
        # go now instead of coming back across the field at the end.
        if self.margin > p['narrow_margin'] and (best is None or t - self._narrow_chk > 2.0):
            self._narrow_chk = t
            normal_reach = {k for k, (i, j) in targets.items() if (i, j) in dist}
            cand = self._narrow_candidate(pose, normal_reach)
            if cand is not None and (best is None or cand[0] <= best[0] + p['narrow_detour']):
                d_m, key, (i, j), path = cand
                self.margin = p['narrow_margin']  # only for this target
                self._recompute()
                self._narrow_goal = key
                self._done_since = None
                self._publish(path)
                x, y = m.world(i, j)
                self._set_goal(t, (x, y, 'cover', key))
                self.say(f'цель за узким проходом ({x:.2f},{y:.2f}) — заезжаю сейчас, медленно')
                return

        if best is not None:
            self._done_since = None
            _, key, i, j = best
            self._publish(self._path_to(prev, i, j, si, sj))
            x, y = m.world(i, j)
            self._set_goal(t, (x, y, 'cover', key))
            return

        # 2) frontiers
        fr = [c for c in self._frontiers() if c in dist]
        fr = [
            c
            for c in fr
            if all(
                (m.world(*c)[0] - bx) ** 2 + (m.world(*c)[1] - by) ** 2 > 0.3**2
                for bx, by in self.bad_frontier
            )
        ]
        if len(fr) >= p['min_frontier']:
            self._done_since = None
            i, j = min(fr, key=lambda c: dist[c])
            self._publish(self._path_to(prev, i, j, si, sj))
            x, y = m.world(i, j)
            self._set_goal(t, (x, y, 'frontier', (i, j)))
            return

        # 3) Looks done. The map may have flickered, so wait 2 s and check again.
        if self._done_since is None:
            self._done_since = t
            self.say('целей нет — проверяю ещё раз через 2 с')
        if t - self._done_since < 2.0:
            self.goal = None
            self._publish([])
            return
        if self.margin > p['narrow_margin']:
            # everything reachable with the normal clearance is covered, try narrow passages
            self.margin = p['narrow_margin']
            self._done_since = None
            self.say('обычные проходы объеханы — пробую УЗКИЕ проходы (медленно, по центру)')
            self._plan(t, pose)
            return
        self.say(
            f'поле объехано: посещено клеток {len(self.visited)}, '
            f'пропущено {len(self.blacklist)} -> ДОМОЙ'
        )
        self.state = 'HOME'
        self.margin = p['hard_margin']  # go home with the normal clearance if possible
        self._plan(t, pose)

    def _narrow_candidate(self, pose, normal_reach):
        """
        Find the nearest target reachable only through a narrow passage.

        Returns (meters, key, cell, path) or None.
        """
        p, m = self.p, self.map
        names = ('margin', 'st', 'clr', 'trav', 'target_ok', 'soft', 'lethal_c', 'soft_c')
        saved = {k: getattr(self, k) for k in names}
        try:
            self.margin = p['narrow_margin']
            self._recompute()
            si, sj = m.cell(pose[0], pose[1])
            if not (m.inside(si, sj) and self.trav[si, sj]):
                near = self._nearest_trav(si, sj, int(0.4 / m.res))
                if near is not None:
                    si, sj = near
            dist, prev = self._dijkstra(si, sj)
            targets = self._cover_targets()
            best = None
            for key, (i, j) in targets.items():
                if (
                    key in normal_reach
                    or key in self.visited
                    or key in self.blacklist
                    or self.attempts.get(key, 0) >= 3
                ):
                    continue
                d = dist.get((i, j))
                if d is not None and (best is None or d < best[0]):
                    best = (d, key, i, j)
            if best is None:
                return None
            d, key, i, j = best
            return d * m.res, key, (i, j), self._path_to(prev, i, j, si, sj)
        finally:
            for k, v in saved.items():
                setattr(self, k, v)

    def _publish(self, path):
        """
        Hand a new path to the driver as one (version, path) tuple.

        This keeps planning safe to run in a separate thread.
        """
        self._plan_msg = (self._plan_msg[0] + 1, list(path))

    def _set_goal(self, t, goal):
        new = self.goal is None or goal[2] != self.goal[2] or goal[3] != self.goal[3]
        self.goal = goal
        if new:
            if goal[2] == 'cover':
                self.attempts[goal[3]] = self.attempts.get(goal[3], 0) + 1
            self.goal_t = t
            self.say(f'цель {goal[2]} ({goal[0]:.2f},{goal[1]:.2f})')

    def _end_narrow(self, key):
        """Target behind a narrow passage reached or skipped: restore the normal clearance."""
        if self._narrow_goal is not None and key == self._narrow_goal:
            self._narrow_goal = None
            self.margin = self.p['hard_margin']

    def _goal_failed(self, why):
        g = self.goal
        if g[2] == 'cover':
            self._end_narrow(g[3])
        self.say(f'пропуск цели {g[2]} ({g[0]:.2f},{g[1]:.2f}): {why}')
        if g[2] == 'cover':
            self.blacklist.add(g[3])
        elif g[2] == 'frontier':
            self.bad_frontier.append((g[0], g[1]))
        self.goal = None
        self.last_plan = -1e9

    def _mark_visited(self, pose):
        m = self.map
        tol2 = self.p['visit_tol'] ** 2
        for key, (i, j) in self.targets_cache.items():
            if key in self.visited:
                continue
            x, y = m.world(i, j)
            if (x - pose[0]) ** 2 + (y - pose[1]) ** 2 < tol2:
                self.visited.add(key)

    # path following
    def _follow(self, pose, scan):
        """Driver: returns (vx, vy, wz) in the robot frame."""
        p = self.p
        x, y, yaw = pose
        self._yaw_now = yaw
        msg = self._plan_msg  # new path from the planner?
        if msg[0] != self._plan_used:
            self._plan_used = msg[0]
            self.path = list(msg[1])
        if not self.path:
            # no path yet (planning or re-checking): stop immediately
            self._last_vw = (0.0, 0.0)
            self._last_v = self._last_w = 0.0
            self._prog = (self.fnow, x, y, yaw)  # standing on purpose is not being stuck
            return 0.0, 0.0, 0.0
        # nearest path point, searched only in the first ~30 cm
        n, arc = 1, 0.0
        while n < len(self.path) and arc < 0.30:
            arc += math.hypot(
                self.path[n][0] - self.path[n - 1][0], self.path[n][1] - self.path[n - 1][1]
            )
            n += 1
        dists = [(px - x) ** 2 + (py - y) ** 2 for px, py in self.path[:n]]
        k = int(np.argmin(dists))
        self.path = self.path[k:]
        al = self._diff_align(x, y, yaw)
        if al is not None:
            return self._drive_align(al, pose, scan)
        # Carrot: the farthest path point within lookahead that has a straight line of traversable
        # cells to it, otherwise the robot cuts corners.
        carrot = self.path[min(1, len(self.path) - 1)]
        m = self.map
        # near narrow spots follow the path cells closely so we don't clip the wall ends
        narrow_now = self.margin < p['hard_margin'] and self._near_narrow(x, y)
        # in a long corridor the lidar keeps us centered (_side_gap), use the normal lookahead
        in_corridor = scan is not None and self._side_gap(scan, self._last_dir()) is not None
        look = 0.12 if (narrow_now and not in_corridor) else p['lookahead']
        if not self._rot_here(x, y):
            look = 0.25  # inside a narrow spot: short carrot, hold the axis
        self._narrow_now = narrow_now
        need = 10**6  # smallest clearance along the path to this point
        arc, prev = 0.0, (x, y)
        for px, py in self.path:
            # distance along the path, so the carrot doesn't jump back in a dead end
            arc += math.hypot(px - prev[0], py - prev[1])
            prev = (px, py)
            if arc > look:
                break
            need = min(need, int(self.clr[m.cell(px, py)]))
            # the line to the carrot must not be closer to walls than the path itself
            if self._line_ok(x, y, px, py, need):
                carrot = (px, py)
        gx, gy = self.path[-1]
        dgoal = math.hypot(gx - x, gy - y)
        dx, dy = carrot[0] - x, carrot[1] - y
        dn = math.hypot(dx, dy)
        if dn < 1e-6:
            return 0.0, 0.0, 0.0

        # no braking at intermediate targets, only on the way home
        if self.goal is not None and self.goal[2] in POINT_GOALS:
            v = min(p['speed'], max(p['min_speed'], 0.8 * dgoal))
        else:
            v = p['speed']
        ang_w = math.atan2(dy, dx)
        ang_r = wrap(ang_w - yaw)
        # remaining length along the route (the carrot itself is always 25-40 cm away)
        rem = math.hypot(self.path[0][0] - x, self.path[0][1] - y) + sum(
            math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(self.path[:-1], self.path[1:])
        )
        return self._follow_diff(pose, scan, ang_r, v, rem)

    # tank driver
    def _turn_r(self):
        return self.p['turn_radius'] if self.p['turn_radius'] > 0 else self.p['robot_radius']

    def _safety_pts(self, scan, rmax=1.0, grow=0.0, only_map=False):
        """
        Obstacle points in the robot frame for safety checks (stop, turning).

        Lidar points where the lidar sees, plus occupied map cells where the beams are empty (body
        mask, mast at the back). A cell the lidar sees through is not trusted, the map may be
        stale.
        """
        p = self.p
        a, r = scan
        ok = np.isfinite(r) & (r > p['min_range']) & (r < rmax)
        px = p['laser_x'] + r[ok] * np.cos(a[ok])
        py = p['laser_y'] + r[ok] * np.sin(a[ok])
        if only_map:
            px, py = px[:0], py[:0]  # map only (what the lidar can't see)
        pose, st, m = self._pose_now, self.st, self.map
        if pose is None or st is None:
            return px, py
        x, y, yaw = pose
        ci, cj = m.cell(x, y)
        k = int(math.ceil(rmax / m.res))
        i0, i1 = max(0, ci - k), min(m.n, ci + k + 1)
        j0, j1 = max(0, cj - k), min(m.n, cj + k + 1)
        if i0 >= i1 or j0 >= j1:
            return px, py
        ii, jj = np.nonzero(st[i0:i1, j0:j1] == OCC)
        if ii.size == 0:
            return px, py
        wx = m.ox + (ii + i0 + 0.5) * m.res - x
        wy = m.oy + (jj + j0 + 0.5) * m.res - y
        c, s_ = math.cos(yaw), math.sin(yaw)
        mx = c * wx + s_ * wy  # to the robot frame
        my = -s_ * wx + c * wy
        near = np.hypot(mx, my) < rmax
        mx, my = mx[near], my[near]
        if mx.size == 0:
            return px, py
        # A cell is trusted if any beam inside its angular window is empty or masked: the lidar is
        # blind there. Checking only the nearest beam loses wall ends, that beam sees the far wall.
        ang = np.arctan2(my - p['laser_y'], mx - p['laser_x'])
        dist = np.hypot(mx - p['laser_x'], my - p['laser_y'])
        half = np.arctan2(
            m.res * 0.75, np.maximum(dist, 1e-3)
        )  # half window: angular size of the cell
        order = np.argsort(a)
        a_s, r_s = a[order], r[order]
        bl = (~np.isfinite(r_s) | (r_s <= p['min_range'])).astype(np.int64)
        cs = np.r_[0, np.cumsum(bl)]
        lo = np.searchsorted(a_s, ang - half)
        hi = np.searchsorted(a_s, ang + half)
        hi = np.maximum(hi, lo + 1)  # at least one beam
        lo2, hi2 = np.clip(lo, 0, len(a_s)), np.clip(hi, 0, len(a_s))
        nb = cs[hi2] - cs[lo2]
        # window across +-180 deg: count the wrapped part too
        wrap_lo = ang - half < a_s[0]
        wrap_hi = ang + half > a_s[-1]
        if wrap_lo.any():
            k = np.searchsorted(a_s, ang[wrap_lo] - half[wrap_lo] + 2 * math.pi)
            nb[wrap_lo] += cs[-1] - cs[np.clip(k, 0, len(a_s))]
        if wrap_hi.any():
            k = np.searchsorted(a_s, ang[wrap_hi] + half[wrap_hi] - 2 * math.pi)
            nb[wrap_hi] += cs[np.clip(k, 0, len(a_s))]
        blind = nb > 0
        mx, my = mx[blind], my[blind]
        if grow > 0 and mx.size:
            # For turns, grow the map cells (cell size + pose drift): otherwise the rear clips a
            # wall end
            # that is a few cm farther on the map.
            d = np.hypot(mx, my)
            k = np.maximum(d - grow, 0.0) / np.maximum(d, 1e-6)  # pull towards the center
            off = [(0, 0), (grow, 0), (-grow, 0), (0, grow), (0, -grow)]
            mx = np.concatenate([mx * k] + [mx + dx for dx, _ in off[1:]])
            my = np.concatenate([my * k] + [my + dy for _, dy in off[1:]])
        return np.r_[px, mx], np.r_[py, my]

    def _clear_body(self, pose, k):
        """Mark the robot footprint as free: the body rectangle (scaled by k), or a disc."""
        p = self.p
        if p['half_length'] > 0:
            fl = p['front_length'] or p['half_length']
            rl = p['rear_length'] or p['half_length']
            self.map.clear_rect(pose[0], pose[1], pose[2], fl * k, rl * k, p['half_width'] * k)
        else:
            self.map.clear_disc(pose[0], pose[1], p['robot_radius'] * k)

    def _can_rotate(self, scan, dyaw=None):
        """
        Check that no obstacle points are inside the turning circle.

        With dyaw (signed, rad) only the area swept by the body while turning by dyaw is checked.
        Turning
        a corner needs much less room than a full circle with the long gripper.
        """
        if scan is None:
            return True
        p = self.p
        px, py = self._safety_pts(scan, grow=0.05)
        if px.size == 0:
            return True
        if np.min(np.hypot(px, py)) > self._turn_r() + 0.01:
            return True  # the whole circle is free
        if dyaw is None or p['half_length'] <= 0:
            return False
        fl = (p['front_length'] or p['half_length']) + 0.02
        rl = (p['rear_length'] or p['half_length']) + 0.02
        hw = p['half_width'] + 0.02
        n = max(2, int(math.ceil(abs(dyaw) / math.radians(4)))) + 1
        for th in np.linspace(0.0, dyaw, n):  # body rotated by th, points relative to it
            c, s_ = math.cos(th), math.sin(th)
            u = c * px + s_ * py
            w = -s_ * px + c * py
            if np.any((u < fl) & (u > -rl) & (np.abs(w) < hw)):
                return False
        return True

    def _follow_diff(self, pose, scan, ang_r, v, dist):
        """
        Tank driver: returns (v, 0, w).

        ang_r is the carrot direction in the robot frame, dist is the remaining route length.
        """
        p = self.p
        x, y, yaw = pose
        # 1) stuck -> back off from the nearest wall
        esc = self._escape(pose, scan)
        if esc is not None:
            self._last_vw = (0.0, 0.0)
            self._last_v = self._last_w = 0.0
            return esc
        room = self._can_rotate(scan)
        # 2) Forward or reverse? Target behind (> 110 deg): reverse if there is no room to turn or
        # the
        # target is close. Hysteresis at 90 deg. Reverse only to close targets (reverse_max), for
        # farther ones look for space to turn first and reverse only after reverse_wait.
        if p['allow_reverse']:
            # re-decide for every new target, otherwise it keeps reversing from target to target
            g = self.goal[:2] if self.goal is not None else None
            if self._reverse and g != self._rev_goal:
                self._reverse = False
            behind = abs(ang_r) > math.radians(110)
            if behind and not room:
                if self._noroom_t is None:
                    self._noroom_t = self.fnow
            else:
                self._noroom_t = None
            stuck = self._noroom_t is not None and self.fnow - self._noroom_t > p['reverse_wait']
            if (
                not self._reverse
                and behind
                and (dist < 0.35 or (not room and (dist < p['reverse_max'] or stuck)))
            ):
                self._reverse = True
                self._rev_goal = g
                if stuck:
                    self.say('развернуться негде -> еду задом')
            elif self._reverse and abs(ang_r) < math.radians(90):
                self._reverse = False
            elif self._reverse and room and dist > p['reverse_max'] + 0.1:
                self._reverse = False  # room to turn again
        else:
            self._reverse = False
        sgn = -1.0 if self._reverse else 1.0
        # heading error in the motion direction
        err = wrap(ang_r - math.pi) if self._reverse else ang_r
        # target almost straight behind: keep one turning direction
        if abs(err) > math.radians(150):
            if self._turn_sign == 0:
                self._turn_sign = 1.0 if err > 0 else -1.0
            err = self._turn_sign * abs(err)
        else:
            self._turn_sign = 0
        wmax = p['max_wz']
        # 3) far off heading -> turn in place if there is room
        if abs(err) > math.radians(p['rot_thresh']):
            if not (room or self._can_rotate(scan, err)):
                # can't turn without clipping a corner: move along the axis towards free space
                self._last_vw = (0.0, 0.0)
                return self._nudge(scan, err)
            w = math.copysign(max(p['min_wz'], min(wmax, p['k_yaw'] * abs(err))), err)
            return self._smooth_diff(yaw, 0.0, w)
        # 4) drive an arc, slower for sharper turns
        vv = v * max(0.35, math.cos(err))
        w = (
            0.0
            if abs(err) < math.radians(p['yaw_deadband'] * 0.5)
            else max(-wmax, min(wmax, p['k_yaw'] * err))
        )
        # 5) obstacle ahead -> stop, turn if possible
        move_dir = math.pi if self._reverse else 0.0
        if scan is not None and self._blocked(move_dir, scan):
            if self.blocked_since is None:
                self.blocked_since = self.fnow
            self._last_vw = (0.0, 0.0)
            self._last_v = 0.0
            if self._backoff_if_stuck(sgn, scan):
                return self._esc_dir[0], 0.0, 0.0
            if not room:
                # Blocked ahead and no room to turn: back off on an arc towards the heading, going
                # straight
                # back and forth hits the same corner again.
                vb = max(p['min_speed'], 0.08)
                wb = (
                    math.copysign(min(vb / 0.4, abs(p['k_yaw'] * err)), err)
                    if abs(err) > math.radians(5)
                    else 0.0
                )
                if self._blocked(math.pi - move_dir, scan):
                    return 0.0, 0.0, 0.0
                self._last_v, self._last_w = 0.0, 0.0
                return self._smooth_diff(yaw, -sgn * vb, wb)
            wz_b = max(-wmax, min(wmax, p['k_yaw'] * err)) if abs(err) > math.radians(3) else 0.0
            self._last_w = wz_b
            return 0.0, 0.0, wz_b
        self.blocked_since = None
        # 6) narrow passage -> slow down and keep centered by steering
        side = self._side_gap(scan, move_dir) if scan is not None else None
        if side is not None:
            dl, dr = side  # gaps relative to the motion direction
            vv = min(vv, p['narrow_speed'])
            # More room on the left of the motion direction -> steer left. The sign is the same
            # forward
            # and in reverse (no sgn here, with it the robot centered towards the wall when
            # reversing).
            w += max(-0.4, min(0.4, p['k_center'] * (dl - dr)))
            w = max(-wmax, min(wmax, w))
        elif self._reverse and scan is not None:
            # Reversing out of a pocket: the rear is masked, so _side_gap sees nothing. Use the
            # side walls
            # next to the body to get the passage axis and offset and steer to the middle.
            ax = self._flank_axis(scan)
            if ax is not None:
                phi, yc = ax  # passage axis in the robot frame, middle offset (+ = left)
                # reversing: to move the center left (yc > 0) aim slightly right of the axis
                th_t = max(-0.14, min(0.14, -p['k_center'] * yc))
                vv = min(vv, p['narrow_speed'])
                w = max(-0.4, min(0.4, p['k_yaw'] * (th_t + phi)))
        if not room:
            # tight space: limit the arc radius to 0.4 m, a sharp arc is almost a turn in place
            lim = abs(vv) / 0.4
            w = max(-lim, min(lim, w))
        return self._smooth_diff(yaw, sgn * vv, w)

    def _flank_axis(self, scan):
        """Passage axis from the walls along both sides: (axis angle, middle offset) or None."""
        p = self.p
        a, r = scan
        ok = np.isfinite(r) & (r > p['min_range']) & (r < 0.8)
        if not ok.any():
            return None
        px = p['laser_x'] + r[ok] * np.cos(a[ok])
        py = p['laser_y'] + r[ok] * np.sin(a[ok])
        hw = p['half_width'] or p['robot_radius']
        hl = p['half_length'] or p['robot_radius']
        band = (px > -0.05) & (px < hl + 0.10)
        lines = []
        for side in (1.0, -1.0):
            sel = band & (side * py > hw - 0.02) & (side * py < hw + 0.12)
            if sel.sum() < 4 or np.ptp(px[sel]) < 0.08:
                return None
            b1, b0 = np.polyfit(px[sel], py[sel], 1)
            lines.append((b0, b1))
        (al, bl), (ar, br) = lines
        phi = math.atan((bl + br) / 2.0)
        if abs(phi) > math.radians(25):
            return None  # walls are not parallel
        return phi, (al + ar) / 2.0

    def _rot_here(self, x, y):
        rot = self.rot_ok
        if rot is None:
            return True
        c = self.map.cell(x, y)
        return bool(self.map.inside(*c) and rot[c])

    def _path_pts(self, k0, length):
        """Path points from index k0 until the length along the path exceeds `length`."""
        pts, arc = [self.path[k0]], 0.0
        for k in range(k0 + 1, len(self.path)):
            arc += math.hypot(
                self.path[k][0] - self.path[k - 1][0], self.path[k][1] - self.path[k - 1][1]
            )
            pts.append(self.path[k])
            if arc >= length:
                break
        return pts

    def _axis(self, pts):
        """
        Passage axis from path points by least squares: (point on axis, angle along the path).

        Grid paths are jagged, two points alone give a direction that is off by up to 20 deg.
        """
        a = np.array(pts, dtype=float)
        c = a.mean(axis=0)
        if len(a) < 3:
            dv = a[-1] - a[0]
        else:
            _, _, vt = np.linalg.svd(a - c)
            dv = vt[0]
            if np.dot(dv, a[-1] - a[0]) < 0:
                dv = -dv
        return (float(c[0]), float(c[1])), math.atan2(dv[1], dv[0])

    def _axis_map(self, cx, cy, d_hint):
        """
        Passage axis from the map, and a point in the middle of the passage.

        From a point inside the passage find the direction with the longest free run both ways,
        then
        move the point to the middle between the walls. d_hint is the path direction (for the
        sign).
        """
        m, trav = self.map, self.trav
        res = m.res

        def run(x, y, a, lim=1.2):
            c, s_ = math.cos(a), math.sin(a)
            n = 0
            while n * res < lim:
                i, j = m.cell(x + (n + 1) * res * c, y + (n + 1) * res * s_)
                if not (m.inside(i, j) and trav[i, j]):
                    break
                n += 1
            return n * res

        best = None
        for k in range(60):  # 0..177 deg in 3 deg steps
            a = math.radians(3 * k)
            L = run(cx, cy, a) + run(cx, cy, a + math.pi)
            # on ties prefer the path direction
            score = L - 0.02 * abs(math.sin(a - d_hint))
            if best is None or score > best[0]:
                best = (score, a)
        a = best[1]
        if math.cos(a - d_hint) < 0:
            a = wrap(a + math.pi)
        # center across the passage
        left = run(cx, cy, a + math.pi / 2, 0.6)
        right = run(cx, cy, a - math.pi / 2, 0.6)
        off = (left - right) / 2.0
        return (cx - off * math.sin(a), cy + off * math.cos(a)), a

    @staticmethod
    def _to_axis(al, x, y):
        """(along, across) coordinates relative to the axis point, across is + to the left."""
        d = al['dir']
        dx, dy = x - al['P'][0], y - al['P'][1]
        return dx * math.cos(d) + dy * math.sin(d), -dx * math.sin(d) + dy * math.cos(d)

    def _path_on_axis(self, al, look=0.35):
        pts = self._path_pts(0, look)
        s0 = self._to_axis(al, *pts[0])[0]
        for px, py in pts[1:]:
            s_, w_ = self._to_axis(al, px, py)
            if abs(w_) > 0.12 or s_ < s0 - 0.05:
                return False
        return True

    def _diff_align(self, x, y, yaw):
        """
        Plan entering and driving through a spot where the tank can't turn in place.

        Phases: goto (drive to point A on the axis in front of the entrance), turn (rotate exactly
        onto the axis, forward or reverse whichever is closer), go (drive straight along the axis
        while
        the path follows it). If the robot is already inside, go straight away in the closer
        direction.
        """
        p = self.p
        if len(self.path) < 2:
            self._align = None
            return None
        here = self._rot_here(x, y)
        al = self._align
        # 1) already on the axis: continue while the path follows it
        if al is not None and al['phase'] == 'go':
            s_r = self._to_axis(al, x, y)[0]
            inside_or_before = (not here) or s_r < al['s_in'] + 0.05
            if inside_or_before and self._path_on_axis(al):
                return al
            self._align = None
            al = None
        # 2) inside a narrow spot without an axis: take it from the path ahead and go
        if not here:
            _, d0 = self._axis(self._path_pts(0, 0.6))
            P, d = self._axis_map(x, y, d0)
            rev = p['allow_reverse'] and abs(wrap(d - yaw)) > math.pi / 2
            al = {'P': P, 'dir': d, 's_in': -1e9, 'phase': 'go', 'rev': rev, 'A': None}
            self._align = al
            return al
        # 3) open space: is there a narrow spot within 0.7 m ahead?
        arc, prev, k_in = 0.0, (x, y), None
        for k, (px, py) in enumerate(self.path):
            arc += math.hypot(px - prev[0], py - prev[1])
            prev = (px, py)
            if arc > 0.7:
                break
            if not self._rot_here(px, py):
                k_in = k
                break
        if k_in is None:
            self._align = None
            return None
        pts = self._path_pts(k_in, 0.6)
        _, d0 = self._axis(pts)
        # a point up to 0.3 m inside the narrow spot, the map axis is searched from there
        cx, cy = pts[0]
        for px, py in pts[1:]:
            if math.hypot(px - pts[0][0], py - pts[0][1]) > 0.3:
                break
            if not self._rot_here(px, py):
                cx, cy = px, py
        P, d = self._axis_map(cx, cy, d0)
        tmp = {'P': P, 'dir': d}
        s_in = self._to_axis(tmp, *self.path[k_in])[0]
        # point A on the axis before the entrance, where turning is still possible
        A = None
        for back in (0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
            ax = P[0] + (s_in - back) * math.cos(d)
            ay = P[1] + (s_in - back) * math.sin(d)
            if self._rot_here(ax, ay):
                A = (ax, ay)
                break
        if A is None:
            self._align = None
            return None
        if (
            al is None
            or al['A'] is None
            or abs(wrap(al['dir'] - d)) > 0.5
            or math.hypot(al['A'][0] - A[0], al['A'][1] - A[1]) > 0.25
        ):
            al = {
                'P': P,
                'dir': d,
                's_in': s_in,
                'A': A,
                'phase': 'goto',
                'rev': p['allow_reverse'] and abs(wrap(d - yaw)) > math.radians(100),
            }
            self.say('узкое место впереди: выравниваюсь по оси прохода')
        else:
            al.update(P=P, dir=d, s_in=s_in, A=A)
        if al['phase'] == 'goto' and math.hypot(A[0] - x, A[1] - y) < 0.05:
            al['phase'] = 'turn'
            al['rev'] = (
                p['allow_reverse']
                and not p['narrow_forward']
                and abs(wrap(d - yaw)) > math.radians(100)
            )
        if al['phase'] == 'turn':
            h = wrap(d + math.pi) if al['rev'] else d
            if abs(wrap(h - yaw)) < math.radians(3):
                al['phase'] = 'go'
        self._align = al
        return al

    def _drive_align(self, al, pose, scan):
        p = self.p
        x, y, yaw = pose
        self._narrow_now = True
        d = al['dir']
        if al['phase'] == 'goto':
            ax, ay = al['A']
            dist = math.hypot(ax - x, ay - y)
            # Almost at A (< 12 cm) but blocked (came in at an angle, a corner at the wall) and
            # turning
            # is possible here: turn onto the axis right away.
            if (
                dist < 0.12
                and self.blocked_since is not None
                and self.fnow - self.blocked_since > 1.0
                and self._rot_here(x, y)
            ):
                al['phase'] = 'turn'
                al['rev'] = (
                    p['allow_reverse']
                    and not p['narrow_forward']
                    and abs(wrap(d - yaw)) > math.radians(100)
                )
                self.blocked_since = None
            else:
                ang_r = wrap(math.atan2(ay - y, ax - x) - yaw)
                v = min(p['narrow_speed'], max(p['min_speed'], 0.8 * dist))
                return self._follow_diff(pose, scan, ang_r, v, dist)
        if al['phase'] == 'turn':
            h = wrap(d + math.pi) if al['rev'] else d
            err = wrap(h - yaw)
            if scan is not None and not self._can_rotate(scan, err):
                return self._nudge(scan, away=d)  # away from the passage, where it is wider
            w = math.copysign(max(p['min_wz'], min(p['max_wz'], p['k_yaw'] * abs(err))), err)
            return self._smooth_diff(yaw, 0.0, w)
        # go: straight along the axis, centered by the lidar if walls are on both sides
        sgn = -1.0 if al['rev'] else 1.0
        self._reverse = al['rev']
        move_dir = math.pi if al['rev'] else 0.0
        lat = self._to_axis(al, x, y)[1]  # + = left of the axis
        side = self._side_gap(scan, move_dir) if scan is not None else None
        if side is not None:
            dl, dr = side
            lat = -(dl - dr) / 2.0  # more room on the left -> we are right of the middle
        motion = wrap(yaw + math.pi) if al['rev'] else yaw  # actual motion direction
        want = wrap(d - math.atan(4.0 * lat))
        w = max(-p['max_wz'], min(p['max_wz'], p['k_yaw'] * wrap(want - motion)))
        if scan is not None and not self._can_rotate(scan):
            lim = max(abs(self._last_v), 0.04) / 0.4  # arc radius >= 0.4 m
            w = max(-lim, min(lim, w))
        e = wrap(want - motion)  # heading error relative to the axis
        if scan is not None and self._blocked(move_dir, scan):
            if self.blocked_since is None:
                self.blocked_since = self.fnow
            self._last_v = 0.0
            self._last_vw = (0.0, 0.0)
            if abs(e) > math.radians(20):
                # Standing across the axis: going straight will never work. Turn in place if
                # possible,
                # otherwise back off on an arc towards the axis.
                if self._can_rotate(scan, e):
                    w = math.copysign(max(p['min_wz'], min(p['max_wz'], p['k_yaw'] * abs(e))), e)
                    return self._smooth_diff(yaw, 0.0, w)
                back = math.pi - move_dir
                # back off only after 2 s, otherwise it oscillates between goto and go at the
                # border
                if self.fnow - self.blocked_since > 2.0 and not self._blocked(back, scan):
                    v = max(p['min_speed'], 0.08)
                    return self._smooth_diff(yaw, -sgn * v, math.copysign(v / 0.4, e))
            if self._backoff_if_stuck(sgn, scan):
                return self._esc_dir[0], 0.0, 0.0
            return 0.0, 0.0, 0.0
        self.blocked_since = None
        return self._smooth_diff(yaw, sgn * p['narrow_speed'], w)

    def _note_stuck(self, sgn):
        """Record a back-off; after ban_after at the same spot, ban the area ahead for ban_time."""
        p = self.p
        pose = self._pose_now
        if pose is None or sgn < 0:
            return  # blocked while reversing out of a pocket: don't ban the exit
        x, y, yaw = pose
        self._stuck_log = [e for e in self._stuck_log if self.fnow - e[0] < 30.0] + [
            (self.fnow, x, y)
        ]
        same = [e for e in self._stuck_log if math.hypot(e[1] - x, e[2] - y) < p['ban_near']]
        if len(same) < p['ban_after']:
            return
        reach = (p['half_length'] if sgn > 0 else (p['rear_length'] or p['half_length'])) + 0.10
        bx, by = x + sgn * reach * math.cos(yaw), y + sgn * reach * math.sin(yaw)
        self.bans.append((bx, by, self.fnow + p['ban_time']))
        self._stuck_log = []
        self._ban_new = True
        self.say(
            f'{len(same)} раза упёрся в одном месте — тут не пролезть: запрещаю пятно '
            f'({bx:.2f},{by:.2f}) на {p["ban_time"]:.0f} с, ищу другой путь'
        )

    def _backoff_if_stuck(self, sgn, scan=None):
        """Back off ~5 cm after 2.5 s in front of an obstacle, unless blocked behind too."""
        if scan is not None and self._blocked(math.pi if sgn > 0 else 0.0, scan):
            return False
        if (
            self.blocked_since is not None
            and self.fnow - self.blocked_since > 2.5
            and self.fnow > self._esc_until + 2.0
        ):
            self._esc_dir = (-sgn * max(self.p['min_speed'], 0.08), 0.0)
            self._esc_until = self.fnow + 0.6
            self.say('стою перед препятствием -> немного назад')
            self._note_stuck(sgn)
            return True
        return False

    def _nudge(self, scan, err=0.0, away=None):
        """
        Move along our axis towards free space when there is no room to turn.

        err is the target direction (rad), the arc bends towards it. The direction is held for 1.5
        s
        so the robot does not jitter at a wall. `away` (world heading) means move away from that
        direction, e.g. back off from a narrow passage instead of into it.
        """
        p = self.p
        v = max(p['min_speed'], 0.08)
        if scan is None:
            return self._smooth_diff(self._yaw_now, -v, 0.0)
        now = self.fnow
        d = self._nudge_dir
        if away is not None:
            da = -1 if math.cos(self._yaw_now - away) > 0 else 1
            if not self._blocked(0.0 if da > 0 else math.pi, scan):
                return self._smooth_diff(self._yaw_now, da * v, 0.0)
            # blocked away from the passage too: pick the freer side
        if d == 0 or now > self._nudge_until:
            a, r = scan
            ok = np.isfinite(r) & (r > p['min_range'])
            px = p['laser_x'] + r[ok] * np.cos(a[ok])
            py = p['laser_y'] + r[ok] * np.sin(a[ok])
            near = np.hypot(px, py) < self._turn_r() + 0.05
            front = float(np.sum(near & (px > 0)))
            back = float(np.sum(near & (px < 0)))
            d = 1 if back >= front else -1  # tie -> forward, the lidar sees better there
            self._nudge_dir, self._nudge_until = d, now + 1.5
        if self._blocked(0.0 if d > 0 else math.pi, scan):
            d = -d
            self._nudge_dir, self._nudge_until = d, now + 1.5
            if self._blocked(0.0 if d > 0 else math.pi, scan):
                return self._smooth_diff(self._yaw_now, 0.0, 0.0)
        w = 0.0
        if abs(err) > 0.05:
            # arc towards the target, mirrored when reversing
            w = math.copysign(v / 0.5, err) * (1.0 if d > 0 else -1.0)
        return self._smooth_diff(self._yaw_now, d * v, w)

    def _smooth_diff(self, yaw, v, w):
        """Limit linear and angular acceleration (accel, ang_accel)."""
        p = self.p
        dt = min(0.2, max(1e-3, self.fnow - self._last_t)) if self._last_t else 0.05
        self._last_t = self.fnow
        dv = p['accel'] * dt * (2.0 if self._narrow_now else 1.0)
        dw = p['ang_accel'] * dt
        v = self._last_v + max(-dv, min(dv, v - self._last_v))
        # start turning in place at min_wz (motor dead zone)
        if v == 0.0 and abs(w) >= p['min_wz'] and abs(self._last_w) < p['min_wz']:
            self._last_w = math.copysign(p['min_wz'], w)
        w = self._last_w + max(-dw, min(dw, w - self._last_w))
        if abs(v) > 0.01 and abs(w) > 0.02 and not self._arc_ok(v, w):
            # the arc would swing a corner into a wall
            w = w * 0.5 if self._arc_ok(v, w * 0.5) else 0.0
        self._last_v, self._last_w = v, w
        self._last_vw = (v * math.cos(yaw), v * math.sin(yaw))
        return v, 0.0, w

    def _arc_ok(self, v, w, horizon=0.6):
        """
        Check that an arc (v, w) doesn't swing a body corner into a wall in the lidar's blind zone.

        The gap to map obstacles over `horizon` s must not drop below 2 cm unless it is already
        that
        small when driving straight or standing. Arcs that move the corner away are always allowed.
        Visible obstacles are handled by _blocked and the narrow passage centering.
        """
        p = self.p
        scan = self.last_scan
        if scan is None or p['half_length'] <= 0:
            return True
        px, py = self._safety_pts(scan, rmax=0.7, grow=0.04, only_map=True)  # blind zone only
        if px.size == 0:
            return True
        fl = p['front_length'] or p['half_length']
        rl = p['rear_length'] or p['half_length']
        hw = p['half_width']

        def gap(vv, ww):
            """Return the smallest body-to-point clearance (m, < 0 inside) over the horizon."""
            best = np.inf
            for tt in (horizon * 0.5, horizon):
                th = ww * tt
                if abs(ww) > 1e-6:
                    dx, dy = vv / ww * math.sin(th), vv / ww * (1 - math.cos(th))
                else:
                    dx, dy = vv * tt, 0.0
                c, s_ = math.cos(th), math.sin(th)
                qx, qy = px - dx, py - dy
                u = c * qx + s_ * qy
                q = -s_ * qx + c * qy
                ex = np.maximum(-rl - u, u - fl)
                ey = np.abs(q) - hw
                d = np.hypot(np.maximum(ex, 0), np.maximum(ey, 0)) + np.minimum(
                    np.maximum(ex, ey), 0
                )
                best = min(best, float(np.min(d)))
            return best

        g_arc = gap(v, w)
        if g_arc >= 0.02:
            return True
        return g_arc >= min(gap(v, 0.0), gap(0.0, 0.0)) - 0.005

    def _last_dir(self):
        """Return the current motion direction in the robot frame."""
        lvx, lvy = self._last_vw
        if math.hypot(lvx, lvy) < 0.03:
            return 0.0
        return wrap(math.atan2(lvy, lvx) - self._yaw_now)

    def _near_narrow(self, x, y):
        """Check whether the path within 0.4 m has cells not traversable in normal mode."""
        m = self.map
        for px, py in self.path:
            if math.hypot(px - x, py - y) > 0.4:
                break
            c = m.cell(px, py)
            if m.inside(*c) and not self.target_ok[c]:
                return True
        c = m.cell(x, y)
        return m.inside(*c) and not self.target_ok[c]

    def _side_gap(self, scan, ang_r=0.0):
        """(left, right) gaps from the robot center if walls are close on both sides of ang_r."""
        p = self.p
        a, r = scan
        ok = np.isfinite(r) & (r > p['min_range']) & (r < 0.8)
        if not ok.any():
            return None
        px = p['laser_x'] + r[ok] * np.cos(a[ok])
        py = p['laser_y'] + r[ok] * np.sin(a[ok])
        c, s_ = math.cos(ang_r), math.sin(ang_r)
        u = px * c + py * s_  # along the motion
        w = -px * s_ + py * c  # across, + = left
        band = (u > -0.05) & (u < 0.30)  # side walls and a bit ahead
        left = w[band & (w > 0)]
        right = -w[band & (w < 0)]
        lim = p['robot_radius'] + p['narrow_gap']
        if left.size == 0 or right.size == 0:
            return None
        dl, dr = float(left.min()), float(right.min())
        if dl < lim and dr < lim:
            return dl, dr
        return None

    def _escape(self, pose, scan):
        """If we barely moved for 3 s, drive away from the nearest obstacle for 0.5 s."""
        t = self.fnow
        if t < self._esc_until:
            if scan is not None and self._blocked(0.0 if self._esc_dir[0] > 0 else math.pi, scan):
                self._esc_until = t  # blocked that way too
                return None
            return self._esc_dir[0], self._esc_dir[1], 0.0
        t0, x0, y0 = self._prog[:3]
        yaw0 = self._prog[3] if len(self._prog) > 3 else pose[2]
        lvx, lvy = self._last_vw
        if (
            math.hypot(pose[0] - x0, pose[1] - y0) > 0.05
            or abs(wrap(pose[2] - yaw0)) > 0.35
            or math.hypot(lvx, lvy) < 0.04
        ):
            # moved, turned (turning in place is not stuck) or not asking to move: reset the timer
            self._prog = (t, pose[0], pose[1], pose[2])
            return None
        if t - t0 < 3.0 or scan is None:
            return None
        self._prog = (t, pose[0], pose[1], pose[2])
        a, r = scan
        ok = np.isfinite(r) & (r > self.p['min_range'])
        if not ok.any():
            return None
        px = self.p['laser_x'] + r[ok] * np.cos(a[ok])
        py = self.p['laser_y'] + r[ok] * np.sin(a[ok])
        k = int(np.argmin(np.hypot(px, py)))
        v = max(self.p['min_speed'], 0.10)
        # forward or back, whichever moves away from the obstacle and is not blocked
        vx = math.copysign(v, -px[k])
        if self._blocked(0.0 if vx > 0 else math.pi, scan):
            vx = -vx
            if self._blocked(0.0 if vx > 0 else math.pi, scan):
                return None  # blocked both ways
        self._esc_dir = (vx, 0.0)
        self._esc_until = t + 0.5  # ~5 cm, more is unsafe in narrow passages
        self.say('застрял -> отъезжаю от стены')
        return self._esc_dir[0], self._esc_dir[1], 0.0

    def _line_ok(self, x0, y0, x1, y1, need=0):
        m = self.map
        L = math.hypot(x1 - x0, y1 - y0)
        n = max(2, int(L / (m.res * 0.5)))
        for k in range(n + 1):
            i, j = m.cell(x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n)
            if not (m.inside(i, j) and self.trav[i, j] and self.clr[i, j] >= need):
                # the robot's own cell may be next to a wall
                if k * L / n > m.res * 2:
                    return False
        return True

    def _blocked(self, ang_r, scan):
        """Check for an obstacle within stop_dist of the body in direction ang_r."""
        p = self.p
        # lidar points plus map walls where the lidar is blind
        px, py = self._safety_pts(scan)
        if px.size == 0:
            return False
        # u along the motion direction, w sideways
        c, s_ = math.cos(ang_r), math.sin(ang_r)
        u = px * c + py * s_
        w = -px * s_ + py * c
        # Body rectangle, not the turning circle. Measure from the front when driving forward and
        # from the rear when reversing.
        hl = p['half_length'] or p['robot_radius']
        hw = p['half_width'] or p['robot_radius']
        ext = (p['front_length'] or hl) if math.cos(ang_r) >= 0 else (p['rear_length'] or hl)
        hit = (u > 0) & (u < ext + p['stop_dist']) & (np.abs(w) < hw + 0.02)
        if not hit.any():
            return False
        # Already touching (point right in front within the width): always stop, even in a narrow
        # passage, a small skew puts the gripper corner into the wall.
        if np.any((u > 0) & (u < ext + 0.03) & (np.abs(w) < hw + 0.005)):
            return True
        # In a narrow corridor the side walls fall into the corridor with a small skew; only points
        # almost straight ahead count.
        if self._side_gap(scan, ang_r) is not None:
            return bool(np.any(hit & (np.abs(w) < hw * 0.65)))
        return True

    # main step
    def go_to(self, x, y, tol=0.08):
        """Plan to (x, y) on the current map; the state becomes 'ARRIVED' when reached."""
        self.goto_pt, self.goto_tol, self.goto_err = (x, y), tol, None
        self.state = 'GOTO'
        self.margin = self.p['hard_margin']
        self.goal = None
        self._done_since = None
        self.last_plan = -1e9

    def go_home(self):
        """Return to the start pose; the state becomes 'DONE' at home."""
        self.state = 'HOME'
        self.margin = self.p['hard_margin']
        self.goal = None
        self.last_plan = -1e9

    def hold(self):
        """Stop planning and driving; the map keeps updating from new scans."""
        self.state = 'HOLD'
        self.goal = None
        self._publish([])

    def resume(self):
        """Continue coverage after hold() or go_to()."""
        self.state = 'COVER'
        self.goal = None
        self._done_since = None
        self.last_plan = -1e9

    def step(self, t, pose, scan=None, scan_pose=None):
        """Planner + driver in one call (simulator)."""
        self.plan_step(t, pose, scan, scan_pose)
        return self.follow_step(t, pose)

    def follow_step(self, t, pose):
        """Driver part, 20 Hz: velocity command along the current path."""
        self.fnow = t
        self._pose_now = pose
        self.trail.append((pose[0], pose[1]))
        if self.state in ('IDLE', 'DONE', 'HOLD', 'ARRIVED'):
            return 0.0, 0.0, 0.0
        if self.state == 'SPIN':
            return 0.0, 0.0, self.p['spin_wz']
        return self._follow(pose, self.last_scan)

    def plan_step(self, t, pose, scan=None, scan_pose=None):
        """
        Planner part: map update, state machine, target selection, path.

        scan_pose is the pose at the scan time, otherwise walls smear during turns.
        """
        p = self.p
        if self.state in ('IDLE', 'DONE'):
            return

        # map update on new scans only; the last scan is kept for safety checks
        if scan is not None:
            self.last_scan = scan
            self.map.update(
                scan_pose or pose,
                scan[0],
                scan[1],
                (p['laser_x'], p['laser_y']),
                p['min_range'],
                p['max_range'],
            )
            self._clear_body(pose, 0.8)
        if self.state in ('HOLD', 'ARRIVED'):
            return  # a task is driving, only keep the map up to date

        # time limit (coverage only; a task handles its own time)
        if self.state in ('SPIN', 'COVER') and t - self.t0 > p['time_limit']:
            self.say('ЛИМИТ ВРЕМЕНИ -> ДОМОЙ')
            self.state = 'HOME'
            self.margin = p['hard_margin']
            self.goal = None
            self.last_plan = -1e9

        # 0) initial 360 deg spin
        if (
            self.state == 'SPIN'
            and self.spin_acc == 0.0
            and scan is not None
            and not self._can_rotate(scan)
        ):
            self.say('мало места для разворота на старте — без осмотра 360°')
            self.state = 'COVER'
        if self.state == 'SPIN':
            self.spin_acc += abs(wrap(pose[2] - self.prev_yaw))
            self.prev_yaw = pose[2]
            if self.spin_acc < 2 * math.pi:
                return
            self.say('осмотр 360° закончен')
            self.state = 'COVER'

        self._mark_visited(pose)

        # a dead-end ban was just added: drop or replan the current target
        if self._ban_new and self.goal is not None:
            self._ban_new = False
            if self.goal[2] in POINT_GOALS:
                self.goal = None  # replan to the point: around or to the nearest reachable
                self.last_plan = -1e9
            else:
                self._goal_failed('тут не пролезть')

        # target reached?
        if self.goal is not None:
            dg = math.hypot(self.goal[0] - pose[0], self.goal[1] - pose[1])
            if self.goal[2] in ('goto', 'goto_near'):
                stuck = self.blocked_since is not None and t - self.blocked_since > 4.0
                late = t - self.goal_t > p['home_timeout']
                if dg < self.goto_tol or (dg < 0.25 and stuck) or late:
                    self.say(f'точка ({self.goal[0]:.2f},{self.goal[1]:.2f}): осталось {dg:.2f} м')
                    self.goto_err = dg
                    self.state = 'ARRIVED'
                    return
            elif self.goal[2] in ('home', 'home_near'):
                close = (dg < 0.25 and t - self.goal_t > p['home_timeout']) or (
                    dg < 0.5 and self.blocked_since is not None and t - self.blocked_since > 8.0
                )
                if dg < p['home_tol'] or close:
                    extra = '' if dg < p['home_tol'] else f' (не дотянулся {dg:.2f} м)'
                    self.say(f'ДОМА{extra}. время {t - self.t0:.1f} с, клеток {len(self.visited)}')
                    self.state = 'DONE'
                    return
            elif dg < p['visit_tol']:
                if self.goal[2] == 'cover':
                    self.visited.add(self.goal[3])
                    self._end_narrow(self.goal[3])
                elif self.goal[2] == 'frontier':
                    # frontier reached; if it didn't open up, don't come back
                    self.bad_frontier.append((self.goal[0], self.goal[1]))
                self.goal = None
                self.last_plan = -1e9
            elif t - self.goal_t > p['goal_timeout'] and self.goal[2] not in POINT_GOALS:
                self._goal_failed('таймаут')
            elif (
                self.blocked_since is not None
                and t - self.blocked_since > 4.0
                and self.goal[2] not in POINT_GOALS
            ):
                self.blocked_since = None
                self._goal_failed('путь перекрыт')

        # replan (without a target at most every 0.5 s, Dijkstra is not free)
        if (self.goal is None and t - self.last_plan > 0.5) or t - self.last_plan > p[
            'replan_period'
        ]:
            self._plan(t, pose)

    def stats(self):
        return {
            'core_state': self.state,
            'visited': len(self.visited),
            'targets': self.n_targets,
            'skipped': len(self.blacklist),
        }
