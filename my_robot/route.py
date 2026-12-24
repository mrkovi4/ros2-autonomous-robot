#!/usr/bin/env python3
"""
Route planning over the recorded path (no ROS).

The robot only drives where it was driven during recording, with the same heading, so its
footprint goes wherever it went before (narrow 50-60 cm passages included).

Graph: vertices are path poses; edges join consecutive poses and poses where the path crosses
itself (closer than 10 cm and within 30 deg). Routes are shortest paths (Dijkstra). Edges can be
driven both ways, so going back along a segment means reversing with the recorded heading
instead of turning around in a tight spot.

Start offset: the recording map starts at S_t, the attempt map at S_a, and ICP gives T (S_a
relative to S_t). A recorded point p maps to the attempt map as p_a = S_a * T^-1 * S_t^-1 * p.
"""
import heapq
import math

import numpy as np

try:
    from my_robot.geom import wrap
    from my_robot.scan_match import compose, inverse
except ImportError:
    from geom import wrap
    from scan_match import compose, inverse


class Route:
    def __init__(
        self,
        teach,
        start_offset=(0.0, 0.0, 0.0),
        start_now=(0.0, 0.0, 0.0),
        link_dist=0.10,
        link_deg=30.0,
        k_rot=0.15,
    ):
        """
        Build the route graph from a teach.yaml dict, moved into the current attempt's map.

        start_offset is T from ICP, start_now is S_a (robot pose in the attempt map at start),
        k_rot is the turning cost in meters per radian.
        """
        S_t = tuple(teach.get('start_pose', (0.0, 0.0, 0.0)))
        M = compose(start_now, compose(inverse(start_offset), inverse(S_t)))  # S_a * T^-1 * S_t^-1
        self.pts = np.array([compose(M, (p[0], p[1], p[2])) for p in teach['path']], float)
        self.marks = []
        for m in teach.get('marks', []):
            m2 = dict(m)
            m2['pose'] = compose(M, tuple(m['pose']))
            self.marks.append(m2)
        self.k_rot = k_rot
        self._build(link_dist, math.radians(link_deg))

    def _cost(self, i, j):
        a, b = self.pts[i], self.pts[j]
        return math.hypot(b[0] - a[0], b[1] - a[1]) + self.k_rot * abs(wrap(b[2] - a[2]))

    def _build(self, link_dist, link_rad):
        n = len(self.pts)
        self.adj = [[] for _ in range(n)]
        for i in range(n - 1):
            c = self._cost(i, i + 1)
            self.adj[i].append((i + 1, c))
            self.adj[i + 1].append((i, c))
        # shortcuts: compare only poses in neighbouring grid cells
        cell = {}
        key = np.floor(self.pts[:, :2] / link_dist).astype(int)
        for i, k in enumerate(map(tuple, key)):
            cell.setdefault(k, []).append(i)
        for i, (kx, ky) in enumerate(map(tuple, key)):
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for j in cell.get((kx + dx, ky + dy), ()):
                        if j <= i + 1:
                            continue
                        a, b = self.pts[i], self.pts[j]
                        if (
                            math.hypot(b[0] - a[0], b[1] - a[1]) < link_dist
                            and abs(wrap(b[2] - a[2])) < link_rad
                        ):
                            c = self._cost(i, j)
                            self.adj[i].append((j, c))
                            self.adj[j].append((i, c))

    def mark(self, kind, n=None):
        """Mark by kind and number, or the first mark of that kind."""
        for m in self.marks:
            if m['kind'] == kind and (n is None or m['id'] == n):
                return m
        return None

    def nearest(self, x, y, yaw=None):
        d = np.hypot(self.pts[:, 0] - x, self.pts[:, 1] - y)
        if yaw is not None:
            d = d + 0.1 * np.abs(np.angle(np.exp(1j * (self.pts[:, 2] - yaw))))
        return int(np.argmin(d))

    def plan(self, i0, i1):
        """Shortest path from vertex i0 to i1 as a list of indices, or None."""
        dist = {i0: 0.0}
        prev = {}
        pq = [(0.0, i0)]
        while pq:
            d, u = heapq.heappop(pq)
            if u == i1:
                break
            if d > dist.get(u, 1e18):
                continue
            for v, c in self.adj[u]:
                nd = d + c
                if nd < dist.get(v, 1e18):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
        if i1 not in dist:
            return None
        out = [i1]
        while out[-1] != i0:
            out.append(prev[out[-1]])
        return out[::-1]

    def poses(self, idx):
        """
        Return route poses with the motion per step: [(x, y, yaw, dir)].

        dir is +1 forward, -1 reverse, 0 turn in place.
        """
        out = []
        for k, i in enumerate(idx):
            x, y, yaw = self.pts[i]
            if k == 0:
                out.append((x, y, yaw, 0))
                continue
            px, py, pyaw = self.pts[idx[k - 1]]
            d = math.hypot(x - px, y - py)
            if d < 0.03 or abs(wrap(yaw - pyaw)) > 5.0 * d:  # turn in place (with SLAM noise)
                mv = 0
            else:
                mid = pyaw + wrap(yaw - pyaw) / 2
                mv = 1 if (x - px) * math.cos(mid) + (y - py) * math.sin(mid) >= 0 else -1
            out.append((x, y, yaw, mv))
        return out

    def route_to_mark(self, pose, kind, n=None):
        """Route from the current pose to a mark; the last pose is the mark pose."""
        m = self.mark(kind, n)
        if m is None:
            return None
        i0 = self.nearest(*pose)
        idx = self.plan(i0, m['path_index'])
        if idx is None:
            return None
        ps = self.poses(idx)
        mx, my, myaw = m['pose']
        ps[-1] = (mx, my, myaw, ps[-1][3])
        return ps


def pedestal_points(marks, reach=0.29, half=0.05, skip=None):
    """
    Pedestals as obstacle points (square outline) placed `reach` m in front of each pedestal mark.

    `skip` is the pedestal we are driving to, it must not block the approach.
    """
    pts = []
    for m in marks:
        if m['kind'] != 'pedestal' or m['id'] == skip:
            continue
        x, y, yaw = m['pose']
        cx, cy = x + reach * math.cos(yaw), y + reach * math.sin(yaw)
        for t in np.linspace(-half, half, 5):
            for sx, sy in ((t, -half), (t, half), (-half, t), (half, t)):
                pts.append(
                    (
                        cx + sx * math.cos(yaw) - sy * math.sin(yaw),
                        cy + sx * math.sin(yaw) + sy * math.cos(yaw),
                    )
                )
    return pts
