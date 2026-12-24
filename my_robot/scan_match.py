#!/usr/bin/env python3
"""
Point-to-line ICP between two scans (no ROS).

Used at start to find how the robot is placed relative to the recorded start: `ref` is the start
scan from teach.yaml, `cur` is the current scan, both as (x, y) points in the robot frame.
The result T = (dx, dy, dyaw) is the current pose in the frame of the recorded start pose.

A corner (two walls) constrains all three DOF; a single wall leaves the along-wall direction
unconstrained, which is reported as quality['weak'].
"""
import math

import numpy as np

try:
    from my_robot.geom import wrap
except ImportError:
    from geom import wrap


def _normals(ref, k=6):
    """Wall normal at every point, from its k nearest neighbours."""
    n = len(ref)
    d2 = ((ref[:, None, :] - ref[None, :, :]) ** 2).sum(-1)
    idx = np.argsort(d2, axis=1)[:, :k]
    nrm = np.zeros_like(ref)
    for i in range(n):
        p = ref[idx[i]] - ref[idx[i]].mean(0)
        _, _, vt = np.linalg.svd(p, full_matrices=False)
        nrm[i] = vt[-1]  # smallest singular vector = across the wall
    return nrm


def _thin(p, step=0.02):
    """Keep at most one point per `step` cell (faster, and long walls don't dominate)."""
    if len(p) == 0:
        return p
    key = np.floor(p / step).astype(np.int64)
    _, keep = np.unique(key, axis=0, return_index=True)
    return p[np.sort(keep)]


def icp(ref, cur, init=(0.0, 0.0, 0.0), iters=30, max_range=3.0):
    """Return ((dx, dy, dyaw), quality) with quality keys rmse, inliers, weak, ok."""
    ref = np.asarray(ref, float)
    cur = np.asarray(cur, float)
    ref = _thin(ref[np.hypot(ref[:, 0], ref[:, 1]) < max_range])
    cur = _thin(cur[np.hypot(cur[:, 0], cur[:, 1]) < max_range])
    if len(ref) < 20 or len(cur) < 20:
        return tuple(init), {'rmse': 1.0, 'inliers': 0.0, 'weak': True, 'ok': False}
    nrm = _normals(ref)
    tx, ty, th = init
    thr = 0.30
    for it in range(iters):
        c, s = math.cos(th), math.sin(th)
        p = cur @ np.array([[c, s], [-s, c]]) + [tx, ty]  # R(th) * cur + t
        d2 = ((p[:, None, :] - ref[None, :, :]) ** 2).sum(-1)
        j = np.argmin(d2, axis=1)
        dist = np.sqrt(d2[np.arange(len(p)), j])
        m = dist < thr
        if m.sum() < 10:
            break
        P, Rr, N = p[m], ref[j[m]], nrm[j[m]]
        e = ((P - Rr) * N).sum(1)  # distance to the wall line
        # derivative w.r.t. rotation about (tx, ty): (x, y) -> (-y, x)
        rot = np.c_[-(P[:, 1] - ty), P[:, 0] - tx]
        J = np.c_[N[:, 0], N[:, 1], (N * rot).sum(1)]
        H = J.T @ J + np.diag([1e-6, 1e-6, 1e-6])
        delta = -np.linalg.solve(H, J.T @ e)
        tx += delta[0]
        ty += delta[1]
        th += delta[2]
        thr = max(0.05, thr * 0.7)
        if abs(delta[0]) < 1e-4 and abs(delta[1]) < 1e-4 and abs(delta[2]) < 1e-4:
            break
    # quality
    c, s = math.cos(th), math.sin(th)
    p = cur @ np.array([[c, s], [-s, c]]) + [tx, ty]
    d2 = ((p[:, None, :] - ref[None, :, :]) ** 2).sum(-1)
    dist = np.sqrt(d2.min(1))
    inl = dist < 0.05
    rmse = float(np.sqrt(np.mean(dist[inl] ** 2))) if inl.any() else 1.0
    # weak direction: small eigenvalue of the normal matrix (single wall)
    j = np.argmin(d2, axis=1)
    N = nrm[j[inl]] if inl.any() else nrm[:1]
    Hxy = N.T @ N
    ev = np.linalg.eigvalsh(Hxy)
    weak = bool(ev[0] < 0.05 * max(ev[1], 1e-9))
    q = {
        'rmse': round(rmse, 4),
        'inliers': round(float(inl.mean()), 2),
        'weak': weak,
        'ok': bool(inl.mean() > 0.5 and rmse < 0.03 and not weak),
    }
    return (float(tx), float(ty), float(th)), q


def hint(off, tol_xy=0.02, tol_deg=1.5):
    """
    Human-readable hint on how to move the robot back onto the recorded start.

    `off` is the current pose relative to the recorded start. Returns (ok, text).
    """
    dx, dy, dth = off
    deg = math.degrees(dth)
    parts = []
    if abs(dx) > tol_xy:
        parts.append(f'{"назад" if dx > 0 else "вперёд"} на {abs(dx) * 100:.0f} см')
    if abs(dy) > tol_xy:
        parts.append(f'{"вправо" if dy > 0 else "влево"} на {abs(dy) * 100:.0f} см')
    if abs(deg) > tol_deg:
        parts.append(f'повернуть {"по" if deg > 0 else "против"} часовой на {abs(deg):.1f}°')
    ok = not parts
    return ok, (
        'ТОЧНО (сдвиг {:+.0f} см, {:+.0f} см, {:+.1f}°)'.format(dx * 100, dy * 100, deg)
        if ok
        else 'подвинь: ' + ', '.join(parts)
    )


def compose(a, b):
    """Pose composition a * b (b expressed in the frame of a)."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2]))


def inverse(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2])
