#!/usr/bin/env python3
"""
2D simulator for cover_core, no robot or ROS needed.

The world is a set of wall segments. The robot is the DSK2026 tank, a 384 x 430 mm rectangle
that drives forward/back and turns in place; collisions are checked against the rectangle.
The lidar is ray-cast with noise and an optional blind rear sector (--rear-mask). A zone counts
as visited when all four wheels are inside it.

  python3 sim_cover.py               # all mazes, images in out/
  python3 sim_cover.py dead_end -v   # one maze with the core log
  python3 sim_cover.py all --drift   # odometry drift instead of SLAM
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'my_robot'))
from cover_core import CoverCore, OCC, FREE  # noqa: E402

# DSK2026 base dimensions
DIFF_HALF_L = 0.192  # m, half length (frame 384 mm)
DIFF_HALF_W = 0.215  # m, half width incl. wheels (430 mm)
DIFF_REAR_L = (
    0.20  # m, center to the rear edge as known to the driver (a bit more than the body)
)
DIFF_FRONT_EXT = 0.0  # m, gripper overhang in front of the frame
DIFF_WHEELS = [(0.12, 0.19), (0.12, -0.19), (-0.12, 0.19), (-0.12, -0.19)]  # wheel centers
DIFF_TURN_R = math.hypot(DIFF_HALF_L + DIFF_FRONT_EXT, DIFF_HALF_W)  # turning circle
DIFF_LASER_X = 0.17  # m, lidar 17 cm in front of the center
REAR_MASK = (
    None  # (angle, range): rear sector hidden from the lidar, like the body mask (--rear-mask)
)


# Mazes: 4x2 or 4x4 m fields, origin in the bottom-left corner.
# walls: segments ((x1, y1), (x2, y2)); zones: (xmin, ymin, xmax, ymax); start: (x, y, yaw)
def box(x0, y0, x1, y1):
    return [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]


MAZES = {
    # island in the middle
    'island': dict(
        walls=box(0, 0, 4, 2) + box(1.3, 0.75, 2.7, 1.25),
        zones=[
            (0.1, 0.1, 1.1, 0.7),
            (2.9, 0.1, 3.9, 0.7),
            (2.9, 1.3, 3.9, 1.9),
            (1.4, 1.35, 2.6, 1.9),
        ],
        start=(0.5, 1.5, 0.0),
    ),
    # start in a dead end with three walls
    'dead_end': dict(
        walls=box(0, 0, 4, 2)
        + [
            ((0.65, 0), (0.65, 1.3)),
            ((1.6, 2), (1.6, 0.7)),
            ((2.5, 0), (2.5, 1.3)),
            ((3.2, 1.3), (4.0, 1.3)),
        ],
        zones=[
            (0.75, 0.05, 1.55, 0.7),
            (1.7, 1.1, 2.4, 1.9),
            (2.6, 0.1, 3.9, 1.2),
            (3.3, 1.4, 3.9, 1.9),
        ],
        start=(0.32, 0.4, math.pi / 2),
    ),
    # diagonal wall + island
    'diagonal': dict(
        walls=box(0, 0, 4, 2)
        + [((1.0, 0.0), (1.9, 1.2)), ((3.0, 2.0), (3.0, 1.3))]
        + box(2.7, 0.0, 3.1, 0.6),
        zones=[
            (0.1, 0.1, 0.9, 0.9),
            (2.0, 0.1, 2.65, 0.9),
            (3.15, 1.1, 3.9, 1.9),
            (1.2, 1.3, 2.9, 1.9),
            (3.15, 0.1, 3.9, 0.9),
        ],
        start=(0.4, 1.6, -math.pi / 2),
    ),
    # 4x4 with several islands and corridors
    'big': dict(
        walls=box(0, 0, 4, 4)
        + box(0.9, 0.9, 1.6, 1.6)
        + box(2.4, 0.9, 3.1, 1.6)
        + box(0.9, 2.4, 1.6, 3.1)
        + [((2.4, 4.0), (2.4, 2.4)), ((2.4, 2.4), (3.2, 2.4)), ((0.0, 2.0), (0.6, 2.0))],
        zones=[
            (0.1, 0.1, 0.8, 0.8),
            (3.2, 0.1, 3.9, 0.8),
            (2.5, 2.5, 3.9, 3.9),
            (0.1, 3.2, 0.8, 3.9),
            (1.7, 1.7, 2.3, 2.3),
        ],
        start=(0.4, 0.4, 0.0),
    ),
    # start in a 60 cm dead end facing into it: no room to turn, must reverse out
    'dsk_start': dict(
        walls=box(0, 0, 4, 3) + [((0.60, 0.0), (0.60, 1.0))] + box(1.6, 1.0, 2.6, 1.8),
        zones=[
            (0.0, 2.1, 1.0, 3.0),
            (3.0, 0.0, 4.0, 1.0),
            (3.0, 2.1, 4.0, 3.0),
            (1.6, 0.0, 2.6, 0.8),
        ],
        start=(0.30, 0.45, -math.pi / 2),
    ),
    # two rooms joined by a straight 60 cm corridor (no turning inside)
    'dsk_corridor': dict(
        walls=box(0, 0, 4.4, 2.4)
        + [
            ((1.6, 0.0), (1.6, 0.90)),
            ((2.8, 0.0), (2.8, 0.90)),
            ((1.6, 0.90), (2.8, 0.90)),
            ((1.6, 2.4), (1.6, 1.50)),
            ((2.8, 2.4), (2.8, 1.50)),
            ((1.6, 1.50), (2.8, 1.50)),
        ],
        zones=[
            (0.1, 0.1, 1.1, 1.0),
            (0.1, 1.4, 1.1, 2.3),
            (3.3, 0.1, 4.3, 1.0),
            (3.3, 1.4, 4.3, 2.3),
        ],
        start=(0.6, 1.2, 0.0),
    ),
}


def thick(walls, w=0.02):
    """Wall segment -> thin rectangle, so the lidar sees wall ends like on a real field."""
    out = []
    for (x1, y1), (x2, y2) in walls:
        L = math.hypot(x2 - x1, y2 - y1)
        nx, ny = -(y2 - y1) / L * w / 2, (x2 - x1) / L * w / 2
        ex, ey = (x2 - x1) / L * w / 2, (y2 - y1) / L * w / 2
        a = (x1 - ex + nx, y1 - ey + ny)
        b = (x2 + ex + nx, y2 + ey + ny)
        c = (x2 + ex - nx, y2 + ey - ny)
        d = (x1 - ex - nx, y1 - ey - ny)
        out += [(a, b), (b, c), (c, d), (d, a)]
    return out


def ray_segments(ox, oy, angs, walls, max_r):
    """Ray-cast ranges to the nearest wall (vectorized)."""
    dx, dy = np.cos(angs), np.sin(angs)
    best = np.full(angs.shape, np.inf)
    for (x1, y1), (x2, y2) in walls:
        ex, ey = x2 - x1, y2 - y1
        den = dx * ey - dy * ex
        with np.errstate(divide='ignore', invalid='ignore'):
            t = ((x1 - ox) * ey - (y1 - oy) * ex) / den
            u = ((x1 - ox) * dy - (y1 - oy) * dx) / den
        ok = (np.abs(den) > 1e-9) & (t > 0) & (u >= 0) & (u <= 1)
        best = np.where(ok & (t < best), t, best)
    best[best > max_r] = np.inf
    return best


def seg_dist(px, py, a, b):
    (x1, y1), (x2, y2) = a, b
    ex, ey = x2 - x1, y2 - y1
    L = ex * ex + ey * ey
    u = 0 if L == 0 else max(0, min(1, ((px - x1) * ex + (py - y1) * ey) / L))
    return math.hypot(px - (x1 + u * ex), py - (y1 + u * ey))


def rect_corners(x, y, yaw):
    hl, hw, fe = DIFF_HALF_L, DIFF_HALF_W, DIFF_FRONT_EXT
    c, s = math.cos(yaw), math.sin(yaw)
    pts = [(hl + fe, hw), (hl + fe, -hw), (-hl, -hw), (-hl, hw)]
    return [(x + px * c - py * s, y + px * s + py * c) for px, py in pts]


def _seg_cross(p1, p2, q1, q2):
    def o(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    return (o(p1, p2, q1) * o(p1, p2, q2) <= 0) and (o(q1, q2, p1) * o(q1, q2, p2) <= 0)


def rect_hits(x, y, yaw, walls):
    """Check whether the robot rectangle touches any wall."""
    cs = rect_corners(x, y, yaw)
    edges = [(cs[i], cs[(i + 1) % 4]) for i in range(4)]
    c, s = math.cos(yaw), math.sin(yaw)
    for a, b in walls:
        if seg_dist(x, y, a, b) > math.hypot(DIFF_HALF_L + DIFF_FRONT_EXT, DIFF_HALF_W) + 0.01:
            continue  # too far to touch
        for e1, e2 in edges:
            if _seg_cross(e1, e2, a, b):
                return True
        lx, ly = a[0] - x, a[1] - y  # wall end inside the body?
        u, w = lx * c + ly * s, -lx * s + ly * c
        if -DIFF_HALF_L <= u <= DIFF_HALF_L + DIFF_FRONT_EXT and abs(w) <= DIFF_HALF_W:
            return True
    return False


def run(
    name,
    drift=False,
    seed=1,
    plot=True,
    verbose=False,
    params=None,
    jitter=0.0,
    scan_noise=0.01,
    debug=None,
):
    rng = np.random.default_rng(seed)
    M = MAZES[name]
    walls, zones = thick(M['walls']), M['zones']
    x, y, yaw = M['start']
    # estimated pose (what the core sees): exact or drifting
    ex, ey, eyaw = x, y, yaw
    dt = 0.05
    n_rays = 400
    angs_r = np.linspace(-math.pi, math.pi, n_rays, endpoint=False)
    deg_r = np.degrees(angs_r)
    turn_r = math.hypot(DIFF_HALF_L + DIFF_FRONT_EXT, DIFF_HALF_W)
    prm = dict(
        robot_radius=round(turn_r + 0.01, 3),
        laser_x=DIFF_LASER_X,
        laser_y=0.0,
        time_limit=600.0,
        narrow_radius=0.235,
        half_length=DIFF_HALF_L + DIFF_FRONT_EXT,
        half_width=DIFF_HALF_W,
        front_length=DIFF_HALF_L + DIFF_FRONT_EXT,
        rear_length=DIFF_REAR_L,
        visit_tol=0.15,
        hard_margin=0.04,
        cover_cell=0.30,
        edge_bonus=0.0,
    )
    if params:
        prm.update(params)
    laser = (prm['laser_x'], prm['laser_y'])  # same lidar position as the core assumes
    core = CoverCore(prm)
    t = 0.0
    core.start(t, (ex, ey, eyaw))
    zone_hit = [False] * len(zones)
    collisions = 0
    true_trail = []
    scan_every = 2  # 10 Hz scans at 20 Hz control
    k = 0
    turn_sum, still, jerks, last_hd = 0.0, 0.0, 0, None
    vy_bad = 0
    rev_m, rev_run, rev_max = 0.0, 0.0, 0.0
    while t < 900:
        scan = None
        if k % scan_every == 0:
            lx = x + laser[0] * math.cos(yaw)
            ly = y + laser[0] * math.sin(yaw)
            r = ray_segments(lx, ly, angs_r + yaw, walls, 8.0)
            r = r + rng.normal(0, scan_noise, r.shape)
            if REAR_MASK is not None:  # like the body mask on the robot
                r[((deg_r > REAR_MASK[0]) | (deg_r < -REAR_MASK[0])) & (r <= REAR_MASK[1])] = (
                    np.inf
                )
            scan = (angs_r.copy(), r)
        # jitter: pose noise like SLAM corrections
        jx, jy, jyaw = (
            (rng.normal(0, jitter), rng.normal(0, jitter), rng.normal(0, jitter * 0.5))
            if jitter > 0
            else (0.0, 0.0, 0.0)
        )
        vx, vy, wz = core.step(t, (ex + jx, ey + jy, eyaw + jyaw), scan)
        # smoothness metrics: total turning, standing time, direction changes
        turn_sum += abs(wz) * dt
        sp = math.hypot(vx, vy)
        if core.state in ('COVER', 'HOME'):
            if sp < 0.03 and abs(wz) < 0.05:
                still += dt
            if sp > 0.03:
                hd = math.atan2(vy, vx) + yaw
                if last_hd is not None:
                    dh = abs(math.atan2(math.sin(hd - last_hd), math.cos(hd - last_hd)))
                    if dh > math.radians(45) * dt / 0.05 and dh > math.radians(20):
                        jerks += 1
                last_hd = hd
        for m in core.log:
            if verbose:
                print(f'[{t:6.1f}] {m}')
        core.log.clear()
        if core.state == 'DONE':
            break
        # true motion
        if abs(vy) > 1e-6:
            vy_bad += 1  # the tank can't move sideways, the core must not ask for it
            vy = 0.0
        c, s = math.cos(yaw), math.sin(yaw)
        nx = x + (vx * c - vy * s) * dt
        ny = y + (vx * s + vy * c) * dt
        nyaw = math.atan2(math.sin(yaw + wz * dt), math.cos(yaw + wz * dt))
        # collisions: don't move into walls
        if rect_hits(nx, ny, nyaw, walls):
            collisions += 1
            if debug is not None:
                debug.append(
                    (
                        round(t, 1),
                        round(x, 2),
                        round(y, 2),
                        round(math.degrees(yaw)),
                        round(vx, 2),
                        round(wz, 2),
                        core.state,
                        core._reverse,
                    )
                )
        else:
            if vx < -0.01:
                rev_m += abs(vx) * dt  # distance driven in reverse
                rev_run += abs(vx) * dt
                rev_max = max(rev_max, rev_run)
            else:
                rev_run = 0.0
            x, y, yaw = nx, ny, nyaw
        # estimated pose
        if drift:
            ce, se = math.cos(eyaw), math.sin(eyaw)
            vxn = vx * (1 + rng.normal(0.03, 0.02))
            vyn = vy * (1 + rng.normal(-0.03, 0.02))
            ex += (vxn * ce - vyn * se) * dt
            ey += (vxn * se + vyn * ce) * dt
            eyaw = yaw + 0.0  # heading from the IMU is nearly exact
        else:
            ex, ey, eyaw = x, y, yaw
        # zones
        for i, (zx0, zy0, zx1, zy1) in enumerate(zones):
            cw, sw = math.cos(yaw), math.sin(yaw)  # all 4 wheels inside the zone
            if all(
                zx0 <= x + wx * cw - wy * sw <= zx1 and zy0 <= y + wx * sw + wy * cw <= zy1
                for wx, wy in DIFF_WHEELS
            ):
                zone_hit[i] = True
        true_trail.append((x, y))
        t += dt
        k += 1

    home_err = math.hypot(x - M['start'][0], y - M['start'][1])
    tr = np.array(true_trail) if true_trail else np.zeros((1, 2))
    path_len = float(np.sum(np.hypot(np.diff(tr[:, 0]), np.diff(tr[:, 1]))))
    res = dict(
        name=name,
        time=round(t, 1),
        state=core.state,
        zones=f'{sum(zone_hit)}/{len(zones)}',
        path_m=round(path_len, 1),
        turn_rad=round(turn_sum, 1),
        still_s=round(still, 1),
        jerks=jerks,
        home_err=round(home_err, 2),
        collisions=collisions,
        **core.stats(),
    )
    res['vy_bad'] = vy_bad
    res['rev_m'] = round(rev_m, 1)  # m in reverse in total
    res['rev_max'] = round(rev_max, 2)  # m, longest reverse stretch
    if plot:
        draw(name, M, core, true_trail, zone_hit, res, drift)
    return res


def draw(name, M, core, trail, zone_hit, res, drift):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    m = core.map
    st = m.states()
    img = np.full(st.shape + (3,), 0.85)
    img[st == FREE] = (1, 1, 1)
    img[st == OCC] = (0.25, 0.25, 0.25)
    fig, ax = plt.subplots(figsize=(9, 9 * 0.6 if max(w[1][1] for w in M['walls']) <= 2.01 else 9))
    ext = [m.ox, m.ox + m.n * m.res, m.oy, m.oy + m.n * m.res]
    ax.imshow(np.transpose(img, (1, 0, 2)), origin='lower', extent=ext, interpolation='nearest')
    for i, (x0, y0, x1, y1) in enumerate(M['zones']):
        ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=True,
                alpha=0.25,
                color='tab:green' if zone_hit[i] else 'tab:red',
            )
        )
    for (x1, y1), (x2, y2) in M['walls']:
        ax.plot([x1, x2], [y1, y2], color='tab:blue', lw=3)
    tr = np.array(trail)
    ax.plot(tr[:, 0], tr[:, 1], color='tab:orange', lw=1.2)
    sx, sy, syaw = M['start']
    ax.add_patch(
        Polygon(rect_corners(sx, sy, syaw), closed=True, fill=False, color='black', lw=1.5)
    )
    xs = [p for w in M['walls'] for p in (w[0][0], w[1][0])]
    ys = [p for w in M['walls'] for p in (w[0][1], w[1][1])]
    ax.set_xlim(min(xs) - 0.2, max(xs) + 0.2)
    ax.set_ylim(min(ys) - 0.2, max(ys) + 0.2)
    ax.set_aspect('equal')
    ax.set_title(
        f"{name}{' (дрейф одометрии)' if drift else ''}: зоны {res['zones']}, "
        f"время {res['time']} с, ошибка дома {res['home_err']} м, столкн. {res['collisions']}"
    )
    os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
    fig.savefig(
        os.path.join(HERE, 'out', f"{name}{'_drift' if drift else ''}.png"),
        dpi=80,
        bbox_inches='tight',
    )
    plt.close(fig)


if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith('-') else 'all'
    drift = '--drift' in sys.argv
    if '--laser-x' in sys.argv:  # lidar x offset, m
        DIFF_LASER_X = float(sys.argv[sys.argv.index('--laser-x') + 1])
    if '--front-ext' in sys.argv:  # gripper overhang, m
        DIFF_FRONT_EXT = float(sys.argv[sys.argv.index('--front-ext') + 1])
    if '--rear-mask' in sys.argv:  # rear mask like on the robot
        REAR_MASK = (100.0, 0.45)
    names = list(MAZES) if which == 'all' else [which]
    for n in names:
        print(run(n, drift=drift, verbose=('-v' in sys.argv)))
