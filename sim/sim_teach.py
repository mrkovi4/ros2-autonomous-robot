#!/usr/bin/env python3
"""
Teach-and-repeat simulation without ROS.

  1. Recording: a scripted "human" drives the tank like with a gamepad and marks the pedestals
     and the drop zone; recorded with TeachRecorder as in teach.py.
  2. Attempt: the robot is placed with a small start offset, ICP finds it, the routes are moved
     and the robot drives to every pedestal and to the drop zone.
  Checked: contacts with walls and pedestals (body rectangle) and arrival accuracy.

  python3 sim_teach.py             # 5 attempts with random start offsets
  python3 sim_teach.py --plot      # + sim/out/teach.png
  python3 sim_teach.py --seed 5 -n 3
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'my_robot'))
sys.path.insert(0, HERE)
import sim_cover as S  # noqa: E402
from replay import ReplayDriver  # noqa: E402
from route import Route, pedestal_points  # noqa: E402
from scan_match import compose, icp, inverse  # noqa: E402
from teach_core import TeachRecorder, scan_to_points  # noqa: E402

# field ~2.4 x 4.8 m with partitions and 60 cm passages
WALLS = S.box(0, 0, 2.4, 4.8) + [
    ((0.0, 1.4), (1.8, 1.4)),  # A: 60 cm passage on the right
    ((0.66, 2.6), (2.4, 2.6)),  # B: 66 cm passage on the left
    ((1.2, 3.4), (1.2, 4.8)),  # C: two pockets at the top
]
PEDESTALS = [(0.40, 0.90), (1.00, 2.05), (0.33, 4.30), (1.90, 4.30)]  # centers, 10 x 10 cm
PED_HALF = 0.05
# Start with the back against the bottom wall and ~10 cm from the right wall; flush against it
# the rear corner would hit the wall on any turn.
START = (2.4 - 0.01 - 0.10 - 0.215, 0.01 + 0.192 + 0.005, math.pi / 2)
SEGS = S.thick(WALLS)
PED_SEGS = [
    s
    for (cx, cy) in PEDESTALS
    for s in S.box(cx - PED_HALF, cy - PED_HALF, cx + PED_HALF, cy + PED_HALF)
]
ANGS = np.linspace(-math.pi, math.pi, 400, endpoint=False)
# lidar x offset from the center, m (--laser-x)
LASER_X = float(sys.argv[sys.argv.index('--laser-x') + 1]) if '--laser-x' in sys.argv else 0.0


def lidar(pose, rng, noise=0.01):
    lx = pose[0] + LASER_X * math.cos(pose[2])
    ly = pose[1] + LASER_X * math.sin(pose[2])
    r = S.ray_segments(lx, ly, ANGS + pose[2], SEGS, 8.0)  # the lidar can't see the pedestals
    return ANGS.copy(), r + rng.normal(0, noise, r.shape)


def hits(pose):
    return S.rect_hits(pose[0], pose[1], pose[2], SEGS + PED_SEGS)


# scripted driver: turns in place and drives straight
class Human:
    def __init__(self, pose, rec, rng, jitter):
        self.pose, self.rec, self.rng, self.jit = list(pose), rec, rng, jitter
        self.t = 0.0
        self.coll = 0
        self.trail = []

    def est(self):  # pose as seen by SLAM during recording (+ noise)
        e = compose(inverse(START), self.pose)
        j = self.jit
        return (
            e[0] + self.rng.normal(0, j),
            e[1] + self.rng.normal(0, j),
            e[2] + self.rng.normal(0, j * 0.5),
        )

    def _move(self, v, w, dt=0.05):
        x, y, yaw = self.pose
        n = (x + v * math.cos(yaw) * dt, y + v * math.sin(yaw) * dt, yaw + w * dt)
        if hits(n):
            self.coll += 1
        else:
            self.pose = list(n)
        self.t += dt
        self.trail.append(tuple(self.pose))
        self.rec.add_pose(*self.est())

    def face(self, yaw):
        n = 0
        while abs(
            math.atan2(math.sin(yaw - self.pose[2]), math.cos(yaw - self.pose[2]))
        ) > math.radians(1):
            n += 1
            if n > 400:
                raise RuntimeError(
                    f'человек не может повернуться в {self.pose} -> {math.degrees(yaw):.0f}°'
                    ' (стена/пьедестал)'
                )
            e = math.atan2(math.sin(yaw - self.pose[2]), math.cos(yaw - self.pose[2]))
            self._move(0.0, math.copysign(min(0.5, max(0.2, 1.5 * abs(e))), e))

    def go(self, x, y, back=False):
        a = math.atan2(y - self.pose[1], x - self.pose[0])
        self.face(a + (math.pi if back else 0.0))
        n = 0
        while True:
            along = (x - self.pose[0]) * math.cos(a) + (y - self.pose[1]) * math.sin(
                a
            )  # remaining distance
            if along < 0.005:
                break
            n += 1
            if n > 1500:
                raise RuntimeError(f'человек не может доехать {self.pose} -> ({x}, {y})')
            # small steering corrections to hit the point
            want = math.atan2(y - self.pose[1], x - self.pose[0]) + (math.pi if back else 0.0)
            e = math.atan2(math.sin(want - self.pose[2]), math.cos(want - self.pose[2]))
            w = 1.5 * e if math.hypot(x - self.pose[0], y - self.pose[1]) > 0.05 else 0.0
            self._move((-1 if back else 1) * min(0.18, max(0.03, along)), w)

    def mark(self, kind):
        print('  ', self.rec.mark(kind, *self.est()))


def teach_run(rng, jitter):
    rec = TeachRecorder()
    h = Human(START, rec, rng, jitter)
    a, r = lidar(START, rng, 0.003)
    rec.set_start_scan(scan_to_points(a, r, LASER_X))
    rec.add_pose(*h.est())
    # The route as a human would drive it: turn only 30+ cm from walls, pass pedestals with 5+ cm
    # clearance (replay is accurate to 2-3 cm).
    h.go(START[0], 0.75)
    h.face(-math.pi / 2)
    h.mark('drop')  # drop
    h.go(0.70, 0.90)
    h.face(math.pi)
    h.mark('pedestal')  # P1
    h.go(0.95, 0.90, back=True)
    h.go(2.08, 0.90)
    h.go(2.08, 2.05)
    h.go(1.30, 2.05)
    h.face(math.pi)
    h.mark('pedestal')  # P2
    h.go(1.60, 2.05, back=True)
    h.go(1.60, 1.72)
    h.go(0.33, 1.72)
    h.go(0.33, 4.00)
    h.face(math.pi / 2)
    h.mark('pedestal')  # P3
    h.go(0.33, 3.00, back=True)
    h.go(1.90, 3.00)
    h.go(1.90, 4.00)
    h.face(math.pi / 2)
    h.mark('pedestal')  # P4
    h.go(1.90, 3.00, back=True)
    h.go(0.33, 3.00)
    h.go(0.33, 1.72)
    h.go(2.08, 1.72)
    h.go(2.08, 0.75)
    h.face(-math.pi / 2)
    print(f'   запись: {h.t:.0f} с, след {len(rec.path)} точек, касаний {h.coll}')
    return rec.to_dict(), h


def attempt(teach, rng, offset, jitter, verbose=False):
    """Run one attempt with the start shifted by `offset` (in the start frame)."""
    true = list(compose(START, offset))
    a, r = lidar(true, rng)
    T, q = icp(np.array(teach['start_scan']), scan_to_points(a, r, LASER_X))
    route = Route(teach, start_offset=T, start_now=(0.0, 0.0, 0.0))
    S_a = tuple(true)  # the attempt map starts where the robot was placed

    def est():
        e = compose(inverse(S_a), true)
        return (
            e[0] + rng.normal(0, jitter),
            e[1] + rng.normal(0, jitter),
            e[2] + rng.normal(0, jitter * 0.5),
        )

    t, coll, trail, errs, blocked = 0.0, 0, [], [], 0
    order = [
        ('pedestal', 1),
        ('drop', 1),
        ('pedestal', 2),
        ('drop', 1),
        ('pedestal', 3),
        ('drop', 1),
        ('pedestal', 4),
        ('drop', 1),
    ]
    for kind, n in order:
        poses = route.route_to_mark(est(), kind, n)
        obst = pedestal_points(route.marks, reach=0.30, skip=n if kind == 'pedestal' else None)
        drv = ReplayDriver(poses, params={'laser_x': LASER_X}, obstacles=obst)
        st = 'run'
        t0 = t
        while st == 'run' and t - t0 < 120:
            a, r = lidar(true, rng)
            v, w, st = drv.step(t, est(), (a, r))
            x, y, yaw = true
            n_ = (x + v * math.cos(yaw) * 0.05, y + v * math.sin(yaw) * 0.05, yaw + w * 0.05)
            if hits(n_):
                coll += 1
            else:
                true[:] = n_
            trail.append(tuple(true))
            t += 0.05
        # accuracy: actual pose vs. recorded pose (world frame)
        m = [mm for mm in teach['marks'] if mm['kind'] == kind and mm['id'] == n][0]
        # where the "human" stood (recorded, relative to the start)
        ideal = compose(START, m['pose'])
        e_xy = math.hypot(true[0] - ideal[0], true[1] - ideal[1])
        e_yaw = math.degrees(
            math.atan2(math.sin(true[2] - ideal[2]), math.cos(true[2] - ideal[2]))
        )
        errs.append((kind, n, e_xy, e_yaw, st))
        blocked += st != 'done'
        if verbose:
            print(
                f'     {kind} {n}: {st}, {t - t0:.0f} с, ошибка {e_xy * 100:.1f} см {e_yaw:+.1f}°'
            )
    return dict(T=T, icp=q, time=t, coll=coll, errs=errs, blocked=blocked, trail=trail)


def plot(teach_h, res, path):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Rectangle

    fig, ax = plt.subplots(figsize=(5, 9))
    for (x1, y1), (x2, y2) in WALLS:
        ax.plot([x1, x2], [y1, y2], color='tab:blue', lw=3)
    for cx, cy in PEDESTALS:
        ax.add_patch(
            Rectangle((cx - PED_HALF, cy - PED_HALF), 2 * PED_HALF, 2 * PED_HALF, color='black')
        )
    ax.add_patch(Rectangle((1.8, 0), 0.6, 0.6, fill=False, color='green', lw=2))
    t = np.array(teach_h.trail)
    ax.plot(t[:, 0], t[:, 1], color='tab:gray', lw=4, alpha=0.4, label='запись (человек)')
    r = np.array(res['trail'])
    ax.plot(r[:, 0], r[:, 1], color='tab:orange', lw=1.2, label='повтор (робот)')
    ax.add_patch(Polygon(S.rect_corners(*START), closed=True, fill=False, color='black'))
    ax.set_aspect('equal')
    ax.set_xlim(-0.1, 2.5)
    ax.set_ylim(-0.1, 4.9)
    ax.legend(loc='upper center', fontsize=8)
    ax.set_title(f"касаний {res['coll']}, время {res['time']:.0f} с", fontsize=10)
    fig.savefig(path, dpi=90, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    SEED = int(sys.argv[sys.argv.index('--seed') + 1]) if '--seed' in sys.argv else 1
    rng = np.random.default_rng(SEED)
    print('ЗАПИСЬ:')
    teach, h = teach_run(rng, jitter=0.01)
    worst, total_coll, total_block = 0.0, 0, 0
    N = int(sys.argv[sys.argv.index('-n') + 1]) if '-n' in sys.argv else 5
    for k in range(N):
        # Start offset: not backwards (the back is against the wall), up to 3 cm forward/sideways,
        # +-3 deg. Each attempt has its own RNG so a driver change doesn't change the offsets.
        rk = np.random.default_rng(1000 * SEED + k)
        off = (rk.uniform(0.0, 0.03), rk.uniform(-0.03, 0.03), math.radians(rk.uniform(-3, 3)))
        res = attempt(teach, rk, off, jitter=0.01, verbose=(k == 0))
        e_max = max(e[2] for e in res['errs'])
        e_ped = max(e[2] for e in res['errs'] if e[0] == 'pedestal')
        e_drop = max(e[2] for e in res['errs'] if e[0] == 'drop')
        worst_ped = max(globals().get('worst_ped', 0.0), e_ped)
        globals()['worst_ped'] = worst_ped
        worst = max(worst, e_max)
        total_coll += res['coll']
        total_block += res['blocked']
        print(
            f'ПОПЫТКА {k + 1}: старт сдвинут {off[0] * 100:+.1f} {off[1] * 100:+.1f} см'
            f' {math.degrees(off[2]):+.1f}° (ICP нашёл'
            f' {res["T"][0] * 100:+.1f} {res["T"][1] * 100:+.1f}'
            f' {math.degrees(res["T"][2]):+.1f}°)'
            f' | время {res["time"]:.0f} с, касаний {res["coll"]}, застрял {res["blocked"]},'
            f' пьедесталы до {e_ped * 100:.1f} см, сброс до {e_drop * 100:.1f} см'
        )
        if k == 0 and '--plot' in sys.argv:
            os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
            plot(h, res, os.path.join(HERE, 'out', 'teach.png'))
    print(
        f'ИТОГ ({N} попыток): касаний {total_coll}, застреваний {total_block}, подъезд к'
        f' пьедесталу хуже всего {globals().get("worst_ped", 0) * 100:.1f} см, всего'
        f' {worst * 100:.1f} см'
    )
