#!/usr/bin/env python3
"""
Simulation of mission_core on the sim_teach field (2.4 x 4.8 m, 4 pedestals), no ROS.

  1. Recording: a scripted "human" drives the route and marks 2 drop spots and 4 pedestals.
  2. Attempt: objects are placed on the pedestals; the robot looks with a simulated camera,
     takes the wanted ones to the zone and skips the rest. The lift and camera are simple models.
  Checked: the right objects delivered, no contact with walls, pedestals or placed objects.

  python3 sim_mission.py                                # 3 attempts, default scenario
  python3 sim_mission.py -n 5 --plot                    # + sim/out/mission.png
  python3 sim_mission.py --targets phone,x              # what to take
  python3 sim_mission.py --objects cup,phone,x,battery  # objects on pedestals 1..4
  python3 sim_mission.py --miss 0.08 --jaw 0.03         # marks off by 4-8 cm, jaws +-3 cm
  options: --no-align, --nocal, --cam-rot 90, --cam-fps 1.5 --cam-lag 0.6,
           --points, --mpoint, --marker N, --means-x
"""
import copy
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'my_robot'))
sys.path.insert(0, HERE)
import sim_cover as S  # noqa: E402
import sim_teach as T  # noqa: E402
from mission_core import Mission  # noqa: E402
from route import Route  # noqa: E402
from scan_match import compose, icp, inverse  # noqa: E402
from teach_core import TeachRecorder, scan_to_points  # noqa: E402

REACH = 0.30  # m, mark to pedestal center in sim_teach
LIFT_SPEED = 0.30  # fraction of travel per second
ZONE = (1.8, 0.0, 2.4, 0.6)


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def teach_run(rng, jitter):
    """Like sim_teach.teach_run, but with two drop marks: the far one first, then the near one."""
    rec = TeachRecorder()
    h = T.Human(T.START, rec, rng, jitter)
    a, r = T.lidar(T.START, rng, 0.003)
    rec.set_start_scan(scan_to_points(a, r, T.LASER_X))
    rec.add_pose(*h.est())
    x0 = T.START[0]
    h.go(x0, 0.62)
    h.face(-math.pi / 2)
    h.mark('drop')  # drop 1, object at y ~0.32
    # turn around and drive forward rather than a short reverse along the wall
    h.face(math.pi / 2)
    h.go(x0, 0.80)
    h.face(-math.pi / 2)
    h.mark('drop')  # drop 2, at y ~0.50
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
    h.go(2.08, 0.80)
    h.face(-math.pi / 2)
    print(f'   запись: {h.t:.0f} с, след {len(rec.path)} точек, касаний {h.coll}')
    return rec.to_dict(), h


class SimGripper:
    """Model of gripper.py with the same state string "<claw> <lift> h=<height>"."""

    def __init__(self):
        self.grip = 'open'
        self.h = None  # unknown after power-on
        self.h_true = 0.6
        self.target = None

    def cmd(self, c):
        w = c.split()
        if w[0] in ('open', 'close'):
            self.grip = 'open' if w[0] == 'open' else 'closed'
        elif w[0] == 'up':
            self.target = 1.0
        elif w[0] == 'down':
            self.target = 0.0
        elif w[0] == 'lift':
            self.target = float(w[1]) if self.h is not None else ('home', float(w[1]))

    def tick(self, dt):
        ls = None
        tgt = self.target
        if isinstance(tgt, tuple):  # height unknown: go down first
            tgt = 0.0
        if tgt is not None:
            d = tgt - self.h_true
            if abs(d) < 0.01:
                self.h_true = tgt
                if isinstance(self.target, tuple):
                    self.target = self.target[1]
                else:
                    self.target = None
            else:
                self.h_true += math.copysign(min(abs(d), LIFT_SPEED * dt), d)
                ls = (
                    'homing'
                    if isinstance(self.target, tuple)
                    else ('moving_up' if d > 0 else 'moving_down')
                )
        if self.h_true <= 0.0 or self.h_true >= 1.0 or self.h is not None:
            self.h = self.h_true
        if ls is None:
            ls = (
                'up'
                if self.h is not None and self.h >= 0.999
                else 'down' if self.h is not None and self.h <= 0.001 else 'middle'
            )
        return f'{self.grip} {ls} h={"?" if self.h is None else f"{self.h:.2f}"} p=+0.00'


JAW = float(sys.argv[sys.argv.index('--jaw') + 1]) if '--jaw' in sys.argv else 0.05


def rel(pose, obj_xy):
    """Object position relative to the point between the jaws: (forward, left), m."""
    x, y, yaw = pose
    dx, dy = obj_xy[0] - x, obj_xy[1] - y
    fx = dx * math.cos(yaw) + dy * math.sin(yaw)
    fy = -dx * math.sin(yaw) + dy * math.cos(yaw)
    return fx - REACH, fy


def in_jaws(pose, obj_xy):
    """Check whether the object is between the jaws (REACH +- JAW ahead, +- JAW sideways)."""
    f, side = rel(pose, obj_xy)
    return abs(f) < JAW and abs(side) < JAW


def cam_spot(pose, obj_xy, rng, rot_deg):
    """
    Model of the gripper camera: object offset from the centered position, or None out of frame.

    The frame covers ~20 cm sideways (x -1..1) and ~15 cm along; left -> smaller x, farther ->
    smaller y.
    """
    f, side = rel(pose, obj_xy)
    u, v = -side / 0.10, -f / 0.15
    r = math.radians(rot_deg)
    u, v = u * math.cos(r) - v * math.sin(r), u * math.sin(r) + v * math.cos(r)
    if abs(u) > 1.0 or abs(v) > 0.5:
        return None
    return u + rng.normal(0, 0.01), v + rng.normal(0, 0.01)


def attempt(teach, rng, offset, objects, targets, mprm, jitter=0.01, verbose=False, marker=None):
    true = list(compose(T.START, offset))
    a, r = T.lidar(true, rng)
    Tm, q = icp(np.array(teach['start_scan']), scan_to_points(a, r, T.LASER_X))
    route = Route(teach, start_offset=Tm, start_now=(0.0, 0.0, 0.0))
    S_a = tuple(true)

    def est():
        e = compose(inverse(S_a), true)
        return (
            e[0] + rng.normal(0, jitter),
            e[1] + rng.normal(0, jitter),
            e[2] + rng.normal(0, jitter * 0.5),
        )

    on_ped = {i: lb for i, lb in enumerate(objects) if lb}  # pedestal index -> object
    obj = {i: tuple(T.PEDESTALS[i]) for i in on_ped}  # object positions
    miss = float(arg('--miss', 0))
    if miss:  # marks shifted by +-miss sideways, +-miss/2 along, +-3 deg
        teach = copy.deepcopy(teach)
        for mk_ in teach['marks']:
            if mk_['kind'] != 'pedestal':
                continue
            x_, y_, th = mk_['pose'][:3]
            sd = rng.choice([-1, 1]) * rng.uniform(min(0.04, miss), miss)
            fw = rng.uniform(-miss / 2, miss / 4)
            mk_['pose'][0] = x_ + fw * math.cos(th) - sd * math.sin(th)
            mk_['pose'][1] = y_ + fw * math.sin(th) + sd * math.cos(th)
            mk_['pose'][2] = th + math.radians(rng.uniform(-3, 3))
    placed = []  # (x, y, object)
    holding = None
    grip = SimGripper()
    logs = []
    if '--no-align' in sys.argv:
        mprm = dict(mprm, align=False)
    m = Mission(
        route,
        params=dict(mprm, targets=targets, ped_reach=REACH),
        replay_params={'laser_x': T.LASER_X},
        log=(print if verbose else logs.append),
    )
    t, dt, coll, trail = 0.0, 0.05, 0, []
    where = {}  # mission phase -> contacts
    gstate = grip.tick(0.0)
    hist, cam_next = [], 0.0
    cam_fps, cam_lag = float(arg('--cam-fps', 1.5)), float(arg('--cam-lag', 0.6))
    spot_x = float(
        arg('--spot-x', 4)
    )  # frame rate multiplier in blob-only mode
    look_h = m._frac(m.p['look_height_m'])
    tilt = 'down'  # claw tilt, markers only in "forward"
    while t < 900:
        # camera: what is between the jaws (lift at look height +- 0.15)
        label, spot = 'none', 'none'
        hist.append((t, tuple(true)))
        while hist and hist[0][0] < t - 2.0:
            hist.pop(0)
        fast = getattr(m, 'spot_only', False)
        lag = cam_lag / spot_x if fast else cam_lag
        seen_pose = next(
            (pp for tt, pp in reversed(hist) if tt <= t - lag), hist[0][1]
        )  # the frame was taken earlier
        cam_now = not miss or t >= cam_next  # one frame per 1/fps
        if miss and cam_now:
            cam_next = t + 1.0 / (cam_fps * spot_x if fast else cam_fps)
        if grip.h is not None and abs(grip.h - look_h) < 0.15 and cam_now:
            for i, lb in on_ped.items():
                sp = cam_spot(seen_pose, obj[i], rng, float(arg('--cam-rot', 0))) if miss else None
                if in_jaws(true, obj[i]) or sp is not None:
                    label = 'unknown 0.42' if lb == 'x' else f'{lb} 0.9'
                    if rng.random() < 0.1:
                        label = 'unknown 0.35'  # sometimes unsure
                if sp is not None:
                    spot = f'{sp[0]:.4f} {sp[1]:.4f} 0.05'
        if '--nocal' in sys.argv:
            spot = 'nocal'
        if not m.camera or not cam_now:
            spot = None
        if (miss and not cam_now) or fast:
            label = None  # blob-only mode has no class
        a, r = T.lidar(true, rng)
        mk = [f'{marker} 4,17'] if (marker and m.camera and tilt == 'forward') else ['none']
        v, w, st = m.step(
            t, est(), (a, r), gstate, [label] if label else [], mk, [spot] if spot else []
        )
        for c in m.take_cmds():
            if c.startswith('tilt '):
                tilt = c.split()[1]
            if c == 'close' and holding is None and grip.h is not None and grip.h < 0.4:
                for i, lb in list(on_ped.items()):
                    if in_jaws(true, obj[i]):
                        holding = on_ped.pop(i)
            if c == 'open' and holding is not None:
                x, y, yaw = true
                placed.append((x + REACH * math.cos(yaw), y + REACH * math.sin(yaw), holding))
                holding = None
            grip.cmd(c)
        gstate = grip.tick(dt)
        if st != 'run':
            break
        x, y, yaw = true
        n_ = (x + v * math.cos(yaw) * dt, y + v * math.sin(yaw) * dt, yaw + w * dt)
        segs = [
            s for (px, py, _) in placed for s in S.box(px - 0.05, py - 0.05, px + 0.05, py + 0.05)
        ]
        hw, hp = T.hits(n_), bool(segs) and S.rect_hits(n_[0], n_[1], n_[2], segs)
        if hw or hp:
            coll += 1
            key = f'{m.phase} ({"стена/пьедестал" if hw else "привезённый предмет"})'
            where[key] = where.get(key, 0) + 1
        else:
            true[:] = n_
        trail.append(tuple(true))
        t += dt
    in_zone = [lb for (px, py, lb) in placed if ZONE[0] < px < ZONE[2] and ZONE[1] < py < ZONE[3]]
    home = math.hypot(true[0] - T.START[0], true[1] - T.START[1])
    return dict(
        state=m.state,
        time=t,
        coll=coll,
        where=where,
        placed=placed,
        in_zone=in_zone,
        trail=trail,
        summary=m.summary(),
        logs=logs,
        icp=Tm,
        targets=list(m.targets),
        home=home,
    )


def plot(h, res, path, objects):
    try:
        import matplotlib
    except ImportError:
        print('   (картинки не будет: нет matplotlib — pip install matplotlib)')
        return
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(5, 9))
    for (x1, y1), (x2, y2) in T.WALLS:
        ax.plot([x1, x2], [y1, y2], color='tab:blue', lw=3)
    for i, (cx, cy) in enumerate(T.PEDESTALS):
        ax.add_patch(Rectangle((cx - 0.05, cy - 0.05), 0.1, 0.1, color='black'))
        ax.text(
            cx,
            cy + 0.09,
            f'П{i + 1} {objects[i] if i < len(objects) else ""}',
            ha='center',
            fontsize=8,
        )
    ax.add_patch(
        Rectangle(ZONE[:2], ZONE[2] - ZONE[0], ZONE[3] - ZONE[1], fill=False, color='green', lw=2)
    )
    for px, py, lb in res['placed']:
        ax.add_patch(Rectangle((px - 0.05, py - 0.05), 0.1, 0.1, color='tab:red'))
        ax.text(px - 0.25, py, lb, fontsize=8, color='tab:red')
    tt = np.array(h.trail)
    ax.plot(tt[:, 0], tt[:, 1], color='tab:gray', lw=4, alpha=0.4, label='запись (человек)')
    rr = np.array(res['trail'])
    ax.plot(rr[:, 0], rr[:, 1], color='tab:orange', lw=1.2, label='миссия (робот)')
    ax.set_aspect('equal')
    ax.set_xlim(-0.1, 2.5)
    ax.set_ylim(-0.1, 4.9)
    ax.legend(loc='upper center', fontsize=8)
    ax.set_title(f"{res['state']}, касаний {res['coll']}, {res['time']:.0f} с", fontsize=10)
    fig.savefig(path, dpi=90, bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    rng = np.random.default_rng(int(arg('--seed', 1)))
    objects = arg('--objects', 'cup,phone,x,battery').split(',')
    targets = [x for x in arg('--targets', 'phone,x').split(',') if x]
    # all matching objects
    want = sorted(o for o in objects if o and (not targets or o in targets))
    print('ЗАПИСЬ:')
    teach, h = teach_run(rng, jitter=0.01)
    if (
        '--mpoint-ped' in sys.argv
    ):  # marker point at pedestal mark N
        pm = next(
            m
            for m in teach['marks']
            if m['kind'] == 'pedestal' and m['id'] == int(arg('--mpoint-ped', 3))
        )
        teach['marks'].append(
            {
                'kind': 'marker',
                'id': 1,
                'pose': list(pm['pose']),
                'path_index': pm['path_index'],
                'label': None,
            }
        )
        print(f'+ точка маркера 1 у пьедестала {pm["id"]}')
    if '--mpoint' in sys.argv:  # marker point a third along the recorded path
        i = len(teach['path']) // 3
        teach['marks'].append(
            {
                'kind': 'marker',
                'id': 1,
                'pose': list(teach['path'][i][:3]),
                'path_index': i,
                'label': None,
            }
        )
        print(f'+ точка маркера 1 в ({teach["path"][i][0]:.2f}, {teach["path"][i][1]:.2f})')
    N = int(arg('-n', 3))
    bad = 0
    for k in range(N):
        while (
            True
        ):  # start offset, but not into the wall behind
            off = (
                rng.uniform(0.0, 0.03),
                rng.uniform(-0.03, 0.03),
                math.radians(rng.uniform(-3, 3)),
            )
            if not T.hits(compose(T.START, off)):
                break
        mprm = {}
        if '--points' in sys.argv:  # points only
            mprm = {
                'points_only': True,
                'order': [int(x) for x in arg('--order', '3,1,4,2').split(',')],
            }
        if '--marker' in sys.argv:  # marker at the start: number -> targets
            mprm.update(marker_start=True, marker_targets=['1:cup', '2:battery,x', '3:'])
        if '--means-x' in sys.argv:  # marker point -> nearest pedestal is X
            mprm.update(marker_means_x=True, marker_targets=[])
        res = attempt(
            teach,
            rng,
            off,
            objects,
            targets,
            mprm,
            verbose=(k == 0 and '-v' in sys.argv),
            marker=arg('--marker', None),
        )
        if '--points' in sys.argv:
            done = [ln for ln in res['logs'] if 'ТОЧКА' in ln and 'пройдена' in ln]
            ok = (
                res['state'] == 'done'
                and res['coll'] == 0
                and len(done) == len(mprm['order'])
                and res['home'] < 0.10
            )
            bad += not ok
            print(
                f'ПОПЫТКА {k + 1}: {"OK " if ok else "ПЛОХО"} {res["state"]}, {res["time"]:.0f} с,'
                f' касаний {res["coll"]}, точки {[ln.split()[1] for ln in done]}, финиш в'
                f' {res["home"]:.2f} м от старта'
            )
            if not ok:
                for line in res['logs'][-8:]:
                    print('     ', line)
            continue
        if '--marker' in sys.argv:
            want = sorted(o for o in objects if o and (not res['targets'] or o in res['targets']))
        got = sorted(res['in_zone'])
        ok = res['state'] == 'done' and res['coll'] == 0 and got == want
        bad += not ok
        print(
            f'ПОПЫТКА {k + 1}: {"OK " if ok else "ПЛОХО"} {res["state"]}, {res["time"]:.0f} с, '
            f'касаний {res["coll"]}, в зоне {got} (надо {want}) | {res["summary"]}'
        )
        if res['where']:
            print('      касания:', res['where'])
        if not ok and '-v' not in sys.argv:
            for line in res['logs']:
                print('     ', line)
        if k == 0 and '--plot' in sys.argv:
            os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
            plot(h, res, os.path.join(HERE, 'out', 'mission.png'), objects)
    print(f'ИТОГ: {N - bad} из {N} попыток без ошибок')
