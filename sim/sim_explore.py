#!/usr/bin/env python3
"""
Simulation of the autonomous tasks on the sim_cover mazes, no ROS.

  search   objects lie on the floor; the robot explores, finds them with the forward camera,
           picks them up and brings them to the drop zone near the start
  markers  ArUco markers hang on the walls; the robot explores, maps them and visits them in order

The forward camera is a pinhole model matching task_base.CAMERA, with field of view, range,
line of sight against walls and noise. Objects are below the lidar beam, so the lidar doesn't
see them; driving over one counts as a hit.

  python3 sim_explore.py search            # all mazes with objects
  python3 sim_explore.py markers big -v    # one maze with the task log
  python3 sim_explore.py search --seed 3 -n 3
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'my_robot'))
sys.path.insert(0, HERE)
import sim_cover as S  # noqa: E402
from sim_mission import SimGripper  # noqa: E402
from marker_core import MarkerTour  # noqa: E402
from search_core import SearchCollect  # noqa: E402
from task_base import CAMERA  # noqa: E402

REACH = SearchCollect.defaults['reach']

# per maze: floor objects (x, y, color) and wall markers (x, y, normal_x, normal_y, number)
SCENES = {
    'island': dict(
        objects=[(3.4, 0.4, 'red'), (2.0, 1.65, 'blue'), (3.5, 1.6, 'red')],
        markers=[(4.0, 1.0, -1, 0, 1), (2.0, 0.75, 0, -1, 2), (1.0, 2.0, 0, -1, 3)],
    ),
    'big': dict(
        objects=[(3.5, 0.5, 'red'), (3.2, 3.3, 'green'), (0.5, 3.5, 'red'), (2.0, 2.0, 'blue')],
        markers=[
            (4.0, 0.5, -1, 0, 1),
            (2.75, 1.6, 0, 1, 2),
            (0.0, 3.0, 1, 0, 3),
            (1.25, 4.0, 0, -1, 4),
        ],
    ),
    'dsk_corridor': dict(
        objects=[(3.8, 0.5, 'red'), (3.8, 1.9, 'green'), (0.5, 1.9, 'blue')],
        markers=[(4.4, 1.2, -1, 0, 1), (2.2, 0.9, 0, 1, 2), (0.0, 0.6, 1, 0, 3)],
    ),
}


def cover_params():
    """Return the robot and planner parameters used by sim_cover.run()."""
    turn_r = math.hypot(S.DIFF_HALF_L + S.DIFF_FRONT_EXT, S.DIFF_HALF_W)
    return dict(
        robot_radius=round(turn_r + 0.01, 3),
        laser_x=S.DIFF_LASER_X,
        laser_y=0.0,
        time_limit=600.0,
        narrow_radius=0.235,
        half_length=S.DIFF_HALF_L + S.DIFF_FRONT_EXT,
        half_width=S.DIFF_HALF_W,
        front_length=S.DIFF_HALF_L + S.DIFF_FRONT_EXT,
        rear_length=S.DIFF_REAR_L,
        visit_tol=0.15,
        hard_margin=0.04,
        cover_cell=0.30,
        edge_bonus=0.0,
    )


def camera_view(pose, walls, objects, markers, rng):
    """Forward camera: detections of floor objects and sightings of wall markers."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    cx, cy = x + CAMERA['cam_x'] * c, y + CAMERA['cam_x'] * s
    half_h = math.radians(CAMERA['cam_hfov_deg']) / 2
    pitch, vfov = math.radians(CAMERA['cam_pitch_deg']), math.radians(CAMERA['cam_vfov_deg'])

    def visible(px, py, max_d):
        dx, dy = px - cx, py - cy
        d = math.hypot(dx, dy)
        b = math.atan2(-dx * s + dy * c, dx * c + dy * s)
        if d > max_d or abs(b) > half_h:
            return None
        wall = S.ray_segments(cx, cy, np.array([math.atan2(dy, dx)]), walls, 8.0)[0]
        if wall < d - 0.03:
            return None
        return d, b

    dets = []
    for ox, oy, color, state in objects:
        if state != 'floor':
            continue
        v = visible(ox, oy, 2.0)
        if v is None:
            continue
        d, b = v
        bottom = 0.5 + (math.atan2(CAMERA['cam_height'], d) - pitch) / vfov
        if not 0.0 <= bottom <= 1.0:
            continue
        dets.append(
            {
                'color': color,
                'x': round(-b / half_h + rng.normal(0, 0.02), 3),
                'bottom': round(bottom + rng.normal(0, 0.01), 3),
                'area': round(0.002 / max(d, 0.2) ** 2, 4),
            }
        )
    sightings = []
    for mx, my, nx, ny, num in markers:
        v = visible(mx, my, 3.0)
        if v is None:
            continue
        d, b = v
        # facing the camera within 60 deg
        if ((cx - mx) * nx + (cy - my) * ny) / max(d, 1e-6) < math.cos(math.radians(60)):
            continue
        sightings.append(
            {'code': 10 + num, 'num': num, 'x': round(-b / half_h + rng.normal(0, 0.02), 3)}
        )
    return dets, sightings


def run(task, name, seed=1, verbose=False):
    rng = np.random.default_rng(seed)
    M, scene = S.MAZES[name], SCENES[name]
    walls = S.thick(M['walls'])
    x, y, yaw = M['start']
    start = M['start']
    objects = [[ox, oy, col, 'floor'] for ox, oy, col in scene['objects']]
    prm = cover_params()
    if task == 'search':
        core = SearchCollect(prm)
    else:
        core = MarkerTour(prm, {'order': [m[4] for m in scene['markers']]})
    grip = SimGripper()
    tilt = 'down'
    dt, t, k = 0.05, 0.0, 0
    angs = np.linspace(-math.pi, math.pi, 400, endpoint=False)
    core.start(t, (x, y, yaw))
    coll, hits, touching, carried = 0, 0, set(), None
    while t < 900 and core.state != 'DONE':
        scan = None
        if k % 2 == 0:
            lx, ly = x + S.DIFF_LASER_X * math.cos(yaw), y + S.DIFF_LASER_X * math.sin(yaw)
            r = S.ray_segments(lx, ly, angs + yaw, walls, 8.0) + rng.normal(0, 0.01, angs.shape)
            scan = (angs.copy(), r)
        core.plan_step(t, (x, y, yaw), scan, (x, y, yaw))
        core.grip_state = grip.tick(dt)
        if k % 4 == 0 and grip.h_true > 0.9 and tilt == 'forward':  # 5 fps, camera looks ahead
            dets, sights = camera_view((x, y, yaw), walls, objects, scene['markers'], rng)
            core.feed_objects(dets)
            core.feed_markers(sights)
        vx, _, wz = core.follow_step(t, (x, y, yaw))
        for m in core.log:
            if verbose:
                print(f'[{t:6.1f}] {m}')
        core.log.clear()
        for cmd in core.take_cmds():
            grip.cmd(cmd)
            w = cmd.split()
            if w[0] == 'tilt':
                tilt = w[1]
            jaw = (x + REACH * math.cos(yaw), y + REACH * math.sin(yaw))
            if w[0] == 'close' and carried is None and grip.h_true < 0.1:
                for o in objects:
                    if o[3] == 'floor' and math.hypot(o[0] - jaw[0], o[1] - jaw[1]) < 0.06:
                        o[3], carried = 'carried', o
                        break
            if w[0] == 'open' and carried is not None and grip.h_true < 0.2:
                carried[0], carried[1], carried[3], carried = jaw[0], jaw[1], 'placed', None
        # motion
        c, s = math.cos(yaw), math.sin(yaw)
        nx, ny = x + vx * c * dt, y + vx * s * dt
        nyaw = math.atan2(math.sin(yaw + wz * dt), math.cos(yaw + wz * dt))
        if S.rect_hits(nx, ny, nyaw, walls):
            coll += 1
        else:
            x, y, yaw = nx, ny, nyaw
        # objects under the robot
        c, s = math.cos(yaw), math.sin(yaw)
        for i, o in enumerate(objects):
            if o[3] == 'carried':
                continue
            u, v = (o[0] - x) * c + (o[1] - y) * s, -(o[0] - x) * s + (o[1] - y) * c
            inside = -S.DIFF_REAR_L < u < S.DIFF_HALF_L and abs(v) < S.DIFF_HALF_W
            if inside and i not in touching:
                hits += 1
            touching.discard(i) if not inside else touching.add(i)
        t += dt
        k += 1
    home = math.hypot(x - start[0], y - start[1])
    res = dict(name=name, state=core.state, time=round(t, 1), coll=coll, home=round(home, 2))
    if task == 'search':
        zone = [
            o
            for o in objects
            if o[3] == 'placed' and math.hypot(o[0] - start[0], o[1] - start[1]) < 1.2
        ]
        res.update(delivered=f'{len(zone)}/{len(objects)}', object_hits=hits)
        res['ok'] = core.state == 'DONE' and coll == 0 and hits == 0 and len(zone) == len(objects)
    else:
        errs = {}
        for mx, my, _, _, num in scene['markers']:
            f = core.found.get(str(num))
            errs[num] = round(math.hypot(f['xy'][0] - mx, f['xy'][1] - my), 2) if f else None
        res.update(mapped=errs, visited=core.visited)
        want = [str(m[4]) for m in scene['markers']]
        res['ok'] = (
            core.state == 'DONE'
            and coll == 0
            and core.visited == want
            and all(e is not None and e < 0.15 for e in errs.values())
        )
    return res


if __name__ == '__main__':
    task = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ('search', 'markers') else 'search'
    names = [a for a in sys.argv[2:] if a in SCENES] or list(SCENES)
    seed = int(sys.argv[sys.argv.index('--seed') + 1]) if '--seed' in sys.argv else 1
    n = int(sys.argv[sys.argv.index('-n') + 1]) if '-n' in sys.argv else 1
    good = total = 0
    for name in names:
        for s in range(seed, seed + n):
            r = run(task, name, seed=s, verbose='-v' in sys.argv)
            total += 1
            good += r['ok']
            print(('   ' if r['ok'] else '!! ') + str(r), flush=True)
    print(f'ИТОГ: {good}/{total} без ошибок')
