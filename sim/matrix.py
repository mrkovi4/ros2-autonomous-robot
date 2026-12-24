#!/usr/bin/env python3
"""
Coverage regression: every maze x (rear mask, odometry drift, seed).

Run before and after changes to cover_core.py and compare the output.

  python3 matrix.py              # full matrix (~15 min on 2 cores)
  python3 matrix.py --quick      # 3 variants
  python3 matrix.py --ext 0.10   # gripper sticks out 10 cm

Expected per line: DONE, coll=0, home ~0.08. --drift has no SLAM, so it is worse than the robot.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FULL = [(0, 0, 1), (1, 0, 1), (0, 1, 1), (0, 1, 2), (1, 1, 2), (1, 1, 3)]  # (mask, drift, seed)
QUICK = [(0, 0, 1), (1, 0, 1), (1, 1, 2)]


def one(job):
    ext, mask, drift, seed, name = job
    import sim_cover as S

    S.DIFF_FRONT_EXT = ext
    S.REAR_MASK = (100.0, 0.45) if mask else None
    r = S.run(name, drift=bool(drift), seed=seed, plot=False)
    return (
        f"mask={mask} drift={drift} seed={seed} {name:13s} {r['state']} {r['zones']} "
        f"t={r['time']} coll={r['collisions']} rev_max={r.get('rev_max')} home={r['home_err']}"
    )


def main():
    import sim_cover as S

    ext = float(sys.argv[sys.argv.index('--ext') + 1]) if '--ext' in sys.argv else 0.0
    cfgs = QUICK if '--quick' in sys.argv else FULL
    jobs = [(ext, m, d, s, n) for (m, d, s) in cfgs for n in S.MAZES]
    bad = 0
    with ProcessPoolExecutor() as ex:
        for line in ex.map(one, jobs):
            ok = ' DONE ' in line and 'coll=0 ' in line
            bad += not ok
            print(('   ' if ok else '!! ') + line, flush=True)
    print(f'ИТОГ: {len(jobs) - bad}/{len(jobs)} без проблем (ext={ext})')


if __name__ == '__main__':
    main()
