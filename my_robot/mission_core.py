#!/usr/bin/env python3
"""
Mission executor: pick the wanted objects from the pedestals and bring them to the drop zone.

Pure Python, driven by sim/sim_mission.py in simulation and by the thin mission.py node on the
robot. Uses the route recorded in teach.yaml during the test run.

Sequence:
  0. Lift up (home to the bottom switch first if the height is unknown). No lift, no driving.
  1. For each pedestal (recorded order or `order`): drive to the mark, open the jaws, lower to
     look height, vote over camera frames for look_time s. Wanted object (in targets): lower to
     grab height, close, lift, drive to the next free drop mark, release. Otherwise move on.
  2. Stop after all pedestals or when return_time is reached; time_limit is a hard stop.

targets are object classes, not counts: every matching object is taken. 'x' is the unknown
class (camera says "unknown"); an empty list takes everything.
There is one drop mark per object, the first one is the farthest. Placed objects are below the
lidar beam, so they are treated as obstacles like the pedestals.

step(t, pose, scan, grip_state, labels, markers, spots) -> (v, w, state),
state is 'run', 'done', 'failed' or 'timeout'. Gripper commands are fetched with take_cmds().
"""
import math
from collections import Counter

try:
    from my_robot.geom import wrap
    from my_robot.replay import ReplayDriver
    from my_robot.route import pedestal_points
except ImportError:
    from geom import wrap
    from replay import ReplayDriver
    from route import pedestal_points

DEFAULTS = {
    'targets': [],  # classes to take, [] = everything
    'order': [],  # pedestal ids in order, [] = as recorded
    'return_time': 780.0,  # s from start: don't start new pedestals after this
    'time_limit': 870.0,  # s from start: hard stop
    # m, lift travel between the limit switches
    'lift_travel_m': 0.20,
    'grab_height_m': 0.024,  # m above the bottom switch
    'look_height_m': 0.10,  # m; at grab height the camera can't see the object
    'drop_height_m': 0.024,  # m
    'look_settle': 0.5,  # s for the camera to settle after lowering
    'look_time': 4.0,  # s of voting (the camera gives 1-2 fps under SLAM)
    'min_votes': 2,  # fewer frames with an object = nothing seen
    'min_share': 0.6,  # min share of the winning class
    'grip_time': 0.8,  # s
    'lift_timeout': 10.0,  # s
    'lift_tries': 2,  # attempts per lift move
    'lift_tol': 0.06,  # fraction of travel
    'ped_reach': 0.29,  # m, robot center to pedestal center at the grasp pose
    'go_tries': 3,  # stuck -> back off, steer away, retry
    'unstick_back': 0.08,  # m
    'unstick_turn_deg': 10.0,  # deg
    'unstick_speed': 0.05,  # m/s
    'go_timeout': 120.0,  # s per leg
    'settle_tol': 0.01,  # m, final along-track error at a mark
    'settle_max': 0.15,  # m, larger errors are not corrected
    'settle_speed': 0.05,  # m/s
    # m, stand further forward (+) / back (-) than the recorded pedestal mark
    'grab_offset_m': 0.0,
    'drop_offset_m': 0.0,  # m, same for drop marks
    'home_at_end': False,
    # Marker points (LOGO in the recording): drive there, tilt the camera forward and look.
    # They are visited before the pedestals; without them marker_start looks at the start.
    'marker_start': False,  # look at a marker at the start if there are no marker points
    # optional: marker number -> classes to take, e.g. ['1:cube', '2:cylinder,pepper', '3:']
    'marker_targets': [],
    # a marker seen at a point marks the nearest pedestal as X
    'marker_means_x': False,
    'marker_time': 4.0,  # s
    'marker_lift_m': -1.0,  # m, lift height for the marker look (-1 = keep)
    # points_only: just visit the recorded points in `order` and return to start
    'points_only': False,
    'point_wait': 1.0,  # s at each point
    # Camera alignment before grasping: the jaw-centered object position is calibrated on the
    # camera page; the robot turns/drives until the object is there again.
    'align': True,
    'align_tol': 0.05,  # frame units, considered centered
    'align_ok': 0.10,  # off-center but still graspable; worse -> re-approach
    'align_tries': 5,  # correction steps
    'align_look': 2.5,  # s per measurement (~1.5 fps under SLAM)
    # s after moving before frames are used (frames arrive ~0.6 s after capture)
    'align_settle': 1.0,
    'align_probe_deg': 5.0,  # probe turn to learn how the object moves in the frame
    'align_probe_m': -0.04,  # m, probe move (backwards, away from the pedestal)
    'align_max_deg': 15.0,  # total turn limit
    'align_max_m': 0.08,  # m, total reverse limit
    # m, total forward limit (the pedestal ahead is invisible to the lidar)
    'align_max_fwd': 0.05,
    # camera says "x": align on the color blob and look again
    'align_recheck_x': True,
    # re-approach attempts when alignment fails
    'reapproach': 1,
    # m to back off before re-approaching
    'reapproach_m': 0.25,
    'close_empty': True,  # drive empty with closed jaws: open jaws reach into the lidar beam
}


def norm_label(text):
    """'phone 0.93' -> 'phone', 'unknown 0.4' -> 'x', '' / 'none' / 'empty' -> None."""
    w = (text or '').strip().lower().split()
    if not w or w[0] in (
        'none',
        'nothing',
        'empty',
        '_background',
        'background',
    ):  # empty is the "nothing here" class
        return None
    return 'x' if w[0] == 'unknown' else w[0]


def parse_grip(state):
    """'open middle h=0.40 p=+0.00' -> (jaws, lift, height or None)."""
    if not state:
        return None, None, None
    w = state.split()
    h = None
    for x in w:
        if x.startswith('h='):
            try:
                h = float(x[2:])
            except ValueError:
                h = None
    return (w[0] if w else None), (w[1] if len(w) > 1 else None), h


class Mission:
    def __init__(self, route, params=None, replay_params=None, log=print):
        self.p = dict(DEFAULTS)
        if params:
            self.p.update(params)
        self.rp = dict(replay_params or {})
        self.route = route
        self.log = log
        self.targets = [str(x).strip().lower() for x in self.p['targets'] if str(x).strip()]
        peds = [m['id'] for m in route.marks if m['kind'] == 'pedestal']
        self.peds = [int(n) for n in self.p['order']] if self.p['order'] else peds
        self.drops = [m['id'] for m in route.marks if m['kind'] == 'drop']
        self.mpts = sorted(
            m['id'] for m in route.marks if m['kind'] == 'marker'
        )  # marker points (LOGO in the recording)
        self.x_peds = set()  # pedestals marked as X by a marker
        self.t = 0.0
        self.t0 = None
        self.pose = None
        self.scan = None
        self.grip = None
        self.labels = []  # (t, label) camera history
        self.markers = []  # (t, marker number or '?')
        self.spots = []  # (t, (dx, dy) / 'none' / 'nocal')
        self.J = None  # object motion in frame per rad of turn and per m of travel, from the probe
        self.align_warned = False
        self.cmds = []
        self.camera = False  # camera runs only while looking (VMX can't afford it all the time)
        self.spot_only = False  # blob-only camera mode during alignment
        self.state = 'run'
        self.phase = 'старт'
        self.delivered = []  # (pedestal, label, drop mark)
        self.skipped = []  # (pedestal, reason)
        self.placed = []  # drop marks already used
        self.placed_at = []  # robot poses where objects were released
        self._gen = self._script()

    # public API
    def step(self, t, pose, scan, grip_state=None, labels=(), markers=(), spots=()):
        self.t = t
        if self.t0 is None:
            self.t0 = t
        self.pose, self.scan = pose, scan
        if grip_state is not None:
            self.grip = grip_state
        for lb in labels:
            self.labels.append((t, norm_label(lb)))
        if self.labels and t - self.labels[0][0] > 10.0:
            self.labels = [x for x in self.labels if t - x[0] <= 10.0]
        for mk in markers:  # "1 4,17" / "? 4,17" / "none"
            w = (mk or '').split()
            if w and w[0] != 'none':
                self.markers.append((t, w[0]))
        if self.markers and t - self.markers[0][0] > 15.0:
            self.markers = [x for x in self.markers if t - x[0] <= 15.0]
        for sp in spots:  # "dx dy area" / "none" / "nocal"
            w = (sp or '').split()
            if len(w) >= 2:
                try:
                    self.spots.append((t, (float(w[0]), float(w[1]))))
                except ValueError:
                    pass
            elif w:
                self.spots.append((t, w[0]))
        if self.spots and t - self.spots[0][0] > 10.0:
            self.spots = [x for x in self.spots if t - x[0] <= 10.0]
        if self.state != 'run':
            return 0.0, 0.0, self.state
        if t - self.t0 > self.p['time_limit']:
            self.state = 'timeout'
            self.log(f'ВРЕМЯ ВЫШЛО ({self.p["time_limit"]:.0f} с) — стоп')
            return 0.0, 0.0, self.state
        try:
            v, w = next(self._gen)
        except StopIteration:
            if self.state == 'run':
                self.state = 'done'
            v, w = 0.0, 0.0
        return v, w, self.state

    def take_cmds(self):
        c, self.cmds = self.cmds, []
        return c

    def elapsed(self):
        return 0.0 if self.t0 is None else self.t - self.t0

    def summary(self):
        d = ', '.join(f'П{n}:{lb}->сброс {k}' for n, lb, k in self.delivered) or 'ничего'
        s = ', '.join(f'П{n}:{why}' for n, why in self.skipped) or 'нет'
        return f'отвёз: {d}; пропущено: {s}; время {self.elapsed():.0f} с'

    # mission script
    def _script(self):
        p = self.p
        if p['points_only']:
            yield from self._points()
            return
        self.log(
            f'МИССИЯ: брать {self.targets or "ВСЁ подряд"}; пьедесталы {self.peds}; '
            f'метки сброса {self.drops}'
        )
        if not self.peds:
            self.log('в записи нет пьедесталов — нечего делать')
            self.state = 'failed'
            return
        seen = sorted(
            {
                str(m.get('label')).lower()
                for m in self.route.marks
                if m['kind'] == 'pedestal' and m.get('label')
            }
        )
        odd = [t for t in self.targets if t != 'x' and seen and t not in seen]
        if odd:  # names must match the camera classes exactly
            self.log(
                f'⚠ ПРОВЕРЬ ИМЕНА: {odd} камера в записи ни разу не называла; называла {seen}. '
                'В targets — точно как классы камеры'
            )
        if not self.drops:
            self.log('в записи нет метки СБРОСА (RT) — некуда везти')
            self.state = 'failed'
            return
        rec = [
            str(m.get('label')).lower()
            for m in self.route.marks
            if m['kind'] == 'pedestal' and m.get('label')
        ]
        n_want = sum(1 for lb in rec if not self.targets or lb in self.targets)
        if len(self.drops) < n_want:
            self.log(
                f'⚠ меток сброса {len(self.drops)}, а нужных предметов в записи {n_want}: '
                'лишние повезу на последнюю метку (может задеть уже лежащий!)'
            )
        # 0) lift up; unknown height -> go down first to find zero
        self.phase = 'захват вверх'
        if p['close_empty']:
            self.cmds.append('close')
        _, _, h = parse_grip(self.grip)
        if h is None:
            yield from self._lift_to(0.0)
        if not (yield from self._lift_to(1.0)):
            self.log(
                'захват НЕ поднялся — НЕ еду (опущенный цепляет стены). Смотри /gripper/state'
            )
            self.state = 'failed'
            return
        for k in self.mpts:  # marker points first
            self.phase = f'еду к точке маркера {k}'
            if (yield from self._go('marker', k)):
                yield from self._marker_look(k)
            else:
                self.log(f'точка маркера {k}: не доехал — дальше без маркера')
        if not self.mpts and p['marker_start']:
            yield from self._marker_look(None)

        for n in self.peds:
            if self.elapsed() > p['return_time']:
                self.log(
                    f'прошло {self.elapsed():.0f} с (> return_time) — новых пьедесталов не начинаю'
                )
                break
            for again in range(1 + max(0, int(p['reapproach']))):
                # 1) drive to the pedestal; `arrived` is reset on every approach
                self.phase = f'еду к пьедесталу {n}'
                arrived = yield from self._go('pedestal', n)
                if not arrived:
                    break
                # 2) look
                self.phase = f'смотрю пьедестал {n}'
                self.camera = True  # wakes up while the lift goes down
                self.cmds.append(
                    'tilt down'
                )  # camera at the jaws (no-op without a tilt servo)
                self.cmds.append('open')
                yield from self._wait(p['grip_time'])
                if not (yield from self._lift_to(self._frac(p['look_height_m']))):
                    self.log('подъём не встал на высоту осмотра — смотрю как есть')
                label, votes = yield from self._look()
                if n in self.x_peds and label != 'x':
                    self.log(
                        f'пьедестал {n}: камера говорит {label or "НИЧЕГО"}, но по МАРКЕРУ здесь X'
                        ' — считаю x'
                    )
                    label = 'x'
                take = self._wanted(label)
                res = None
                # "x" often means the robot stands off and the object is at the frame edge: align
                # on the
                # color blob and look again (+15-25 s, only for "x").
                if (
                    not take
                    and label == 'x'
                    and n not in self.x_peds
                    and p['align']
                    and p['align_recheck_x']
                ):
                    self.log(
                        f'пьедестал {n}: вижу x ({votes}) — может, стою криво: довожу и смотрю'
                        ' ещё раз'
                    )
                    res = yield from self._align_fast(n)
                    label, votes = yield from self._look()
                    take = self._wanted(label)
                self.log(
                    f'пьедестал {n}: вижу {label or "НИЧЕГО"} ({votes}) -> '
                    + ('БЕРУ' if take else 'не нужен')
                )
                if take and p['align']:
                    # already aligned after the re-check, one measurement
                    res = yield from self._align_fast(n)
                # Alignment failed badly: back off and approach again; replay errors are random, so
                # a second
                # approach is usually better.
                retry = res == 'bad' and (take or label == 'x') and again < int(p['reapproach'])
                if not retry or self.elapsed() > p['return_time']:
                    break
                self.log(
                    f'пьедестал {n}: стою сильно криво — отъезжаю на'
                    f' {p["reapproach_m"] * 100:.0f} см и подъезжаю заново ({again + 1} из'
                    f' {int(p["reapproach"])})'
                )
                self.camera = False
                if not (yield from self._lift_to(1.0)):
                    self.log('захват НЕ поднялся — стоп')
                    self.state = 'failed'
                    return
                self.cmds.append('close')  # keep the jaws out of the lidar beam
                yield from self._wait(p['grip_time'])
                yield from self._drive_by(-p['reapproach_m'], speed=0.08)
            if not arrived:
                self.skipped.append((n, 'не доехал'))
                continue
            self.camera = False
            if not take:
                self.skipped.append((n, label or 'пусто'))
                if not (yield from self._lift_to(1.0)):
                    self.log('захват НЕ поднялся — стоп')
                    self.state = 'failed'
                    return
                if p['close_empty']:
                    self.cmds.append('close')  # keep the jaws out of the lidar beam
                continue
            # 3) grasp
            self.phase = f'беру с пьедестала {n}'
            if abs(p['grab_height_m'] - p['look_height_m']) > 0.005:
                yield from self._lift_to(self._frac(p['grab_height_m']))
            self.cmds.append('close')
            yield from self._wait(p['grip_time'])
            if not (yield from self._lift_to(1.0)):
                self.log('захват с предметом НЕ поднялся — стоп')
                self.state = 'failed'
                return
            # 4) deliver
            k = self._next_drop()
            self.phase = f'везу {label} на сброс {k}'
            if not (yield from self._go('drop', k)):
                self.log(f'не довёз до сброса {k} — стою с предметом')
                self.state = 'failed'
                return
            yield from self._lift_to(self._frac(p['drop_height_m']))
            self.cmds.append('open')
            yield from self._wait(p['grip_time'])
            self.placed.append(k)
            if self.pose is not None:
                self.placed_at.append(tuple(self.pose))
            self.delivered.append((n, label, k))
            self.log(f'ОТВЁЗ {label} (пьедестал {n} -> сброс {k}), {self.elapsed():.0f} с')
            if not (yield from self._lift_to(1.0)):
                self.log('захват НЕ поднялся после сброса — стоп')
                self.state = 'failed'
                return
            if p['close_empty']:
                self.cmds.append('close')

        if p['home_at_end']:
            self.phase = 'домой'
            yield from self._go('home', None)
        self.phase = 'готово'
        self.log('МИССИЯ ЗАКОНЧЕНА: ' + self.summary())

    # marker look
    def _marker_table(self):
        """Parse marker_targets: ['1:cube', '3:'] -> {'1': ['cube'], '3': []}."""
        tab = {}
        for item in self.p['marker_targets']:
            k, _, v = str(item).partition(':')
            if k.strip():
                tab[k.strip()] = [x.strip().lower() for x in v.split(',') if x.strip()]
        return tab

    def _marker_look(self, k):
        """
        Tilt the camera forward, watch for markers for marker_time s, tilt back.

        k is the marker point id (None at the start). A bound marker number may override targets,
        and
        with marker_means_x the nearest pedestal is marked as X.
        """
        p = self.p
        where = f'точка маркера {k}' if k is not None else 'старт'
        self.phase = f'смотрю маркер ({where})'
        self.log(f'{where}: смотрю маркер (клешня вперёд)...')
        self.camera = True
        self.cmds.append('tilt forward')
        lifted = p['marker_lift_m'] >= 0.0
        if lifted:
            yield from self._lift_to(self._frac(p['marker_lift_m']))
        t1 = self.t + 1.0  # camera wake-up and servo travel
        yield from self._wait(1.0 + p['marker_time'])
        seen = [m for tt, m in self.markers if tt >= t1]
        self.camera = False
        self.cmds.append('tilt down')
        if lifted:
            yield from self._lift_to(1.0)
        nums = [m for m in seen if m != '?']
        num = Counter(nums).most_common(1)[0][0] if nums else None
        self.log(
            f'{where}: '
            + (
                f'МАРКЕР №{num}'
                if num
                else 'коды ArUco вижу (номер не привязан)' if seen else 'маркер не распознан'
            )
            + f' ({len(seen)} кадров) — осмотр сделан'
        )
        if seen and p['marker_means_x'] and k is not None:
            ped = self._nearest_pedestal(k)
            if ped is not None:
                self.x_peds.add(ped)
                self.log(f'по маркеру: на пьедестале {ped} (ближайший к точке маркера) — X')
        tab = self._marker_table()
        if num and tab:
            if num in tab:
                self.targets = tab[num]
                self.log(f'МАРКЕР №{num} -> брать {self.targets or "ВСЁ подряд"}')
            else:
                self.log(
                    f'маркер №{num} нет в marker_targets {sorted(tab)} — беру как в mission.yaml: '
                    f'{self.targets or "всё"}'
                )

    def _nearest_pedestal(self, k, within=None):
        """Nearest pedestal (by its center) to marker point k, or None if farther than `within`."""
        mk = next((m for m in self.route.marks if m['kind'] == 'marker' and m['id'] == k), None)
        peds = [m for m in self.route.marks if m['kind'] == 'pedestal']
        if mk is None or not peds:
            return None
        x, y = mk['pose'][:2]
        r = self.p['ped_reach']

        def dist(m):  # pedestal center is ped_reach ahead of its mark
            px, py, pyaw = m['pose']
            return math.hypot(px + r * math.cos(pyaw) - x, py + r * math.sin(pyaw) - y)

        best = min(peds, key=dist)
        return best['id'] if within is None or dist(best) <= within else None

    # points only
    def _points(self):
        p = self.p
        self.log(f'ТОЧКИ ПО ПОРЯДКУ: {self.peds} -> финиш (старт). Без камеры и захвата')
        if not self.peds:
            self.log('в записи нет точек (LT) — нечего делать')
            self.state = 'failed'
            return
        if self.grip is not None:  # keep the lift up if there is a gripper
            yield from self._lift_to(1.0)
        done = []
        for n in self.peds:
            if self.elapsed() > p['return_time']:
                self.log(f'прошло {self.elapsed():.0f} с (> return_time) — на финиш')
                break
            self.phase = f'еду в точку {n}'
            if not (yield from self._go('pedestal', n)):
                self.skipped.append((n, 'не доехал'))
                continue
            self.log(f'ТОЧКА {n} пройдена ({self.elapsed():.0f} с)')
            done.append(n)
            yield from self._wait(p['point_wait'])
        self.phase = 'финиш'
        ok = yield from self._go('home', None)
        self.log(
            f'ТОЧКИ: пройдены {done}, пропущены {[n for n, _ in self.skipped]}; '
            f'финиш {"✓" if ok else "НЕ доехал"}; {self.elapsed():.0f} с'
        )

    # helpers
    def _frac(self, height_m):
        return max(0.0, min(1.0, height_m / max(0.01, self.p['lift_travel_m'])))

    def _wanted(self, label):
        if label is None:
            return False
        if not self.targets:
            return True
        return label in self.targets

    def _next_drop(self):
        free = [d for d in self.drops if d not in self.placed]
        return free[0] if free else self.drops[-1]

    def _wait(self, sec):
        t_end = self.t + sec
        while self.t < t_end:
            yield 0.0, 0.0

    def _lift_to(self, h_goal):
        """Move the lift to h_goal (fraction of travel), retrying once with a stop in between."""
        for k in range(int(self.p['lift_tries'])):
            if k:
                self.log(f'подъём: пробую ещё раз ({k + 1} из {int(self.p["lift_tries"])})')
                self.cmds.append('stop')
                yield from self._wait(0.5)
            if (yield from self._lift_once(h_goal)):
                return True
        return False

    def _lift_once(self, h_goal):
        """Send one lift command and wait until it arrives. Returns False on timeout."""
        p = self.p
        cmd = 'up' if h_goal >= 0.999 else 'down' if h_goal <= 0.001 else f'lift {h_goal:.3f}'
        self.cmds.append(cmd)
        t_start = self.t
        while True:
            yield 0.0, 0.0
            if self.t - t_start < 0.3:  # state is still from before the command
                continue
            _, ls, h = parse_grip(self.grip)
            if h_goal >= 0.999 and (ls == 'up' or (h is not None and h >= 0.99)):
                return True
            if h_goal <= 0.001 and (ls == 'down' or (h is not None and h <= 0.01)):
                return True
            if (
                0.001 < h_goal < 0.999
                and h is not None
                and ls not in ('moving_up', 'moving_down', 'homing')
                and abs(h - h_goal) <= p['lift_tol']
            ):
                return True
            if self.t - t_start > p['lift_timeout']:
                self.log(
                    f'подъём: "{cmd}" не доехал за {p["lift_timeout"]:.0f} с (состояние:'
                    f' {self.grip})'
                )
                return False

    def _look(self):
        p = self.p
        t1 = self.t + p['look_settle']
        t2 = t1 + p['look_time']
        yield from self._wait(p['look_settle'] + p['look_time'])
        frames = [lb for (tt, lb) in self.labels if t1 <= tt <= t2]
        seen = [lb for lb in frames if lb is not None]
        if len(seen) < p['min_votes']:
            return None, f'кадров с предметом {len(seen)} из {len(frames)}'
        best, k = Counter(seen).most_common(1)[0]
        if k < p['min_share'] * len(seen):
            return None, f'не уверен: {dict(Counter(seen))}'
        return best, f'{k} из {len(frames)} кадров'

    # camera alignment
    def _measure(self):
        """Median object offset over align_look s after align_settle: (dx, dy), None or 'nocal'."""
        p = self.p
        t1 = self.t + p['align_settle']
        yield from self._wait(p['align_settle'] + p['align_look'])
        got = [s for tt, s in self.spots if tt >= t1]
        if any(s == 'nocal' for s in got):
            return 'nocal'
        xy = [s for s in got if isinstance(s, tuple)]
        if len(xy) < 2 or len(xy) * 2 < len(got):
            return None
        return (sorted(a for a, _ in xy)[len(xy) // 2], sorted(b for _, b in xy)[len(xy) // 2])

    def _pose_avg(self, sec=0.4):
        """Average pose over `sec` s while standing (the pose is noisy by 0.5-1 cm)."""
        xs = []
        t_end = self.t + sec
        while self.t < t_end:
            if self.pose is not None:
                xs.append(self.pose)
            yield 0.0, 0.0
        if not xs:
            return self.pose
        x0 = xs[0][2]
        return (
            sum(p[0] for p in xs) / len(xs),
            sum(p[1] for p in xs) / len(xs),
            x0 + sum(wrap(p[2] - x0) for p in xs) / len(xs),
        )

    def _turn_by(self, a):
        """Turn in place by `a` rad, slowly. Returns the actual turn."""
        if self.pose is None:
            return 0.0
        yaw0 = self.pose[2]
        goal = wrap(yaw0 + a)
        t0 = self.t
        t_end = self.t + 4.0
        while self.t < t_end and self.pose is not None:
            e = wrap(goal - self.pose[2])
            if abs(e) < math.radians(0.7):
                break
            # not moving yet: 0.15 rad/s is below the static friction, ramp up until it starts
            moved = abs(wrap(self.pose[2] - yaw0)) > math.radians(0.5)
            w_min = 0.15 if moved else min(0.5, 0.15 + 0.25 * (self.t - t0))
            yield 0.0, math.copysign(max(w_min, min(0.4, 1.5 * abs(e))), e)
        yield 0.0, 0.0
        return wrap(self.pose[2] - yaw0) if self.pose is not None else 0.0

    def _drive_by(self, d, speed=0.04):
        """Drive straight by `d` m, slowly. Returns the actual distance along the heading."""
        if self.pose is None:
            return 0.0
        x0, y0, yaw0 = self.pose
        c, s_ = math.cos(yaw0), math.sin(yaw0)
        t_end = self.t + 1.0 + abs(d) / (0.75 * speed)
        done = 0.0
        while self.t < t_end and self.pose is not None:
            done = (self.pose[0] - x0) * c + (self.pose[1] - y0) * s_
            if abs(d - done) < 0.004:
                break
            yield math.copysign(speed if abs(d - done) > 0.015 else 0.025, d - done), 0.0
        yield 0.0, 0.0
        return done

    def _align_fast(self, n):
        """Run _align with the camera in blob-only mode (much higher frame rate)."""
        self.spot_only = True
        try:
            res = yield from self._align(n)
        finally:
            self.spot_only = False
        yield from self._wait(0.5)  # let the classifier warm up before the next look
        return res

    def _align(self, n):
        """
        Camera alignment: turn and drive until the object is at the calibrated position.

        The first call probes with a small turn and a small move back to learn how the object moves
        in
        the frame; later calls reuse that Jacobian.
        Returns 'ok', 'bad' (too far off, re-approach) or None (nothing to measure).
        """
        p = self.p
        m = yield from self._measure()
        if m == 'nocal':
            if not self.align_warned:
                self.log(
                    'доводка по камере: НЕ откалибрована (страница камеры, блок «Доводка»)'
                    ' — беру как есть'
                )
                self.align_warned = True
            return None
        if m is None:
            self.log(f'доводка П{n}: цветного предмета в кадре не вижу — беру как есть')
            return None
        tot_a, tot_d = 0.0, 0.0
        lim_a, lim_b, lim_f = (
            math.radians(p['align_max_deg']),
            p['align_max_m'],
            p['align_max_fwd'],
        )
        for k in range(int(p['align_tries'])):
            err = math.hypot(*m)
            if err < p['align_tol']:
                self.log(
                    f'доводка П{n}: ровно (ошибка {err:.2f}, шагов {k}, поворот '
                    f'{math.degrees(tot_a):+.0f}°, проезд {tot_d * 100:+.1f} см)'
                )
                return 'ok'
            if self.J is None:  # probe
                q0 = yield from self._pose_avg()
                pa = yield from self._turn_by(math.radians(p['align_probe_deg']))
                m1 = yield from self._measure()
                q1 = yield from self._pose_avg()
                pd = yield from self._drive_by(p['align_probe_m'])
                m2 = yield from self._measure()
                q2 = yield from self._pose_avg()
                if q0 is None or q1 is None or q2 is None:
                    return None
                da = wrap(q1[2] - q0[2])
                dd = (q2[0] - q1[0]) * math.cos(q1[2]) + (q2[1] - q1[1]) * math.sin(q1[2])
                tot_a, tot_d = tot_a + da, tot_d + dd
                why = (
                    'после поворота предмета не вижу'
                    if not isinstance(m1, tuple)
                    else (
                        'после отъезда предмета не вижу'
                        if not isinstance(m2, tuple)
                        else (
                            f'повернулся всего на {math.degrees(da):+.1f}°'
                            if abs(da) < 0.02
                            else f'отъехал всего на {dd * 100:+.1f} см' if abs(dd) < 0.008 else ''
                        )
                    )
                )
                if why:
                    # Failed probe: go back to where we were, grasping from the probe pose hits the
                    # object.
                    yield from self._drive_by(-pd)  # undo by the distance actually travelled,
                    yield from self._turn_by(-pa)  # the pose jumps 1-3 cm between stops
                    self.log(f'доводка П{n}: проба не вышла ({why}) — вернулся, беру как есть')
                    return 'bad'
                jt = ((m1[0] - m[0]) / da, (m1[1] - m[1]) / da)
                jd = ((m2[0] - m1[0]) / dd, (m2[1] - m1[1]) / dd)
                det = jt[0] * jd[1] - jd[0] * jt[1]
                if (
                    abs(det) < 0.2 * math.hypot(*jt) * math.hypot(*jd)
                    or math.hypot(*jt) < 0.5
                    or math.hypot(*jd) < 1.0
                ):
                    self.log(
                        f'доводка П{n}: проба непонятная (поворот {jt[0]:+.1f},{jt[1]:+.1f}; '
                        f'проезд {jd[0]:+.1f},{jd[1]:+.1f}) — вернулся, беру как есть'
                    )
                    yield from self._drive_by(-pd)
                    yield from self._turn_by(-pa)
                    return 'bad'
                self.J = (jt, jd, det)
                self.log(
                    'доводка: проба — поворот 1°: предмет в кадре'
                    f' {jt[0] * 0.0175:+.3f},{jt[1] * 0.0175:+.3f}; 1 см:'
                    f' {jd[0] * 0.01:+.3f},{jd[1] * 0.01:+.3f}'
                )
                m = m2
                continue
            jt, jd, det = self.J
            # solve [jt jd] * [a, d] = -m
            a = (-m[0] * jd[1] + jd[0] * m[1]) / det
            d = (-jt[0] * m[1] + jt[1] * m[0]) / det
            a = max(-lim_a - tot_a, min(lim_a - tot_a, a))
            d = max(-lim_b - tot_d, min(lim_f - tot_d, d))
            if abs(a) < math.radians(0.7):
                a = 0.0
            if abs(d) < 0.006:  # the robot won't move for less
                d = 0.0
            if a == 0.0 and d == 0.0:
                self.log(
                    f'доводка П{n}: упёрся в предел ({math.degrees(tot_a):+.0f}°,'
                    f' {tot_d * 100:+.1f} см) — беру так'
                )
                return 'ok' if err < p['align_ok'] else 'bad'
            self.log(
                f'доводка П{n}: предмет {m[0]:+.2f},{m[1]:+.2f} -> поворот'
                f' {math.degrees(a):+.1f}°, проезд {d * 100:+.1f} см'
            )
            ra = (yield from self._turn_by(a)) if a else 0.0
            rd = (yield from self._drive_by(d)) if d else 0.0
            tot_a, tot_d = tot_a + ra, tot_d + rd
            m_new = yield from self._measure()
            if not isinstance(m_new, tuple):
                self.log(f'доводка П{n}: предмет пропал из кадра — беру так')
                return 'bad'
            if math.hypot(*m_new) > 1.3 * err:  # got worse: the probe was wrong (camera moved?)
                if rd:  # undo the step
                    yield from self._drive_by(-rd)
                if ra:
                    yield from self._turn_by(-ra)
                if err < p['align_ok']:  # 0.11 -> 0.18 can be frame noise at 1 fps
                    self.log(
                        f'доводка П{n}: шаг сделал хуже ({err:.2f} -> {math.hypot(*m_new):.2f}), '
                        'вернул — и так почти ровно, беру'
                    )
                    return 'ok'
                self.log(
                    f'доводка П{n}: стало хуже ({err:.2f} -> {math.hypot(*m_new):.2f}) — вернул'
                    ' шаг; проба заново в след. раз'
                )
                self.J = None
                return 'bad'
            m = m_new
        self.log(
            f'доводка П{n}: за {int(p["align_tries"])} шагов ошибка {math.hypot(*m):.2f} —'
            ' беру так'
        )
        return 'ok' if math.hypot(*m) < p['align_ok'] else 'bad'

    def _obstacles(self, kind, n):
        """Obstacles the lidar can't see: pedestals (except the target) and delivered objects."""
        p = self.p
        if p['points_only']:  # points are floor circles, not obstacles
            return []
        skip = n if kind == 'pedestal' else None
        if kind == 'marker':  # marker points are often next to a pedestal, don't block it
            skip = self._nearest_pedestal(n, within=p['ped_reach'] + 0.25)
        pts = pedestal_points(self.route.marks, reach=p['ped_reach'], skip=skip)
        # use the actual release poses, not the marks: the robot may stop short of a mark
        put = [{'kind': 'pedestal', 'id': -1, 'pose': pose} for pose in self.placed_at]
        pts += pedestal_points(put, reach=p['ped_reach'])
        return pts

    def _route(self, kind, n):
        if self.pose is None:
            return None
        if kind == 'home':
            r = self.route
            idx = r.plan(r.nearest(*self.pose), 0)
            return r.poses(idx) if idx else None
        return self.route.route_to_mark(self.pose, kind, n)

    def _go(self, kind, n):
        """Drive to a mark (or home). Returns True on arrival."""
        p = self.p
        name = {
            'pedestal': f'пьедестал {n}',
            'drop': f'сброс {n}',
            'marker': f'точка маркера {n}',
            'home': 'старт',
        }[kind]
        for attempt in range(p['go_tries']):
            while self.pose is None:  # no TF pose yet
                yield 0.0, 0.0
            poses = self._route(kind, n)
            if not poses:
                self.log(f'нет маршрута до "{name}" по записи — пропускаю')
                return False
            drv = ReplayDriver(poses, params=self.rp, obstacles=self._obstacles(kind, n))
            t_start = self.t
            st = 'run'
            while True:
                if self.pose is None:
                    yield 0.0, 0.0
                    continue
                v, w, st = drv.step(self.t, self.pose, self.scan)
                if st != 'run' or self.t - t_start > p['go_timeout']:
                    break
                yield v, w
            if st == 'done':
                if kind != 'home':
                    yield from self._settle(kind, n)
                return True
            why = drv.block_why or '; '.join(drv.log[-2:])
            self.log(
                f'{name}: {"застрял" if st == "blocked" else "слишком долго"} '
                f'(попытка {attempt + 1} из {p["go_tries"]}) — {why}'
            )
            yield from self._wait(0.5)
            if attempt + 1 < p['go_tries']:
                yield from self._unstick(drv.block_pt)
        return False

    def _settle(self, kind, n):
        """
        Correct the remaining along-track error at a mark.

        Replay stops within ~3 cm and the final turn can add a few more; almost all of it is along
        the
        heading, so drive straight forward or back.
        """
        p = self.p
        m = self.route.mark(kind, n)
        if m is None or self.pose is None:
            return
        tx, ty, tyaw = m['pose']
        off = (
            p['grab_offset_m']
            if kind == 'pedestal'
            else p['drop_offset_m'] if kind == 'drop' else 0.0
        )
        if p['points_only']:
            off = 0.0  # points: exactly the recorded pose
        tx, ty = tx + off * math.cos(tyaw), ty + off * math.sin(tyaw)
        t_end = self.t + 5.0
        ok = 0
        while self.t < t_end:
            x, y, yaw = self.pose
            e = (tx - x) * math.cos(yaw) + (ty - y) * math.sin(yaw)  # > 0: mark ahead
            if abs(e) > p['settle_max']:
                self.log(
                    f'доводка: до метки {e * 100:+.0f} см вдоль курса — слишком много, не трогаю'
                )
                break
            ok = ok + 1 if abs(e) < p['settle_tol'] else 0
            if ok >= 3:  # 3 ticks in tolerance (noisy pose)
                break
            v = (
                math.copysign(min(p['settle_speed'], max(0.025, 0.8 * abs(e))), e)
                if ok == 0
                else 0.0
            )
            yield v, 0.8 * wrap(tyaw - yaw)
        yield 0.0, 0.0

    def _unstick(self, bp):
        """
        Back off from an obstacle and steer away from it, then the route is planned again.

        bp = (x, y, dir) of the obstacle in the robot frame; dir +1 means blocked while driving
        forward.
        """
        p = self.p
        if self.pose is None:
            return
        sgn = bp[2] if bp else 1.0
        x0, y0, yaw0 = self.pose
        t_end = self.t + p['unstick_back'] / p['unstick_speed'] + 1.0
        while self.t < t_end and self.pose is not None:
            x, y, _ = self.pose
            if math.hypot(x - x0, y - y0) >= p['unstick_back']:
                break
            yield -sgn * p['unstick_speed'], 0.0
        yield 0.0, 0.0
        if bp is None or abs(bp[1]) < 1e-3:
            self.log(f'выбираюсь: отъехал {"назад" if sgn > 0 else "вперёд"}')
            return
        # obstacle on the right (y < 0) -> turn left, and vice versa; inverted when reversing
        turn = math.copysign(math.radians(p['unstick_turn_deg']), -bp[1] * sgn)
        yaw_goal = wrap(self.pose[2] + turn)
        t_end = self.t + 3.0
        while (
            self.t < t_end
            and self.pose is not None
            and abs(wrap(yaw_goal - self.pose[2])) > math.radians(2)
        ):
            yield 0.0, math.copysign(0.4, wrap(yaw_goal - self.pose[2]))
        yield 0.0, 0.0
        self.log(
            f'выбираюсь: отъехал {"назад" if sgn > 0 else "вперёд"} и подрулил '
            f'{"влево" if turn > 0 else "вправо"} на {abs(math.degrees(turn)):.0f}°'
        )
