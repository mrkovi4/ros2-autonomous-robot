"""
Marker tour: map the ArUco markers on the walls, then visit them in order (no ROS).

The coverage planner explores the unknown field, no recorded route is used. Every sighting is
turned into a map point: the camera gives the bearing, the lidar the range to the wall along
that ray; the median of the sightings is kept. Markers not found during exploration are looked
for by turning 360 deg at points across the field. Then the robot drives to a stand-off point in
front of each marker in `order`, faces it for a moment and finally goes home.

Markers are identified by their bound number (vision.py, "Marker N: remember") or by the code.
"""

import math

try:
    from my_robot.task_base import TaskBase
except ImportError:
    from task_base import TaskBase


class MarkerTour(TaskBase):
    defaults = {
        'order': [],  # marker ids to visit, [] = all found, in increasing order
        'standoff': 0.45,  # m from the marker to the robot center
        'max_range': 2.5,  # m, farther sightings are ignored
        'min_sightings': 2,
        'point_wait': 2.0,  # s in front of each marker
        'stop_when_found': True,  # stop exploring once all markers in `order` are found
        'look_spacing': 0.9,  # m between look-around points
        'time_limit': 840.0,  # s for the whole run
    }

    def __init__(self, cover_params=None, params=None):
        super().__init__(cover_params, params)
        self.found = {}  # id -> {'xy': median, 'pts': sightings, 'from': robot positions, 'n'}
        self.visited = []

    def _key(self, m):
        return str(m['num']) if m.get('num') is not None else f'code{m["code"]}'

    def _track(self):
        frames, self.marker_frames = self.marker_frames, []
        for sightings, pose, scan in frames:
            for m in sightings:
                hit = self.camera_ray_hit(self.marker_bearing(m), scan)
                if hit is None or math.hypot(*hit) > self.p['max_range']:
                    continue
                xy = self.to_world(*hit, pose=pose)
                key = self._key(m)
                f = self.found.setdefault(key, {'pts': [], 'from': [], 'n': 0})
                f['pts'].append(xy)
                f['from'].append(pose[:2])
                f['n'] += 1
                # median is robust to the odd sighting with a wrong lidar range
                f['xy'] = tuple(sorted(q[i] for q in f['pts'])[len(f['pts']) // 2] for i in (0, 1))
                if f['n'] == self.p['min_sightings']:
                    self.say(f'МАРКЕР {key} на карте: ({f["xy"][0]:.2f}, {f["xy"][1]:.2f})')

    def _ready(self):
        return {k for k, f in self.found.items() if f['n'] >= self.p['min_sightings']}

    def _order(self):
        ready = self._ready()
        if self.p['order']:
            return [str(k) for k in self.p['order']]
        return sorted(ready, key=lambda k: (not k.isdigit(), int(k) if k.isdigit() else 0, k))

    def _script(self):
        p = self.p
        self.cmds += ['close', 'tilt forward']
        yield from self._lift('up')
        # explore and map markers
        while self.core.state != 'DONE' and self.elapsed() < p['time_limit']:
            self._track()
            want = [str(k) for k in p['order']]
            if p['stop_when_found'] and want and set(want) <= self._ready():
                self.say(f'все маркеры {want} найдены — объезд')
                break
            yield self._drive_core()
        missing = [str(k) for k in p['order'] if str(k) not in self._ready()]
        if missing and self.elapsed() < p['time_limit']:
            yield from self._look_around(missing)
        self.say(f'маркеры на карте: {sorted(self._ready())}')
        # visit them in order
        for key in self._order():
            if self.elapsed() > p['time_limit']:
                self.say('ВРЕМЯ ВЫШЛО — домой')
                break
            f = self.found.get(key)
            if f is None or f['n'] < p['min_sightings']:
                self.say(f'маркер {key} не найден — пропускаю')
                continue
            mx, my = f['xy']
            fx = sum(q[0] for q in f['from']) / len(f['from'])
            fy = sum(q[1] for q in f['from']) / len(f['from'])
            ux, uy = fx - mx, fy - my
            norm = math.hypot(ux, uy) or 1.0
            gx, gy = mx + p['standoff'] * ux / norm, my + p['standoff'] * uy / norm
            ok = yield from self._goto(gx, gy, tol=0.10)
            yield from self._face(mx, my)
            yield from self._wait(p['point_wait'])
            self.visited.append(key)
            dist = math.hypot(mx - self.pose[0], my - self.pose[1])
            self.say(
                f'МАРКЕР {key}: '
                + ('приехал' if ok else 'ближе не подъехать')
                + f', до него {dist:.2f} м'
            )
        yield from self._go_home()
        self.say(f'ОБЪЕЗД ЗАКОНЧЕН: {self.visited}, {self.elapsed():.0f} с')

    def _look_around(self, missing):
        """Visit points ~1 m apart and turn 360 deg at each: the camera only looks forward."""
        p = self.p
        self.say(f'не найдены маркеры {missing} — осматриваюсь по полю')
        m = self.core.map
        pts = [m.world(i, j) for i, j in self.core.targets_cache.values()]
        spots = []
        for q in pts:
            if all(math.hypot(q[0] - r[0], q[1] - r[1]) > p['look_spacing'] for r in spots):
                spots.append(q)
        while spots and self.elapsed() < p['time_limit']:
            x, y = self.pose[:2]
            q = min(spots, key=lambda r: math.hypot(r[0] - x, r[1] - y))
            spots.remove(q)
            if (yield from self._goto(q[0], q[1], tol=0.12, timeout=40.0)):
                yield from self._spin()
            self._track()
            if all(str(k) in self._ready() for k in missing):
                self.say('все маркеры найдены')
                return

    def stats(self):
        s = self.core.stats()
        s['markers'] = sorted(self._ready())
        s['tour'] = list(self.visited)
        return s
