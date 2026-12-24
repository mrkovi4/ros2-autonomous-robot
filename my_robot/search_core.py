"""
Search and collect: find objects with the camera and bring them to the start (no ROS).

The coverage planner explores the unknown field, no recorded route is used. The camera on the
raised gripper looks forward; every detection is projected onto the floor and tracked on the
map. A candidate seen in enough frames (or close by) interrupts exploration: the robot plans to
a spot in front of it, drives straight up, grasps, carries it to a drop spot near the start and
resumes exploring. Seen and delivered objects are walls on the map, since the lidar can not see
them. The run ends when coverage is complete (back home) or at time_limit.
"""

import math

try:
    from my_robot.task_base import TaskBase
except ImportError:
    from task_base import TaskBase


class SearchCollect(TaskBase):
    defaults = {
        'targets': [],  # colors or classes to collect, [] = anything detected
        'min_area': 0.0015,  # fraction of the frame
        'max_dist': 1.6,  # m, farther detections are ignored
        'confirm': 2,  # frames a candidate must be seen in ...
        'near': 0.8,  # m ... unless it is this close
        'merge_dist': 0.20,  # m, detections closer than this are the same object
        'reach': 0.30,  # m, robot center to the point between the jaws
        'stand': 0.55,  # m from the object to where the final straight approach starts
        'object_radius': 0.06,  # m, a seen object on the map, so coverage doesn't run it over
        'retry_after': 60.0,  # s before trying a failed object again
        'tries': 2,
        'approach_speed': 0.10,  # m/s
        'approach_timeout': 25.0,  # s
        'grab_lift': 'down',  # lift command for grasping from the floor
        'grip_time': 0.8,  # s
        'drop_xy': [0.6, 0.0],  # first drop point in the start frame (forward, left), m
        'drop_step': 0.25,  # m, min spacing between dropped objects
        'drop_range': 1.1,  # m, object no farther than this from the start if possible
        'max_objects': 0,  # stop after this many, 0 = no limit
        'time_limit': 840.0,  # s, then go home
    }

    def __init__(self, cover_params=None, params=None):
        super().__init__(cover_params, params)
        self.candidates = []  # [{'xy', 'label', 'n', 'tries', 'next_t', 'mapped'}]
        self.done = []  # positions of delivered objects (map frame)
        self.delivered = []  # labels in delivery order

    # detections
    def _label(self, det):
        return det.get('label') or det.get('color') or ''

    def _wanted(self, det):
        targets = [str(t).strip().lower() for t in self.p['targets'] if str(t).strip()]
        label = self._label(det).lower()
        return label not in ('', 'unknown', 'none') and (not targets or label in targets)

    def _near(self, xy, points, dist):
        return any(math.hypot(xy[0] - q[0], xy[1] - q[1]) < dist for q in points)

    def _track(self):
        """Project new frames onto the map and update the candidate list."""
        frames, self.frames = self.frames, []
        for dets, pose in frames:
            for det in dets:
                if det.get('area', 1.0) < self.p['min_area'] or not self._wanted(det):
                    continue
                g = self.ground_point(det)
                if g is None or math.hypot(*g) > self.p['max_dist']:
                    continue
                xy = self.to_world(*g, pose=pose)
                if self._near(xy, self.done, 0.3):
                    continue
                for c in self.candidates:
                    if math.hypot(xy[0] - c['xy'][0], xy[1] - c['xy'][1]) < self.p['merge_dist']:
                        k = c['n']
                        c['xy'] = (
                            (c['xy'][0] * k + xy[0]) / (k + 1),
                            (c['xy'][1] * k + xy[1]) / (k + 1),
                        )
                        c['n'] += 1
                        break
                else:
                    self.candidates.append(
                        {'xy': xy, 'label': self._label(det), 'n': 1, 'tries': 0, 'next_t': 0.0}
                    )
        for c in self.candidates:
            # put seen objects on the map right away and replan, so coverage never runs them over
            if not c.get('mapped'):
                self.core.map.add_obstacle(*c['xy'], self.p['object_radius'])
                c['mapped'] = c['xy']
                self.core.last_plan = -1e9

    def _best(self):
        x, y, _ = self.pose

        def near(c):
            return math.hypot(c['xy'][0] - x, c['xy'][1] - y) < self.p['near']

        # close objects need no confirmation: the approach checks them anyway
        ok = [
            c
            for c in self.candidates
            if (c['n'] >= self.p['confirm'] or near(c))
            and c['tries'] < self.p['tries']
            and self.t >= c['next_t']
        ]
        if not ok:
            return None
        return min(ok, key=lambda c: math.hypot(c['xy'][0] - x, c['xy'][1] - y))

    # script
    def _script(self):
        p = self.p
        self.home = self.pose
        self.cmds += ['close', 'tilt forward']  # drive with closed jaws, camera looking ahead
        yield from self._lift('up')
        while True:
            if self.elapsed() > p['time_limit']:
                self.say('ВРЕМЯ ВЫШЛО — домой')
                break
            if p['max_objects'] and len(self.delivered) >= p['max_objects']:
                self.say(f'собрал {len(self.delivered)} — домой')
                break
            if self.core.state == 'DONE':
                break  # field covered and back home
            self._track()
            target = self._best() if self.core.state in ('SPIN', 'COVER') else None
            if target is None:
                yield self._drive_core()
                continue
            self.core.hold()
            if (yield from self._collect(target)):
                self.candidates.remove(target)
            else:
                target['tries'] += 1
                target['next_t'] = self.t + p['retry_after']
            self.frames = []
            self.core.resume()
        if self.core.state != 'DONE':
            yield from self._go_home()
        self.say(
            f'СБОР ЗАКОНЧЕН: отвёз {len(self.delivered)} {self.delivered}, {self.elapsed():.0f} с'
        )

    def _collect(self, target):
        p = self.p
        tx, ty = target['xy']
        self.say(f'вижу {target["label"]} в ({tx:.2f},{ty:.2f}) — еду брать')
        if not (yield from self._approach(target)):
            return False
        # grasp from the floor
        self.cmds += ['tilt down', 'open']
        yield from self._wait(p['grip_time'])
        if not (yield from self._lift(p['grab_lift'])):
            return False
        self.cmds.append('close')
        yield from self._wait(p['grip_time'])
        if target.get('mapped'):
            self.core.map.remove_obstacle(*target['mapped'], p['object_radius'] + 0.01)
        if not (yield from self._lift('up')):
            return False
        self.cmds.append('tilt forward')
        # deliver
        (dx, dy), obj = self._drop_point()
        if not (yield from self._goto(dx, dy, tol=0.08)):
            self.say('не доехал до точки сброса — кладу здесь')
        if obj is not None:
            yield from self._face(*obj)
        yield from self._lift(p['grab_lift'])
        self.cmds.append('open')
        yield from self._wait(p['grip_time'])
        placed = self.to_world(p['reach'], 0.0)
        yield from self._lift('up')
        self.cmds.append('close')
        yield from self._drive_by(-0.20)
        self.core.map.add_obstacle(placed[0], placed[1], p['object_radius'])
        self.done.append(placed)
        self.delivered.append(target['label'])
        self.say(f'ОТВЁЗ {target["label"]} ({len(self.delivered)}), {self.elapsed():.0f} с')
        return True

    def _drop_point(self):
        """
        Pick where to put the next object near the start: (robot spot, object spot).

        The robot faces away from the start when dropping. Candidates are free spots around drop_xy
        (start frame). The object must not cut off any part of the field or the way home (the lidar
        can not see it, so it becomes a wall on the map); objects within drop_range of the start
        come first, then the one with the most room around.
        """
        p = self.p
        fx, fy = p['drop_xy']
        step = p['drop_step']
        hx, hy = self.home[:2]
        cands = []
        grid = 0.15
        for i in range(-8, 9):
            for j in range(-8, 9):
                x, y = self.to_world(fx + i * grid, fy + j * grid, pose=self.home)
                d = math.hypot(x - hx, y - hy)
                if d < 0.5 or not self.free_spot(x, y):
                    continue
                obj = (x + p['reach'] * (x - hx) / d, y + p['reach'] * (y - hy) / d)
                room = self.clearance(*obj, rmax=0.8)
                if room < 0.2 or self._near(obj, self.done, step):
                    continue
                far = math.hypot(obj[0] - hx, obj[1] - hy) > p['drop_range']
                cands.append((not far, room - 0.3 * d, (x, y), obj))
        # in range first, then the most room; the reachability check only for the best few
        for _, _, spot, obj in sorted(cands, reverse=True)[:8]:
            if not self.blocks_passage(*obj, p['object_radius'], keep=[(hx, hy)]):
                return spot, obj
        self.say('нет хорошего места для сброса — кладу здесь')
        return self.pose[:2], None

    def _approach(self, target):
        """Plan to a spot in front of the object, then drive straight until it is in the jaws."""
        p = self.p
        ox, oy = target['xy']
        x, y = self.pose[:2]
        spots = []
        for k in range(12):
            a = k * math.pi / 6
            sx, sy = ox + p['stand'] * math.cos(a), oy + p['stand'] * math.sin(a)
            if self.free_spot(sx, sy):
                spots.append((math.hypot(sx - x, sy - y), sx, sy))
        if not spots:
            self.say('к предмету не подъехать: вокруг тесно')
            return False
        _, sx, sy = min(spots)
        if math.hypot(sx - x, sy - y) > 0.10 and not (yield from self._goto(sx, sy, tol=0.08)):
            self.say('к предмету не подъехать: не доехал до точки подъезда')
            return False
        yield from self._face(ox, oy)
        self.frames = []
        t_end = self.t + p['approach_timeout']
        while self.t < t_end:
            # refine the position with fresh detections close to it
            frames, self.frames = self.frames, []
            for dets, pose in frames:
                for det in dets:
                    g = self.ground_point(det) if self._wanted(det) else None
                    if g is None:
                        continue
                    xy = self.to_world(*g, pose=pose)
                    if math.hypot(xy[0] - target['xy'][0], xy[1] - target['xy'][1]) < 0.25:
                        target['xy'] = (
                            0.7 * target['xy'][0] + 0.3 * xy[0],
                            0.7 * target['xy'][1] + 0.3 * xy[1],
                        )
            f, left = self.to_robot(*target['xy'])
            err = math.atan2(left, f)
            gap = math.hypot(f, left) - p['reach']
            if gap < 0.015 and abs(err) < math.radians(6):
                yield 0.0, 0.0
                return True
            if abs(err) > math.radians(12) or gap < 0.015:
                yield 0.0, math.copysign(max(0.4, min(0.6, 1.5 * abs(err))), err)
                continue
            if self.blocked():
                self.say('к предмету не подъехать: препятствие')
                yield 0.0, 0.0
                return False
            v = max(0.04, min(p['approach_speed'], 0.8 * gap))
            yield v, max(-0.5, min(0.5, 1.5 * err))
        self.say('к предмету не подъехал за отведённое время')
        yield 0.0, 0.0
        return False

    def stats(self):
        s = self.core.stats()
        s['delivered'] = len(self.delivered)
        return s
