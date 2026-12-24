#!/usr/bin/env python3
"""
Locate the object in the gripper camera frame for final alignment before grasping.

Route replay leaves the robot a few cm off, and the long gripper turns that into a miss. The
camera is mounted on the gripper, so the jaws are always at the same place in the frame: we
remember where the object is when the jaws are centered on it and steer until it is there again.

The object is the largest saturated blob (pedestals and floor are white). Our own colored parts
are removed with a mask taken from an empty frame.

Calibration on the camera page (lift at look height, jaws open):
  1) empty pedestal -> "Empty": everything colored is our own parts (align_ignore.png)
  2) object placed so the jaws close around it -> "Object here = centered" (align.json)

Output: (dx, dy, area), current minus reference position in frame units (x -1..1, y 0..1).
Published on /vision/spot as "dx dy area", "none" or "nocal".
"""
import json
import os

import cv2
import numpy as np


class Spot:
    def __init__(self, folder='~/vision_data', s_min=70, v_min=50, min_area=0.004, log=print):
        self.dir = os.path.expanduser(folder)
        self.s_min, self.v_min, self.min_area = s_min, v_min, min_area
        self.log = log
        self.ref = None  # (x, y, area) when the jaws are centered on the object
        self.ignore = None  # own parts, 255 = ignore
        self.last = None  # last blob (x, y, area)
        self.box = None  # its bounding box in the processed frame
        self.load()

    @property
    def _json(self):
        return os.path.join(self.dir, 'align.json')

    @property
    def _png(self):
        return os.path.join(self.dir, 'align_ignore.png')

    def load(self):
        try:
            if os.path.isfile(self._json):
                with open(self._json) as f:
                    self.ref = tuple(json.load(f)['ref'])
            if os.path.isfile(self._png):
                self.ignore = cv2.imread(self._png, cv2.IMREAD_GRAYSCALE)
        except Exception as e:  # broken file = not calibrated
            self.log(f'доводка по камере: калибровка не читается ({e}) — откалибруй заново')
            self.ref, self.ignore = None, None

    def mask(self, hsv, use_ignore=True):
        m = ((hsv[..., 1] > self.s_min) & (hsv[..., 2] > self.v_min)).astype(np.uint8) * 255
        if use_ignore and self.ignore is not None:
            ig = (
                self.ignore
                if self.ignore.shape == m.shape
                else cv2.resize(
                    self.ignore, (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST
                )
            )
            m[ig > 0] = 0
        return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    def find(self, hsv):
        """Largest colored blob -> (x -1..1, y 0..1, area) or None."""
        m = self.mask(hsv)
        H, W = m.shape[:2]
        n, _, st, cen = cv2.connectedComponentsWithStats(m)
        self.last, self.box = None, None
        if n <= 1:
            return None
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        a = st[i, cv2.CC_STAT_AREA] / float(W * H)
        if a < self.min_area:
            return None
        cx, cy = cen[i]
        self.last = (round(cx / W * 2 - 1, 4), round(cy / H, 4), round(a, 4))
        self.box = tuple(int(v) for v in st[i, :4])
        return self.last

    def error(self):
        """Return current minus reference position: (dx, dy, area), or none / nocal."""
        if self.ref is None:
            return 'nocal'
        if self.last is None:
            return 'none'
        return (
            round(self.last[0] - self.ref[0], 4),
            round(self.last[1] - self.ref[1], 4),
            self.last[2],
        )

    def msg(self):
        e = self.error()
        return e if isinstance(e, str) else f'{e[0]:.4f} {e[1]:.4f} {e[2]:.4f}'

    def save_empty(self, hsv):
        """Save everything colored in an empty frame as our own parts (dilated by 7 px)."""
        m = self.mask(hsv, use_ignore=False)
        m = cv2.dilate(m, np.ones((15, 15), np.uint8))
        os.makedirs(self.dir, exist_ok=True)
        cv2.imwrite(self._png, m)
        self.ignore = m
        share = float((m > 0).mean())
        self.log(f'доводка по камере: свои детали запомнены ({share * 100:.0f}% кадра не смотрю)')
        return share

    def save_ref(self, hsv):
        s = self.find(hsv)
        if s is None:
            raise ValueError(
                'не вижу цветной предмет (белый/чёрный не подойдёт; или он в «своих деталях»)'
            )
        os.makedirs(self.dir, exist_ok=True)
        with open(self._json, 'w') as f:
            json.dump({'ref': list(s)}, f)
        self.ref = s
        self.log(
            f'доводка по камере: «ровно» = x {s[0]:+.2f}, y {s[1]:.2f} (площадь {s[2] * 100:.1f}%)'
        )
        return s

    def reset(self):
        for p in (self._json, self._png):
            if os.path.isfile(p):
                os.remove(p)
        self.ref, self.ignore = None, None

    def draw(self, img):
        """Draw the reference cross and the current blob box for the camera page."""
        H, W = img.shape[:2]
        if self.ref is not None:
            x, y = int((self.ref[0] + 1) / 2 * W), int(self.ref[1] * H)
            cv2.drawMarker(img, (x, y), (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
        if self.box is not None:
            bx, by, bw, bh = self.box
            cv2.rectangle(img, (bx, by), (bx + bw, by + bh), (255, 0, 255), 2)
            if self.last is not None:
                cv2.circle(
                    img,
                    (int((self.last[0] + 1) / 2 * W), int(self.last[1] * H)),
                    4,
                    (255, 0, 255),
                    -1,
                )

    def state(self):
        e = self.error()
        return {
            'ref': self.ref,
            'ignore': self.ignore is not None,
            'now': self.last,
            'err': None if isinstance(e, str) else e[:2],
            'msg': e if isinstance(e, str) else '',
        }
