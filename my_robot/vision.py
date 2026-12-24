#!/usr/bin/env python3
"""
Camera node: color blobs, taught objects (vision_learn), ArUco markers and a web UI.

Works with a plain USB webcam and OpenCV, no extra ROS packages.

Topics:
  /vision/objects  String (JSON)  all detections, largest first: color/label, x, y, bottom,
                                  area, w, h, shape, aspect (x -1..1, y 0..1 top to bottom)
  /vision/<name>   Point          largest blob of a color or class: x, y = bottom edge,
                                  z = area (0 = not visible)
  /vision/class    String         taught object in the jaws: "phone 0.93" / "none 0"
  /vision/marker   String         "1 4,17" (marker 1, codes 4 and 17), "? 4,17", "none"
  /vision/markers  String (JSON)  every visible code: code, num (bound number or null), x, w
  /vision/spot     String         alignment offset, see spot.py
  /vision/enable, /vision/spot_only (Bool) pause the camera / switch to blob-only mode

Colors and objects are tuned in the browser at http://<robot IP>:8080; /show is a fullscreen
view with a large label. Colors are stored in ~/colors.yaml.

Learn modes: frame ("what is in the roi", used by mission) and objects (blobs on a known
background). See DEFAULTS for all parameters.

  ros2 run my_robot vision --ros-args -p port:=8080
  python3 vision.py --no-ros --device 0
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import yaml

try:  # installed package or a plain file
    from my_robot import markers as mk
    from my_robot import vision_learn as vl
    from my_robot.spot import Spot
except ImportError:
    import markers as mk
    import vision_learn as vl
    from spot import Spot

# OpenCV HSV ranges (H 0..179). lo H > hi H wraps around zero (red: 170..179 and 0..8).
DEFAULT_COLORS = {
    'red': {'lo': [170, 120, 70], 'hi': [8, 255, 255]},
    'orange': {'lo': [9, 120, 100], 'hi': [22, 255, 255]},
    'yellow': {'lo': [23, 100, 100], 'hi': [35, 255, 255]},
    'green': {'lo': [40, 80, 50], 'hi': [85, 255, 255]},
    'blue': {'lo': [95, 120, 50], 'hi': [130, 255, 255]},
}
# box colors (BGR)
DRAW = {
    'red': (0, 0, 255),
    'orange': (0, 140, 255),
    'yellow': (0, 230, 255),
    'green': (0, 200, 0),
    'blue': (255, 80, 0),
}
BG = '_background'  # background "color" for learn=objects


# detector (no ROS)
def color_mask(hsv, lo, hi, clean=True):
    """Binary mask of pixels inside the HSV range."""
    lo = [int(v) for v in lo]
    hi = [int(v) for v in hi]
    if lo[0] <= hi[0]:
        m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
    else:  # wraps around zero (red)
        m = cv2.inRange(
            hsv, np.array([lo[0], lo[1], lo[2]], np.uint8), np.array([179, hi[1], hi[2]], np.uint8)
        )
        m |= cv2.inRange(
            hsv, np.array([0, lo[1], lo[2]], np.uint8), np.array([hi[0], hi[1], hi[2]], np.uint8)
        )
    if not clean:
        return m
    k = np.ones((5, 5), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)  # remove specks
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)  # fill holes (glare)
    return m


def classify(cnt, area, w, h):
    per = cv2.arcLength(cnt, True)
    circ = 4 * np.pi * area / (per * per) if per > 0 else 0  # 1 = perfect circle
    extent = area / float(w * h) if w * h > 0 else 0  # 1 = fills the bounding box
    aspect = h / float(w) if w > 0 else 0
    approx = cv2.approxPolyDP(cnt, 0.04 * per, True)
    if circ > 0.80 and 0.75 < aspect < 1.33:
        return 'circle'
    if len(approx) == 3:
        return 'triangle'
    if extent > 0.75:
        return 'rect'
    return 'other'


def roi_cut(m, roi):
    """Keep only the roi rectangle of the mask."""
    H, W = m.shape[:2]
    rx0, ry0, rx1, ry1 = int(roi[0] * W), int(roi[1] * H), int(roi[2] * W), int(roi[3] * H)
    if (rx0, ry0, rx1, ry1) != (0, 0, W, H):
        r = np.zeros_like(m)
        r[ry0:ry1, rx0:rx1] = 255
        m &= r
    return m


def blobs(m, name, min_area, W, H):
    """Mask blobs -> detections with coordinates in frame units."""
    out = []
    cnts = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
    for cnt in cnts:
        a = cv2.contourArea(cnt)
        if a < min_area * W * H:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        mo = cv2.moments(cnt)
        cx = mo['m10'] / mo['m00'] if mo['m00'] else x + w / 2
        cy = mo['m01'] / mo['m00'] if mo['m00'] else y + h / 2
        out.append(
            {
                'color': name,
                'x': round(cx / W * 2 - 1, 3),
                'y': round(cy / H, 3),
                'bottom': round((y + h) / H, 3),
                'area': round(a / (W * H), 4),
                'w': round(w / W, 3),
                'h': round(h / H, 3),
                'aspect': round(h / w, 2) if w else 0,
                'shape': classify(cnt, a, w, h),
                '_box': (x, y, w, h),
            }
        )
    return out


def detect(frame, colors, min_area=0.002, roi=(0, 0, 1, 1), only=None):
    """BGR frame -> (detections, hsv)."""
    H, W = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    objs = []
    for name, c in colors.items():
        if name.startswith('_') or (only and name not in only):
            continue
        objs += blobs(roi_cut(color_mask(hsv, c['lo'], c['hi']), roi), name, min_area, W, H)
    objs.sort(key=lambda o: -o['area'])
    return objs, hsv


def not_background(hsv, bg, roi):
    """Mask of everything that is not background."""
    m = cv2.bitwise_not(color_mask(hsv, bg['lo'], bg['hi'], clean=False))
    # remove noise, keep thin parts
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(
        m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)
    )  # join pieces of one object
    return roi_cut(m, roi)


def draw(frame, objs, roi):
    H, W = frame.shape[:2]
    out = frame.copy()
    cv2.line(out, (W // 2, 0), (W // 2, H), (200, 200, 200), 1)  # frame center
    if tuple(roi) != (0, 0, 1, 1):
        cv2.rectangle(
            out,
            (int(roi[0] * W), int(roi[1] * H)),
            (int(roi[2] * W), int(roi[3] * H)),
            (255, 255, 255),
            1,
        )
    for o in objs:
        x, y, w, h = o['_box']
        if o.get('label'):  # taught object: magenta box
            col = (255, 0, 255) if o['label'] != 'unknown' else (160, 160, 160)
            txt = f"{o['label']} {int(o['conf'] * 100)}%"
        else:
            col = DRAW.get(o['color'], (255, 0, 255))
            txt = f"{o['color']} {o['shape']} x={o['x']:+.2f}"
        cv2.rectangle(out, (x, y), (x + w, y + h), col, 2)
        cv2.putText(out, txt, (x + 2, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
    return out


# camera loop and web UI
class Vision:
    def __init__(self, cfg, log=print, on_result=None):
        self.cfg = cfg
        self.log = log
        self.on_result = on_result  # callback(objs, names), used by the ROS node
        self.lock = threading.Lock()
        self.colors = self.load_colors()
        only = [c.strip() for c in cfg['colors'].split(',') if c.strip()]
        self.only = only or None
        self.objs = []
        self.hsv = None
        self.jpeg = None
        self.new_frame = threading.Condition()
        self.view, self.sel = 'overlay', next(iter(self.colors))
        self.clients = 0
        self.fps = 0.0
        self.running = True
        # Paused: frames are only grabbed (not decoded) so the first frame after resume is fresh.
        # The classifier at 10 fps starved SLAM on the VMX; mission enables the camera when needed.
        self.paused = bool(cfg.get('start_paused', False))
        self._was_paused = None
        # Blob-only mode for alignment: skipping the classifier gives several times more frames.
        self.spot_only = False
        # fullscreen label, voted over the last frames so it doesn't flicker
        self.vote = deque(maxlen=int(cfg.get('banner_frames', 5)))
        self.last_img = None
        self.raw_shape = None  # full frame size, to scale ArUco corners
        self.mk = (
            mk.MarkerReader(cfg.get('markers_file', '~/markers.yaml'), log=self.log)
            if str(cfg.get('aruco', True)).lower() in ('true', '1')
            else None
        )
        self.aruco = []  # [(code, corners in the full frame)] from the last frame
        self.mvote = deque(maxlen=5)  # recent marker labels, '' = none
        self.marker = (None, [])  # (marker number or None, codes)
        # learning
        self.learn = cfg['learn'] if cfg['learn'] in ('frame', 'objects') else ''
        self.raw = None  # last full-size frame, crops are taken from it
        self.scale = 1.0  # raw size / processed size
        self.crops = []  # candidate boxes of the last frame
        self.feat_lock = threading.Lock()  # the network is not thread-safe
        self.learn_msg = ''
        self.learn_busy = False
        self.feats = vl.Features(cfg['model_file'], log=self.log)
        self.data = vl.Dataset(cfg['data_dir'])
        self.spot = Spot(
            cfg['data_dir'], log=self.log
        )  # object position for alignment, see spot.py
        self.clf = None
        if os.path.isfile(self.data.model_path):
            try:
                clf = vl.Classifier.load(self.data.model_path)
                if clf.feat == self.feats.name:
                    self.clf = clf
                    self.log(f'обучение: загружена модель, классы: {", ".join(clf.classes)}')
                    if self.stale():
                        self.learn_msg = self.stale()
                        self.log('обучение: !! ' + self.learn_msg)
                else:
                    self.learn_msg = (
                        f'модель обучена на {clf.feat}, а сейчас {self.feats.name} '
                        '— нажми «Обучить» заново'
                    )
                    self.log('обучение: ' + self.learn_msg)
            except Exception as e:
                self.log(f'обучение: model.npz не читается ({e}) — обучи заново')

    # colors
    def load_colors(self):
        p = os.path.expanduser(self.cfg['colors_file'])
        try:
            with open(p) as f:
                c = yaml.safe_load(f) or {}
            self.log(f'цвета из {p}: {", ".join(c)}')
            return c
        except FileNotFoundError:
            self.log(f'{p} нет — цвета по умолчанию (настрой в браузере и сохрани)')
            return {
                k: {'lo': list(v['lo']), 'hi': list(v['hi'])} for k, v in DEFAULT_COLORS.items()
            }

    def save_colors(self):
        p = os.path.expanduser(self.cfg['colors_file'])
        with self.lock:
            data = {
                k: {'lo': [int(x) for x in v['lo']], 'hi': [int(x) for x in v['hi']]}
                for k, v in self.colors.items()
            }
        with open(p, 'w') as f:
            yaml.safe_dump(data, f, default_flow_style=None, sort_keys=False)
        self.log(f'цвета сохранены в {p}')
        return p

    def pick(self, fx, fy):
        """Click on the image -> HSV range around that point."""
        with self.lock:
            hsv = self.hsv
        if hsv is None:
            return None
        H, W = hsv.shape[:2]
        x, y = int(fx * W), int(fy * H)
        patch = hsv[max(0, y - 4): y + 5, max(0, x - 4): x + 5].reshape(-1, 3)
        h, s, v = [int(c) for c in np.median(patch, axis=0)]
        if self.sel == BG:  # background: wide range around the point
            if s < 50:  # gray/white floor, hue doesn't matter
                lo, hi = [0, 0, max(0, v - 70)], [179, min(255, s + 45), min(255, v + 70)]
            else:
                lo = [(h - 12) % 180, max(0, s - 70), max(0, v - 80)]
                hi = [(h + 12) % 180, min(255, s + 70), min(255, v + 80)]
        else:
            lo = [(h - 10) % 180, max(40, s - 70), max(40, v - 80)]
            hi = [(h + 10) % 180, 255, 255]
        with self.lock:
            self.colors[self.sel] = {'lo': lo, 'hi': hi}
        self.log(f'{self.sel}: по клику HSV=({h},{s},{v}) -> lo={lo} hi={hi}')
        return {'hsv': [h, s, v], 'lo': lo, 'hi': hi}

    # camera
    def open_v4l2(self, d, need_color=True):
        """Open /dev/video<d> if it delivers frames (color frames if need_color), else None."""
        cap = cv2.VideoCapture(int(d), cv2.CAP_V4L2)
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg['width'])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg['height'])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always the latest frame
        for _ in range(5):  # the first frames can be empty
            ok, f = cap.read()
            if ok and f is not None and f.ndim == 3 and f.shape[2] == 3:
                # IR/depth streams come as gray in 3 channels; color means the channels differ
                if (
                    not need_color
                    or float(np.abs(f[:, :, 0].astype(np.int16) - f[:, :, 2]).mean()) > 2.0
                ):
                    return cap
            time.sleep(0.05)
        cap.release()  # opened, but not a color stream
        return None

    def open_camera(self):
        d = str(self.cfg['device'])
        if d.isdigit():
            cap = self.open_v4l2(d)
            if cap is None:
                # depth cameras often expose color on another node than video0, search for it
                for k in range(10):
                    if str(k) != d and os.path.exists(f'/dev/video{k}'):
                        cap = self.open_v4l2(k)
                        if cap is not None:
                            self.log(
                                f'камера {d} не даёт цветную картинку — нашёл её на /dev/video{k} '
                                f'(запомнить: device:={k})'
                            )
                            self.cfg['device'] = str(k)
                            d = str(k)
                            break
            if cap is None:  # no color stream anywhere, take any
                cap = self.open_v4l2(d, need_color=False)
            if cap is None:
                return None
            if self.cfg['v4l2_ctrl']:
                ctrls = [c.strip() for c in self.cfg['v4l2_ctrl'].split(',') if c.strip()]
                for c in ctrls:
                    r = subprocess.run(
                        ['v4l2-ctl', '-d', f'/dev/video{d}', '-c', c],
                        capture_output=True,
                        text=True,
                    )
                    if r.returncode != 0:
                        self.log(f'v4l2-ctl {c}: {r.stderr.strip()}')
            return cap
        if d.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            img = cv2.imread(os.path.expanduser(d))
            return ('image', img) if img is not None else None
        cap = cv2.VideoCapture(os.path.expanduser(d))  # video file
        return cap if cap.isOpened() else None

    def read(self, cap):
        if isinstance(cap, tuple):  # test image, repeated
            return True, cap[1].copy()
        ok, f = cap.read()
        if not ok and not str(self.cfg['device']).isdigit():
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # loop the video file
            ok, f = cap.read()
        return ok, f

    def loop(self):
        cap, fails, n, t_fps, t_log = None, 0, 0, time.time(), time.time()
        period = 1.0 / max(1.0, float(self.cfg['max_fps']))
        while self.running:
            t0 = time.time()
            if cap is None:
                cap = self.open_camera()
                if cap is None:
                    self.log(
                        f'камера {self.cfg["device"]} не открылась — повтор через 2 с '
                        '(ls /dev/video* ; занята другой программой?)'
                    )
                    time.sleep(2.0)
                    continue
                self.log(f'камера {self.cfg["device"]} открыта')
            if self.paused != self._was_paused:
                self._was_paused = self.paused
                self.log('камера: ПАУЗА (не считаю)' if self.paused else 'камера: работаю')
                self.vote.clear()
                self.mvote.clear()
                with self.lock:
                    self.aruco, self.marker = [], (None, [])
                if (
                    self.paused and self.last_img is not None
                ):  # show "pause" instead of a frozen frame
                    img = self.last_img.copy()
                    self.banner(img, 'PAUSE (camera off)', (160, 160, 160))
                    self.send_jpeg(img)
            if self.paused:
                if not isinstance(cap, tuple):
                    cap.grab()  # keep the buffer fresh without decoding
                time.sleep(0.1)
                continue
            ok, frame = self.read(cap)
            if not ok or frame is None:
                fails += 1
                if fails > 20:
                    self.log('камера перестала отдавать кадры — переоткрываю')
                    if not isinstance(cap, tuple):
                        cap.release()
                    cap, fails = None, 0
                time.sleep(0.05)
                continue
            fails = 0
            if self.cfg['flip']:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            raw = frame
            self.raw_shape = raw.shape
            pw = int(self.cfg['proc_width'])
            if frame.shape[1] != pw:
                frame = cv2.resize(frame, (pw, int(frame.shape[0] * pw / frame.shape[1])))
            with self.lock:
                colors = {k: dict(v) for k, v in self.colors.items()}
            # in learn mode colors are skipped unless requested explicitly (colors:=...)
            use = colors if (not self.learn or self.only) else {}
            objs, hsv = detect(frame, use, self.cfg['min_area'], self.cfg['roi'], self.only)
            if self.learn:
                self.spot.find(hsv)  # for mission alignment
            if self.learn and not self.spot_only:
                objs = self.recognize(raw, frame, hsv, colors) + objs
                top = next((o for o in objs if o.get('label')), None)
                self.vote.append((top['label'], top['conf']) if top else ('none', 0.0))
            if self.mk is not None and self.mk.ok and not self.spot_only:
                found = self.mk.detect(raw)
                ids = sorted(set(i for i, _ in found))
                with self.lock:
                    self.aruco = found
                    self.marker = (self.mk.identify(ids) if ids else None, ids)
                self.mvote.append(self.mk.label(ids))
            with self.lock:
                self.objs, self.hsv = objs, hsv
            if self.on_result:
                names = [c for c in (self.only or list(colors)) if not c.startswith('_')]
                if self.learn and self.clf is not None:
                    names += [c for c in self.clf.classes if c not in names]
                self.on_result(objs, names)
            if self.clients > 0:  # encode JPEG only if someone is watching
                self.make_jpeg(frame, objs, hsv, colors)
            n += 1
            now = time.time()
            if now - t_fps >= 2.0:
                self.fps, n, t_fps = n / (now - t_fps), 0, now
            if now - t_log >= 10.0:
                t_log = now
                seen = {}
                for o in objs:
                    k = o.get('label') or o['color']
                    seen[k] = seen.get(k, 0) + 1
                self.log(
                    f'{self.fps:.0f} к/с, вижу: '
                    + (', '.join(f'{k}×{v}' for k, v in seen.items()) or 'ничего')
                )
            time.sleep(max(0.0, period - (time.time() - t0)))
        if cap is not None and not isinstance(cap, tuple):
            cap.release()

    def make_jpeg(self, frame, objs, hsv, colors):
        if self.view == 'mask' and self.sel in colors:
            c = colors[self.sel]
            if self.sel == BG:  # for the background show what counts as objects
                m = not_background(hsv, c, self.cfg['roi'])
            else:
                m = color_mask(hsv, c['lo'], c['hi'])
            dim = (frame * 0.25).astype(np.uint8)
            img = np.where(m[..., None] > 0, frame, dim)
            cnt = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
            cv2.drawContours(img, cnt, -1, (255, 255, 255), 1)
            cv2.putText(
                img,
                'OBJECTS (not background)' if self.sel == BG else f'MASK {self.sel}',
                (5, 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )
        else:
            img = draw(frame, objs, self.cfg['roi'])
            cv2.putText(
                img,
                f'{self.fps:.0f} fps',
                (5, 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
            )
            self.draw_aruco(img, frame.shape[1])
            if self.learn:
                self.spot.draw(img)
            self.last_img = img.copy()
            mb = self.marker_banner()
            if mb:
                self.banner(img, mb, (0, 220, 255))  # marker label has priority (yellow)
            elif self.learn:
                self.banner(img)
        self.send_jpeg(img)

    def draw_aruco(self, img, width):
        """Draw ArUco code outlines, scaling corners from the full frame."""
        with self.lock:
            found = list(self.aruco)
        if not found:
            return
        k = width / float(self.raw_shape[1]) if self.raw_shape else 1.0
        for i, pts in found:
            p = np.array([[x * k, y * k] for x, y in pts], dtype=np.int32)
            cv2.polylines(img, [p], True, (0, 220, 255), 2)
            cv2.putText(
                img,
                str(i),
                tuple(int(v) for v in p[0]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 220, 255),
                1,
            )

    def marker_banner(self):
        seen = [m for m in self.mvote if m]
        if not seen or len(seen) * 2 < len(self.mvote):
            return ''
        return Counter(seen).most_common(1)[0][0]

    def send_jpeg(self, img):
        ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            with self.new_frame:
                self.jpeg = buf.tobytes()
                self.new_frame.notify_all()

    def banner_text(self):
        """Fullscreen label: winner of the last frames -> (text, BGR color) or None."""
        if self.clf is None:
            return 'NOT TRAINED', (0, 0, 255)
        if not self.vote:
            return None
        best, _ = Counter(lb for lb, _ in self.vote).most_common(1)[0]
        conf = [c for lb, c in self.vote if lb == best]
        conf = sum(conf) / len(conf)
        if best in ('none', 'empty', '_background', 'background', 'nothing'):
            return 'EMPTY', (200, 200, 200)
        if best == 'unknown':
            return 'UNKNOWN (X)', (0, 165, 255)
        return f'{best.upper()}  {int(round(conf * 100))}%', (0, 230, 0)

    def banner(self, img, text=None, col=None):
        """Draw a large centered label at the bottom of the frame."""
        if text is None:
            r = self.banner_text()
            if r is None:
                return
            text, col = r
        H, W = img.shape[:2]
        bh = max(24, int(H * 0.2))
        img[H - bh:] = (img[H - bh:] * 0.25).astype(img.dtype)
        font = cv2.FONT_HERSHEY_DUPLEX
        scale = bh / 34.0
        thick = max(1, int(round(scale * 1.6)))
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        if tw > W - 12:
            scale *= (W - 12) / tw
            thick = max(1, int(round(scale * 1.6)))
            (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        cv2.putText(
            img, text, ((W - tw) // 2, H - (bh - th) // 2), font, scale, col, thick, cv2.LINE_AA
        )

    # learning: recognition
    def regions(self, frame, hsv, colors):
        """Regions to classify: the roi in frame mode, non-background blobs in objects mode."""
        H, W = frame.shape[:2]
        roi = self.cfg['roi']
        if self.learn == 'frame':
            x0, y0 = int(roi[0] * W), int(roi[1] * H)
            w, h = int(roi[2] * W) - x0, int(roi[3] * H) - y0
            return [
                {
                    'color': '',
                    'x': round((x0 + w / 2) / W * 2 - 1, 3),
                    'y': round((y0 + h / 2) / H, 3),
                    'bottom': round((y0 + h) / H, 3),
                    'area': round(w * h / (W * H), 4),
                    'w': round(w / W, 3),
                    'h': round(h / H, 3),
                    'aspect': round(h / w, 2) if w else 0,
                    'shape': 'frame',
                    '_box': (x0, y0, w, h),
                }
            ]
        bg = colors.get(BG)
        if not bg:
            self.learn_msg = 'режим «предметы»: сначала настрой ФОН (кнопка «Фон» и клик по полу)'
            return []
        if self.learn_msg.startswith('режим «предметы»'):
            self.learn_msg = ''
        found = blobs(not_background(hsv, bg, roi), '', self.cfg['min_area'], W, H)
        found.sort(key=lambda o: -o['area'])
        return found[: int(self.cfg['learn_max'])]

    def crop(self, raw, box, pad=0.12):
        """Crop from the full frame using a box from the processed frame, with some padding."""
        x, y, w, h = [v * self.scale for v in box]
        px, py = w * pad, h * pad
        H, W = raw.shape[:2]
        x0, y0 = int(max(0, x - px)), int(max(0, y - py))
        x1, y1 = int(min(W, x + w + px)), int(min(H, y + h + py))
        return raw[y0:y1, x0:x1] if x1 - x0 > 4 and y1 - y0 > 4 else None

    def recognize(self, raw, frame, hsv, colors):
        self.scale = raw.shape[1] / float(frame.shape[1])
        regs = self.regions(frame, hsv, colors)
        with self.lock:
            self.raw, self.crops = raw, [r['_box'] for r in regs]
        if self.clf is None:
            return []
        out = []
        for r in regs:
            c = self.crop(raw, r['_box'])
            if c is None:
                continue
            with self.feat_lock:
                v = self.feats(c)
            label, conf = self.clf.predict(v)
            sim, thr = self.clf.similarity(v, label)
            slack = float(self.cfg['novelty'])
            if conf < float(self.cfg['min_conf']):
                label = 'unknown'
            elif sim is not None and 0 <= slack < 1 and sim < thr - slack:
                label = 'unknown'  # not similar to any example: floor, empty table, X
            r['label'] = label
            r['conf'] = round(conf, 2)
            if sim is not None:
                r['sim'] = round(sim - thr, 3)  # < 0 = not similar
            r['color'] = ''
            out.append(r)
        return out

    # learning: capture and training
    def snap(self, cls, n):
        def run():
            ok = 0
            for i in range(n):
                with self.lock:
                    raw, boxes = self.raw, list(self.crops)
                if raw is None or not boxes:
                    self.learn_msg = (
                        'не вижу предмет: настрой фон / положи предмет в кадр'
                        if self.learn == 'objects'
                        else 'нет кадра'
                    )
                    break
                c = self.crop(raw, boxes[0])  # largest region / roi
                if c is not None:
                    self.data.add(cls, c)
                    ok += 1
                    self.learn_msg = f'{cls}: снято {ok}/{n} — поворачивай предмет!'
                time.sleep(0.2 if n > 1 else 0)
            self.learn_busy = False
            self.log(f'обучение: {cls} +{ok} примеров (всего {len(self.data.files(cls))})')

        self.learn_busy = True
        threading.Thread(target=run, daemon=True).start()

    def train(self):
        def run():
            try:
                self.learn_msg = 'обучаю...'
                clf, rep = vl.train(self.data, self.feats, log=self.log, lock=self.feat_lock)
                self.clf = clf
                self.learn_msg = rep['msg']
            except Exception as e:
                self.learn_msg = f'ошибка обучения: {e}'
                self.log(self.learn_msg)
            self.learn_busy = False

        self.learn_busy = True
        threading.Thread(target=run, daemon=True).start()

    def stale(self):
        """Warning text if the model doesn't match the captured examples."""
        if self.clf is None:
            return ''
        if self.clf.Xn is not None and self.clf.thr_v < 2:
            return 'МОДЕЛЬ УСТАРЕЛА — нажми «Обучить» (новый порог «unknown»; ~10 с)'
        have = [c for c, n in self.data.counts().items() if n]
        new = [c for c in have if c not in self.clf.classes]
        gone = [c for c in self.clf.classes if c not in have]
        if not new and not gone:
            return ''
        return (
            'МОДЕЛЬ УСТАРЕЛА — нажми «Обучить»: '
            + (f'не знает {", ".join(new)}' if new else '')
            + ('; ' if new and gone else '')
            + (f'примеров уже нет: {", ".join(gone)}' if gone else '')
        )

    def marker_state(self):
        if self.mk is None or not self.mk.ok:
            return {'on': False, 'map': {}, 'ids': [], 'label': ''}
        with self.lock:
            ids = list(self.marker[1])
        return {
            'on': True,
            'map': {str(k): sorted(v) for k, v in sorted(self.mk.map.items())},
            'ids': ids,
            'label': self.mk.label(ids),
        }

    def learn_state(self):
        return {
            'mode': self.learn,
            'feat': self.feats.name,
            'counts': self.data.counts(),
            'model': self.clf.classes if self.clf else [],
            'msg': self.learn_msg,
            'stale': self.stale(),
            'busy': self.learn_busy,
        }

    # web server
    def serve(self):
        port = int(self.cfg['port'])
        if port <= 0:
            return
        vis = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, code, body, ctype='application/json'):
                b = body if isinstance(body, bytes) else body.encode()
                self.send_response(code)
                self.send_header('Content-Type', ctype)
                self.send_header('Content-Length', str(len(b)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                u = urlparse(self.path)
                q = {k: v[0] for k, v in parse_qs(u.query).items()}
                try:
                    if u.path == '/':
                        return self.send(200, PAGE, 'text/html; charset=utf-8')
                    if u.path == '/show':  # fullscreen view
                        return self.send(200, SHOW_PAGE, 'text/html; charset=utf-8')
                    if u.path == '/stream':
                        return self.stream()
                    if u.path == '/api/state':
                        with vis.lock:
                            objs = [{k: v for k, v in o.items() if k != '_box'} for o in vis.objs]
                            st = {
                                'colors': vis.colors,
                                'sel': vis.sel,
                                'view': vis.view,
                                'fps': round(vis.fps, 1),
                                'objects': objs[:12],
                            }
                        st['learn'] = vis.learn_state()
                        st['markers'] = vis.marker_state()
                        st['align'] = vis.spot.state()
                        return self.send(200, json.dumps(st))
                    if u.path == '/api/view':
                        vis.view = q.get('mode', vis.view)
                        if q.get('color') in vis.colors:
                            vis.sel = q['color']
                        return self.send(200, '{}')
                    if u.path == '/api/set':
                        name = q['color']
                        lo = [int(v) for v in q['lo'].split(',')]
                        hi = [int(v) for v in q['hi'].split(',')]
                        with vis.lock:
                            vis.colors[name] = {'lo': lo, 'hi': hi}
                        return self.send(200, '{}')
                    if u.path == '/api/learn':
                        m = q.get('mode', '')
                        vis.learn = m if m in ('frame', 'objects') else ''
                        vis.learn_msg = ''
                        return self.send(200, '{}')
                    if u.path == '/api/snap':
                        cls = q['cls'].strip().lower()
                        if not re.fullmatch(r'[a-z][a-z0-9_]{0,30}', cls):
                            raise ValueError('имя класса — латиницей: phone, battery, empty')
                        if not vis.learn:
                            raise ValueError('сначала выбери режим обучения')
                        if vis.learn_busy:
                            raise ValueError('подожди, ещё занято')
                        vis.snap(cls, max(1, min(50, int(q.get('n', 1)))))
                        return self.send(200, '{}')
                    if u.path == '/api/undo':
                        vis.data.undo(q['cls'])
                        return self.send(200, '{}')
                    if u.path == '/api/ldel':
                        vis.data.delete_class(q['cls'])
                        return self.send(200, '{}')
                    if u.path == '/api/train':
                        if vis.learn_busy:
                            raise ValueError('подожди, ещё занято')
                        vis.train()
                        return self.send(200, '{}')
                    if u.path == '/api/add':
                        name = q['name'].strip().lower()
                        with vis.lock:
                            vis.colors.setdefault(
                                name, {'lo': [0, 100, 100], 'hi': [10, 255, 255]}
                            )
                        vis.sel = name
                        return self.send(200, '{}')
                    if u.path == '/api/del':
                        with vis.lock:
                            if len(vis.colors) > 1:
                                vis.colors.pop(q['name'], None)
                                vis.sel = next(iter(vis.colors))
                        return self.send(200, '{}')
                    if u.path == '/api/pick':
                        r = vis.pick(float(q['x']), float(q['y']))
                        return self.send(200, json.dumps(r or {}))
                    if u.path == '/api/marker':  # bind the visible codes to a marker number
                        if vis.mk is None or not vis.mk.ok:
                            raise ValueError('маркеры выключены (нет cv2.aruco или aruco:=false)')
                        if q.get('forget'):
                            vis.mk.forget()
                            return self.send(200, '{}')
                        with vis.lock:
                            ids = list(vis.marker[1])
                        vis.mk.remember(int(q['n']), ids)
                        return self.send(200, '{}')
                    if u.path == '/api/align':  # alignment calibration
                        with vis.lock:
                            hsv = vis.hsv
                        if q.get('do') == 'reset':
                            vis.spot.reset()
                            return self.send(200, '{}')
                        if hsv is None or not vis.learn:
                            raise ValueError(
                                'камера не работает или режим обучения выключен («что в рамке»)'
                            )
                        if q.get('do') == 'empty':
                            return self.send(200, json.dumps({'share': vis.spot.save_empty(hsv)}))
                        if q.get('do') == 'ref':
                            return self.send(200, json.dumps({'ref': vis.spot.save_ref(hsv)}))
                        raise ValueError('do = empty / ref / reset')
                    if u.path == '/api/save':
                        return self.send(200, json.dumps({'file': vis.save_colors()}))
                    return self.send(404, '{"error":"нет такого"}')
                except (KeyError, ValueError) as e:
                    return self.send(400, json.dumps({'error': str(e)}, ensure_ascii=False))

            def stream(self):
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                vis.clients += 1
                try:
                    last = None
                    while vis.running:
                        with vis.new_frame:
                            vis.new_frame.wait(timeout=1.0)
                            jpg = vis.jpeg
                        if jpg is None or jpg is last:
                            continue
                        last = jpg
                        self.wfile.write(
                            b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '
                            + str(len(jpg)).encode()
                            + b'\r\n\r\n'
                            + jpg
                            + b'\r\n'
                        )
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    vis.clients -= 1

        srv = ThreadingHTTPServer(('0.0.0.0', port), H)
        srv.daemon_threads = True
        self.log(f'настройка цветов: http://<IP робота>:{port}')
        srv.serve_forever()

    def start(self):
        threading.Thread(target=self.loop, daemon=True).start()
        threading.Thread(target=self.serve, daemon=True).start()


# web UI page, next to this file
PAGE_FILE = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'vision_page.html')
with open(PAGE_FILE, encoding='utf-8') as _f:
    PAGE = _f.read()


# fullscreen view for the /show page
SHOW_PAGE = (
    '<!doctype html><html><head><meta charset="utf-8"><title>vision</title></head>'
    '<body style="margin:0;background:#000"><img src="/stream" '
    'style="width:100vw;height:100vh;object-fit:contain;display:block"></body></html>'
)

DEFAULTS = {
    'device': '0',  # /dev/video index, or an image/video file for testing
    'width': 640,
    'height': 480,
    'proc_width': 320,  # processing width, smaller is faster
    'max_fps': 15.0,  # leave CPU for SLAM
    'flip': False,  # camera mounted upside down
    'min_area': 0.002,  # fraction of the frame, smaller blobs are noise
    'roi': [0.0, 0.0, 1.0, 1.0],  # [x0, y0, x1, y1] in frame units
    'colors': '',  # comma-separated colors to detect, '' = all from colors_file
    'colors_file': '~/colors.yaml',
    'port': 8080,  # web UI, 0 = off
    'v4l2_ctrl': '',  # e.g. 'white_balance_automatic=0,auto_exposure=1'
    'learn': '',  # '' / 'frame' / 'objects'
    'min_conf': 0.6,  # lower confidence -> 'unknown'
    'novelty': 0.08,  # similarity slack before 'unknown', 1 = off
    'model_file': vl.MODEL_DEFAULT,
    'data_dir': '~/vision_data',
    'learn_max': 4,  # objects classified per frame
    'start_paused': False,
    'aruco': True,
    'markers_file': '~/markers.yaml',
}


def main_ros():
    import rclpy
    from geometry_msgs.msg import Point
    from rcl_interfaces.msg import ParameterDescriptor
    from rclpy.node import Node
    from std_msgs.msg import String

    class VisionNode(Node):
        def __init__(self):
            super().__init__('vision')
            dyn = ParameterDescriptor(dynamic_typing=True)  # accept 0, '0', 1.0 and 1
            cfg = {}
            for k, v in DEFAULTS.items():
                self.declare_parameter(k, v, dyn)
                cfg[k] = self.get_parameter(k).value
            cfg['device'] = str(cfg['device'])
            cfg['roi'] = [float(x) for x in cfg['roi']]
            for k in ('width', 'height', 'proc_width', 'port', 'learn_max'):
                cfg[k] = int(cfg[k])
            for k in ('max_fps', 'min_area', 'min_conf', 'novelty'):
                cfg[k] = float(cfg[k])
            cfg['start_paused'] = str(cfg['start_paused']).lower() in ('true', '1')
            self.pub_all = self.create_publisher(String, '/vision/objects', 10)
            self.pub_class = self.create_publisher(String, '/vision/class', 10)
            self.pub_marker = self.create_publisher(
                String, '/vision/marker', 10
            )  # "1 4,17" / "? 4,17" / "none"
            self.pub_spot = self.create_publisher(
                String, '/vision/spot', 10
            )  # "dx dy area" / "none" / "nocal"
            # ArUco codes with their position in the frame, for mapping markers
            self.pub_markers = self.create_publisher(String, '/vision/markers', 10)
            self.color_pubs = {}
            self.v = Vision(cfg, log=self.get_logger().info, on_result=self.publish)
            self.v.start()
            from std_msgs.msg import Bool

            self.create_subscription(Bool, '/vision/enable', self.enable_cb, 10)
            self.create_subscription(Bool, '/vision/spot_only', self.spot_only_cb, 10)

        def enable_cb(self, msg):
            self.v.paused = not bool(msg.data)

        def spot_only_cb(self, msg):
            if bool(msg.data) != self.v.spot_only:
                self.get_logger().info(
                    'камера: '
                    + ('ТОЛЬКО ПЯТНО (доводка, без нейросети)' if msg.data else 'полный режим')
                )
            self.v.spot_only = bool(msg.data)

        def publish(self, objs, names):
            if self.v.mk is not None and self.v.mk.ok:
                with self.v.lock:
                    found = list(self.v.aruco)
                width = float(self.v.raw_shape[1]) if self.v.raw_shape else 1.0
                sightings = []
                for code, corners in found:
                    xs = [c[0] for c in corners]
                    sightings.append(
                        {
                            'code': code,
                            'num': self.v.mk.identify([code]),
                            'x': round(sum(xs) / len(xs) / width * 2 - 1, 3),
                            'w': round((max(xs) - min(xs)) / width, 3),
                        }
                    )
                self.pub_markers.publish(String(data=json.dumps(sightings)))
                num, ids = self.v.marker
                self.pub_marker.publish(
                    String(
                        data=(
                            'none'
                            if not ids
                            else f"{num if num is not None else '?'} {','.join(map(str, ids))}"
                        )
                    )
                )
            clean = [{k: v for k, v in o.items() if k != '_box'} for o in objs]
            self.pub_all.publish(String(data=json.dumps(clean)))
            best = {}
            for o in objs:  # sorted, the first is the largest
                best.setdefault(o.get('label') or o['color'], o)
            if self.v.learn:  # alignment offset
                self.pub_spot.publish(String(data=self.v.spot.msg()))
            if self.v.learn and not self.v.spot_only:  # taught object: "phone 0.93" / "none 0"
                top = next((o for o in objs if o.get('label')), None)
                self.pub_class.publish(
                    String(data=f"{top['label']} {top['conf']:.2f}" if top else 'none 0')
                )
            for name in names:
                if name not in self.color_pubs:
                    self.color_pubs[name] = self.create_publisher(Point, f'/vision/{name}', 10)
                o = best.get(name)
                p = (
                    Point(x=float(o['x']), y=float(o['bottom']), z=float(o['area']))
                    if o
                    else Point()
                )
                self.color_pubs[name].publish(p)

    rclpy.init()
    node = VisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.v.running = False
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main_plain(argv):
    import argparse

    ap = argparse.ArgumentParser(description='камера без ROS')
    for k, v in DEFAULTS.items():
        if isinstance(v, bool):  # --aruco / --no-aruco
            ap.add_argument('--' + k, action=argparse.BooleanOptionalAction, default=v)
        elif isinstance(v, list):
            ap.add_argument('--' + k, type=float, nargs=4, default=v)
        else:
            ap.add_argument('--' + k, type=type(v), default=v)
    cfg = vars(ap.parse_args([a for a in argv if a != '--no-ros']))

    def show(objs, names):
        pass

    v = Vision(cfg, on_result=show)
    v.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        v.running = False


def main():
    if '--no-ros' in sys.argv:
        main_plain(sys.argv[1:])
    else:
        main_ros()


if __name__ == '__main__':
    main()
