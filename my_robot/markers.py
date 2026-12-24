#!/usr/bin/env python3
"""
ArUco marker detection and marker-number binding (no ROS, used by vision.py).

A task marker sheet carries two 4x4 ArUco codes. Code ids are not known in advance, so they are
bound on site: show the sheet to the camera and press "Marker N: remember" on the camera page.
The binding is stored in ~/markers.yaml; after that one visible code is enough to report MARKER N.

Works with both the OpenCV 4.5 API (robot) and 4.7+ (ArucoDetector). Without cv2.aruco detection
is disabled.

  python3 markers.py image.png
"""
import os
import sys

import yaml

try:
    import cv2
except ImportError:  # no OpenCV (simulator): module loads, detector is disabled
    cv2 = None

DICT_NAMES = ('DICT_4X4_1000',)  # 4x4_50/100/250 are prefixes of 4x4_1000


class MarkerReader:
    def __init__(self, file='~/markers.yaml', log=print):
        self.file = os.path.expanduser(file)
        self.log = log
        self.ok = False
        self.map = {}  # marker number -> set of code ids
        self._new_api = False
        self._det = None
        if cv2 is None or not hasattr(cv2, 'aruco'):
            self.log(
                'маркеры: в OpenCV нет cv2.aruco — маркеры ВЫКЛЮЧЕНЫ (нужен opencv с contrib)'
            )
            return
        ar = cv2.aruco
        name = DICT_NAMES[0]
        if hasattr(ar, 'ArucoDetector'):
            d = ar.getPredefinedDictionary(getattr(ar, name))
            p = ar.DetectorParameters()
            self._det = ar.ArucoDetector(d, p)
            self._new_api = True
        else:  # OpenCV 4.5
            self._dict = ar.Dictionary_get(getattr(ar, name))
            self._par = ar.DetectorParameters_create()
        self.ok = True
        self.load()

    def load(self):
        self.map = {}
        if os.path.isfile(self.file):
            try:
                with open(self.file) as f:
                    data = yaml.safe_load(f) or {}
                self.map = {
                    int(k): set(int(i) for i in v) for k, v in (data.get('markers') or {}).items()
                }
            except Exception as e:
                self.log(f'маркеры: {self.file} не читается ({e}) — привяжи заново')
        if self.map:
            self.log(
                'маркеры: '
                + ', '.join(f'№{k} = коды {sorted(v)}' for k, v in sorted(self.map.items()))
            )

    def save(self):
        with open(self.file, 'w') as f:
            yaml.safe_dump({'markers': {k: sorted(v) for k, v in sorted(self.map.items())}}, f)
        return self.file

    def remember(self, number, ids):
        ids = set(int(i) for i in ids)
        if not ids:
            raise ValueError('камера сейчас не видит ни одного кода — поднеси маркер ближе')
        for k in list(self.map):  # the codes now belong to this number only
            self.map[k] -= ids
            if not self.map[k]:
                del self.map[k]
        self.map[int(number)] = ids
        self.save()
        self.log(f'маркеры: №{number} = коды {sorted(ids)} (сохранено в {self.file})')

    def forget(self):
        self.map = {}
        if os.path.isfile(self.file):
            os.remove(self.file)

    def detect(self, bgr):
        """Frame -> [(code_id, 4 corner points)]; empty if nothing found or the detector is off."""
        if not self.ok or bgr is None:
            return []
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        if self._new_api:
            corners, ids, _ = self._det.detectMarkers(gray)
        else:
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self._dict, parameters=self._par)
        if ids is None:
            return []
        return [
            (int(i), [(float(x), float(y)) for x, y in c.reshape(-1, 2)])
            for i, c in zip(ids.flatten(), corners)
        ]

    def identify(self, ids):
        """Code ids -> marker number with the most matching codes, or None."""
        ids = set(ids)
        best, n = None, 0
        for k, v in self.map.items():
            m = len(v & ids)
            if m > n:
                best, n = k, m
        return best

    def label(self, ids):
        """Overlay label: 'MARKER 1', 'ARUCO 4,17' or ''."""
        if not ids:
            return ''
        k = self.identify(ids)
        return (
            f'MARKER {k}'
            if k is not None
            else 'ARUCO ' + ','.join(str(i) for i in sorted(set(ids)))
        )


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    r = MarkerReader()
    img = cv2.imread(sys.argv[1]) if cv2 is not None else None
    found = r.detect(img)
    print(
        'коды:',
        sorted(i for i, _ in found) or 'нет',
        '->',
        r.label([i for i, _ in found]) or 'маркера нет',
    )
