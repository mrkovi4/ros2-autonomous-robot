#!/usr/bin/env python3
r"""
Few-shot object recognition for the camera: teach objects by example on the camera page.

Features come from a pretrained MobileNetV2 (ONNX, not trained here) plus a hue histogram; a small
softmax classifier is trained on those features on the robot in seconds. Without the network file
a HOG + color fallback ("classic") is used.

Network file (~14 MB, download once):
  mkdir -p ~/vision_models && wget -O ~/vision_models/mobilenetv2-7.onnx \
    https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-7.onnx
  python3 vision_learn.py check

Data: ~/vision_data/<class>/*.jpg (examples), ~/vision_data/model.npz (trained model).
"""
import glob
import os
import sys
import time

import cv2
import numpy as np

MODEL_DEFAULT = '~/vision_models/mobilenetv2-7.onnx'
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


# features
class Features:
    def __init__(self, model_path=MODEL_DEFAULT, log=print):
        self.log = log
        self.net = None
        self.layer = None
        self.name = 'classic'
        p = os.path.expanduser(model_path or '')
        if p and os.path.isfile(p):
            try:
                if os.path.getsize(p) < 1_000_000:
                    raise ValueError(
                        f'файл слишком маленький ({os.path.getsize(p)} байт) — '
                        'скачался не он (страница с ошибкой?)'
                    )
                net = cv2.dnn.readNetFromONNX(p)
                self.net = net
                self.layer = self._find_pool_layer()
                try:
                    v = self._cnn(np.zeros((96, 96, 3), np.uint8))  # test run
                except cv2.error:
                    self.layer = None  # older OpenCV: use the network output
                    v = self._cnn(np.zeros((96, 96, 3), np.uint8))
                self.name = f'cnn{v.size}'
                self.log(
                    f'обучение: нейросеть {os.path.basename(p)}, отпечаток {v.size} чисел'
                    + (f' (слой {self.layer})' if self.layer else ' (выход сети)')
                )
            except Exception as e:  # any error -> classic fallback
                self.net = None
                self.log(f'обучение: сеть {p} не загрузилась ({e}) — запасной вариант classic')
        else:
            self.log(
                f'обучение: файла сети {p} нет — запасной вариант classic '
                '(скачай сеть, см. vision_learn.py)'
            )
        self.hog = cv2.HOGDescriptor((64, 64), (16, 16), (8, 8), (8, 8), 9)

    def _find_pool_layer(self):
        """Find the last pooling layer, its output is the most useful embedding."""
        try:
            names = list(self.net.getLayerNames())
            for nm in reversed(names):
                lid = self.net.getLayerId(nm)
                if self.net.getLayer(lid).type == 'Pooling':
                    return nm
        except Exception:
            pass
        return None

    def _cnn(self, bgr):
        rgb = (
            cv2.cvtColor(
                cv2.resize(bgr, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
            ).astype(np.float32)
            / 255.0
        )
        blob = ((rgb - MEAN) / STD).transpose(2, 0, 1)[None].copy()
        self.net.setInput(blob)
        out = self.net.forward(self.layer) if self.layer else self.net.forward()
        return np.asarray(out, np.float32).reshape(-1)

    def _classic(self, bgr):
        g = cv2.resize(bgr, (64, 64), interpolation=cv2.INTER_AREA)
        hog = self.hog.compute(cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)).reshape(-1)
        hsv = cv2.cvtColor(g, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [18, 4], [0, 180, 0, 256]).reshape(-1)
        h, w = bgr.shape[:2]
        hog /= np.linalg.norm(hog) + 1e-6
        hist /= np.linalg.norm(hist) + 1e-6
        return np.concatenate([hog, 0.7 * hist, [0.5 * np.log(h / max(w, 1))]]).astype(np.float32)

    def __call__(self, bgr):
        v = self._cnn(bgr) if self.net is not None else self._classic(bgr)
        v = v / (np.linalg.norm(v) + 1e-6)
        # The network sees shape, but a blue and a green cube look almost the same to it, so a hue
        # histogram is appended.
        v = np.concatenate([v, COLOR_W * color_hist(bgr)])
        return v / (np.linalg.norm(v) + 1e-6)

    @property
    def name(self):
        # the name changes with the color settings, so caches and models don't mix
        return f'{self._name}+color{HUE_BINS}w{int(COLOR_W * 10)}'

    @name.setter
    def name(self, x):
        self._name = x


COLOR_W = 0.6  # color weight relative to the CNN embedding
HUE_BINS = 12  # hue bins over 180 deg


def color_hist(bgr):
    """
    Hue histogram of the crop center (edges are background), plus black/gray/white bins.

    Neighbouring hue bins are blurred a bit since lighting shifts the hue.
    """
    h, w = bgr.shape[:2]
    c = bgr[int(h * 0.15):max(int(h * 0.85), 1), int(w * 0.15):max(int(w * 0.85), 1)]
    c = cv2.resize(c if c.size else bgr, (48, 48), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    H, S, V = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    col = (S > 70) & (V > 50)
    hue = np.bincount(
        (H[col] * HUE_BINS / 180).astype(int).clip(0, HUE_BINS - 1), minlength=HUE_BINS
    ).astype(np.float32)
    hue = 0.5 * hue + 0.25 * (np.roll(hue, 1) + np.roll(hue, -1))
    gray = np.bincount(np.digitize(V[~col], [70, 170]), minlength=3).astype(np.float32)
    v = np.concatenate([hue, gray]) / len(H)
    return v / (np.linalg.norm(v) + 1e-6)


# classifier
class Classifier:
    def __init__(self):
        self.classes, self.W, self.b, self.mu, self.sd, self.feat = [], None, None, None, None, ''
        self.Xn, self.yn, self.thr = None, None, None  # stored examples for the "unknown" check
        self.thr_v = 0  # 2 = threshold computed across capture series

    def fit(self, X, y, classes, feat_name, iters=300, l2=1e-3):
        self.classes, self.feat = list(classes), feat_name
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-3
        Z = (X - self.mu) / self.sd
        n, d = Z.shape
        k = len(classes)
        Y = np.eye(k, dtype=np.float32)[y]
        W = np.zeros((d, k), np.float32)
        b = np.zeros(k, np.float32)
        mW, vW, mb, vb = 0 * W, 0 * W, 0 * b, 0 * b  # Adam
        lr, b1, b2 = 0.02, 0.9, 0.999
        for i in range(1, iters + 1):
            P = self._softmax(Z @ W + b)
            G = (P - Y) / n
            gW = Z.T @ G + l2 * W
            gb = G.sum(0)
            mW = b1 * mW + (1 - b1) * gW
            vW = b2 * vW + (1 - b2) * gW * gW
            mb = b1 * mb + (1 - b1) * gb
            vb = b2 * vb + (1 - b2) * gb * gb
            W -= lr * (mW / (1 - b1**i)) / (np.sqrt(vW / (1 - b2**i)) + 1e-8)
            b -= lr * (mb / (1 - b1**i)) / (np.sqrt(vb / (1 - b2**i)) + 1e-8)
        self.W, self.b = W, b
        return self

    @staticmethod
    def _softmax(a):
        a = a - a.max(axis=-1, keepdims=True)
        e = np.exp(a)
        return e / e.sum(axis=-1, keepdims=True)

    def proba(self, v):
        return self._softmax(((v - self.mu) / self.sd) @ self.W + self.b)

    def predict(self, v):
        p = self.proba(v)
        i = int(np.argmax(p))
        return self.classes[i], float(p[i])

    # "Unknown" detection: softmax always picks a known class, even for an empty floor. So we also
    # require the frame to be similar enough to the closest example of that class. The per-class
    # threshold is the 5% quantile of each example's similarity to its nearest same-class
    # neighbour,
    # taken from a different capture series: a burst of 20 near-identical frames would otherwise
    # set
    # the threshold to ~0.99 and reject the real object.
    def remember(self, X, y, groups=None, log=print):
        self.Xn, self.yn = X.astype(np.float16), y.astype(np.int16)
        Xf = X.astype(np.float32)
        S = Xf @ Xf.T
        pair = np.arange(len(y)) // 2  # original + mirrored copy are not neighbours
        g = pair if groups is None else np.asarray(groups)
        S[g[:, None] == g[None, :]] = -1.0
        self.thr = np.zeros(len(self.classes), np.float32)
        for ci, c in enumerate(self.classes):
            m = y == ci
            if len(np.unique(g[m])) < 2:  # single series, nothing to compare with
                S2 = Xf[m] @ Xf[m].T
                S2[pair[m][:, None] == pair[m][None, :]] = -1.0
                nn = S2.max(1) - 0.08 if m.sum() > 2 else np.array([0.0])
                log(
                    f'обучение: {c} снят ОДНОЙ серией — сними ещё раз в другом положении/свете '
                    '(иначе «unknown» будет ошибаться)'
                )
            else:
                nn = (S[m][:, m]).max(1)
            self.thr[ci] = float(np.quantile(nn, 0.05))
        self.thr_v = 2
        return self

    def similarity(self, v, label):
        """
        Return the similarity to the closest example of `label` and its threshold.

        (None, None) for models trained without stored examples.
        """
        if self.Xn is None or label not in self.classes:
            return None, None
        ci = self.classes.index(label)
        m = self.yn == ci
        if not m.any():
            return None, None
        return float((self.Xn[m].astype(np.float32) @ v).max()), float(self.thr[ci])

    def save(self, path):
        extra = (
            {}
            if self.Xn is None
            else {'Xn': self.Xn, 'yn': self.yn, 'thr': self.thr, 'thr_v': np.array(self.thr_v)}
        )
        np.savez(
            path,
            classes=np.array(self.classes),
            W=self.W,
            b=self.b,
            mu=self.mu,
            sd=self.sd,
            feat=np.array(self.feat),
            **extra,
        )

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        c = cls()
        c.classes = [str(x) for x in d['classes']]
        c.W, c.b, c.mu, c.sd = d['W'], d['b'], d['mu'], d['sd']
        c.feat = str(d['feat'])
        if 'Xn' in d:
            c.Xn, c.yn, c.thr = d['Xn'], d['yn'], d['thr']
            c.thr_v = int(d['thr_v']) if 'thr_v' in d else 1
        return c


# dataset and training
class Dataset:
    def __init__(self, root='~/vision_data'):
        self.root = os.path.expanduser(root)
        os.makedirs(self.root, exist_ok=True)

    def classes(self):
        return sorted(
            d
            for d in os.listdir(self.root)
            if os.path.isdir(os.path.join(self.root, d)) and not d.startswith('.')
        )

    def files(self, c):
        return sorted(glob.glob(os.path.join(self.root, c, '*.jpg')))

    def counts(self):
        return {c: len(self.files(c)) for c in self.classes()}

    def add(self, c, img):
        d = os.path.join(self.root, c)
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, f'{int(time.time() * 1000)}.jpg')
        cv2.imwrite(p, img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return p

    def delete_class(self, c):
        for f in self.files(c):
            os.remove(f)
        try:
            os.rmdir(os.path.join(self.root, c))
        except OSError:
            pass

    def undo(self, c):
        f = self.files(c)
        if f:
            os.remove(f[-1])

    @property
    def model_path(self):
        return os.path.join(self.root, 'model.npz')


def series_ids(paths, gap_ms=3000):
    """
    Capture series id per file. Names are ms timestamps; a gap > gap_ms starts a new series.

    Files without a numeric name are treated as separate series.
    """
    ids, last, sid = {}, {}, 0
    for p in sorted(set(paths), key=lambda q: (os.path.dirname(q), os.path.basename(q))):
        d, n = os.path.dirname(p), os.path.splitext(os.path.basename(p))[0]
        t = int(n) if n.isdigit() else None
        if t is None or d not in last or last[d] is None or t - last[d] > gap_ms:
            sid += 1
        ids[p], last[d] = sid, t
    return [ids[p] for p in paths]


def embed_all(ds, feats, log=print, lock=None, groups=None):
    """
    Embeddings of all examples and their mirrored copies, cached by file mtime.

    If `groups` is a list, the file path of every row is appended to it.
    """
    cache_p = os.path.join(ds.root, f'.cache_{feats.name}.npz')
    cache = {}
    if os.path.isfile(cache_p):
        try:
            d = np.load(cache_p, allow_pickle=False)
            for p, m, a, b in zip(d['paths'], d['mtimes'], d['X'], d['Xf']):
                cache[str(p)] = (float(m), a, b)
        except Exception:  # broken cache, recompute
            cache = {}
    classes = [c for c in ds.classes() if ds.files(c)]
    X, y, new = [], [], {}
    t0, done = time.time(), 0
    for ci, c in enumerate(classes):
        for f in ds.files(c):
            m = os.path.getmtime(f)
            hit = cache.get(f)
            if hit and abs(hit[0] - m) < 1e-3:
                a, b = hit[1], hit[2]
            else:
                img = cv2.imread(f)
                if img is None:
                    continue
                if lock:
                    with lock:
                        a, b = feats(img), feats(cv2.flip(img, 1))
                else:
                    a, b = feats(img), feats(cv2.flip(img, 1))
                done += 1
            new[f] = (m, a, b)
            X += [a, b]
            y += [ci, ci]
            if groups is not None:
                groups += [f, f]
    if new:
        ps = list(new)
        np.savez(
            cache_p,
            paths=np.array(ps),
            mtimes=np.array([new[p][0] for p in ps]),
            X=np.array([new[p][1] for p in ps]),
            Xf=np.array([new[p][2] for p in ps]),
        )
    if done:
        log(f'обучение: посчитал {done} новых примеров за {time.time() - t0:.1f} с')
    return np.array(X, np.float32), np.array(y, np.int64), classes


def train(ds, feats, log=print, lock=None):
    """Train, report accuracy on a held-out 20%, save. Returns (classifier, report)."""
    t0 = time.time()
    files = []
    X, y, classes = embed_all(ds, feats, log, lock, groups=files)
    if len(classes) < 2:
        raise ValueError(
            'нужно минимум 2 класса с примерами (например, phone и battery, или phone и empty)'
        )
    # every 5th example (original + mirror pair) goes to the test split
    pair = np.arange(len(y)) // 2
    test = (pair % 5) == 4
    report = {}
    if test.any() and (~test).any() and len(np.unique(y[~test])) == len(classes):
        clf = Classifier().fit(X[~test], y[~test], classes, feats.name)
        for ci, c in enumerate(classes):
            m = test & (y == ci)
            if m.any():
                pred = np.argmax(clf.proba(X[m]), axis=1)
                report[c] = round(float((pred == ci).mean()), 2)
    clf = Classifier().fit(X, y, classes, feats.name)  # final model on all examples
    clf.remember(X, y, np.array(series_ids(files)), log)
    clf.save(ds.model_path)
    counts = {c: int((y == i).sum() // 2) for i, c in enumerate(classes)}
    msg = (
        f'обучено за {time.time() - t0:.1f} с ({feats.name}); примеров: '
        + ', '.join(f'{c}={counts[c]}' for c in classes)
        + (
            '; экзамен: ' + ', '.join(f'{c} {int(a * 100)}%' for c, a in report.items())
            if report
            else ''
        )
    )
    log(msg)
    return clf, {'msg': msg, 'exam': report, 'counts': counts, 'feat': feats.name}


# self-check: python3 vision_learn.py check [model_path]
if __name__ == '__main__':
    if len(sys.argv) >= 2 and sys.argv[1] == 'check':
        f = Features(sys.argv[2] if len(sys.argv) > 2 else MODEL_DEFAULT)
        img = np.random.default_rng(0).integers(0, 255, (240, 320, 3), np.uint8)
        f(img)
        t = time.time()
        for _ in range(10):
            f(img)
        print(
            f'{f.name}: {(time.time() - t) * 100:.0f} мс на картинку — '
            + (
                'OK, нейросеть работает'
                if f.net is not None
                else 'нейросети НЕТ, работает classic'
            )
        )
    else:
        print(__doc__)
