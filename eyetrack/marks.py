"""Mark your pupils, the data side: the user's own pupil marks in a recording's labels_manual.json, the frames worth marking,
the image finder's and the model's guesses as hints, the iris fitted to clicked points, and one marking session (undo, save
after every change). The window is eyetrack/marker_window.py; facet_eye's trainer learns the pupil from the marks.

Points are camera pixels of the recorded JPEG, unmirrored and continuous (pixel (0, 0)'s centre is (0.5, 0.5)); never the
model's crop or input.

Ported from Facet's eye tracking (app/Eye/EyeManualLabels.cs, app/Eye/EyeMarkShapes.cs, the pupil finder of app/Eye/EyeOverlay.cs).
License: GPL-3.0.
"""
import copy
import datetime as _dt
import json
import math
import os
import threading
import time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import cv2
import numpy as np

VISIBLE, CLOSED, NOT_VISIBLE = "visible", "closed", "not_visible"
STATES = (VISIBLE, CLOSED, NOT_VISIBLE)
FILE_NAME = "labels_manual.json"
VERSION = 1
REPLACE_WAIT_S = 0.5          # how long a save waits for another program to let go of the file


# ----------------------------------------------------------------------------------------------- json helpers
def _r2(v):
    """Rounded to 0.01, halves away from zero (C# Math.Round(v, 2, AwayFromZero))."""
    return float(Decimal(repr(float(v))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def _jnum(v):
    """A number as Facet's serializer writes it: integral doubles without a fraction."""
    v = _r2(v)
    return int(v) if v == int(v) else v


def _pt(p):
    return None if p is None else [_jnum(p[0]), _jnum(p[1])]


def _pts(ps):
    return [_pt(p) for p in ps] if ps else None


def _num(v):
    if v is None or isinstance(v, (bool, str)) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def _point(v):
    if isinstance(v, list) and len(v) == 2:
        x, y = _num(v[0]), _num(v[1])
        if x is not None and y is not None:
            return [x, y]
    return None


def _points(v):
    """A list of points, or empty when the value is missing or any entry is not a point."""
    if not isinstance(v, list):
        return []
    out = [_point(p) for p in v]
    return [] if any(p is None for p in out) else out


def _dumps(v):
    return json.dumps(v, separators=(",", ":"))


# ----------------------------------------------------------------------------------------------- shapes
class IrisFit:
    """The iris as fitted: centre, the semi-axis along angle_deg (rx) and across it (ry), camera pixels; the angle from +x
    towards +y (image y points down). A circle has rx == ry and angle 0."""

    def __init__(self, cx, cy, rx, ry, angle_deg=0.0, ellipse=False):
        self.cx, self.cy, self.rx, self.ry, self.angle_deg, self.ellipse = cx, cy, rx, ry, angle_deg, ellipse

    @property
    def mean_r(self):
        """The radius the trainer reads as iris_r: the mean of the two."""
        return (self.rx + self.ry) / 2

    def clone(self):
        return copy.copy(self)

    def at(self, t):
        """The point at parameter t (radians) on the outline."""
        a = math.radians(self.angle_deg)
        ca, sa, u, v = math.cos(a), math.sin(a), self.rx * math.cos(t), self.ry * math.sin(t)
        return self.cx + u * ca - v * sa, self.cy + u * sa + v * ca

    def distance(self, x, y):
        """The radial distance of a point from the outline (positive outside), pixels."""
        a = math.radians(self.angle_deg)
        ca, sa, dx, dy = math.cos(a), math.sin(a), x - self.cx, y - self.cy
        u, v = dx * ca + dy * sa, -dx * sa + dy * ca
        k = math.sqrt(u * u / (self.rx * self.rx) + v * v / (self.ry * self.ry))
        d = math.hypot(u, v)
        return -min(self.rx, self.ry) if k < 1e-12 else (k - 1) * d / k

    def to_json(self):
        return {"cx": _jnum(self.cx), "cy": _jnum(self.cy), "rx": _jnum(self.rx), "ry": _jnum(self.ry),
                "angle_deg": _jnum(self.angle_deg)}

    @staticmethod
    def from_json(o):
        """A fit from labels_manual.json's "iris"; None unless every value is a finite number and both radii are positive."""
        if not isinstance(o, dict):
            return None
        cx, cy, rx, ry = (_num(o.get(k)) for k in ("cx", "cy", "rx", "ry"))
        if None in (cx, cy, rx, ry) or not (rx > 0 and ry > 0):
            return None
        ang = _num(o.get("angle_deg"))
        return IrisFit(cx, cy, rx, ry, ang or 0.0, abs(rx - ry) > 0.005)


CIRCLE_POINTS, ELLIPSE_POINTS = 3, 5     # points from 3 on fit a circle, from 5 an ellipse
MIN_RADIUS = 2.0                          # the smallest iris radius taken; the largest is half the image's smaller side
# an ellipse replaces the circle only when the circle misses the points by more than CIRCLE_GOOD_RMS, the ellipse misses them
# by less than ELLIPSE_GAIN of that, and it stays near the circle (with a few clicks on a short arc an ellipse follows the
# clicking error, not the iris)
CIRCLE_GOOD_RMS, ELLIPSE_GAIN, MIN_AXIS_RATIO, ELLIPSE_NEAR, ELLIPSE_RADII = 0.5, 0.6, 0.5, 0.3, 0.4


def _finite(*v):
    return all(math.isfinite(x) for x in v)


def fit_iris(p, w=0, h=0):
    """The iris from points on its visible edge (camera pixels), or None when they don't fit one yet: fewer than 3, all on a
    line, or a radius under MIN_RADIUS or over half the image's smaller side (w, h; 0 for no limit). From 5 points an
    ellipse when it fits clearly better than the circle."""
    if p is None or len(p) < CIRCLE_POINTS or collinear(p):
        return None
    max_r = min(w, h) / 2.0 if w > 0 and h > 0 else math.inf

    def valid(f):
        return f is not None and _finite(f.cx, f.cy, f.rx, f.ry, f.angle_deg) and min(f.rx, f.ry) >= MIN_RADIUS \
            and max(f.rx, f.ry) <= max_r
    c = fit_circle(p)
    if not valid(c):
        c = None
    if len(p) >= ELLIPSE_POINTS:
        e = fit_ellipse(p)
        if valid(e) and min(e.rx, e.ry) / max(e.rx, e.ry) >= MIN_AXIS_RATIO:
            if c is None:
                return e
            cr, r = rms(c, p), c.rx
            near = math.hypot(e.cx - c.cx, e.cy - c.cy) <= ELLIPSE_NEAR * r and abs(e.rx - r) <= ELLIPSE_RADII * r \
                and abs(e.ry - r) <= ELLIPSE_RADII * r
            if near and cr > CIRCLE_GOOD_RMS and rms(e, p) < ELLIPSE_GAIN * cr:
                return e
    return c


def rms(f, p):
    """The root mean square distance of the points from the fit's outline, pixels."""
    return math.sqrt(sum(f.distance(q[0], q[1]) ** 2 for q in p) / len(p))


def collinear(p):
    """The points span less than a line's width."""
    n = len(p)
    mx, my = sum(q[0] for q in p) / n, sum(q[1] for q in p) / n
    sxx = syy = sxy = 0.0
    for q in p:
        dx, dy = q[0] - mx, q[1] - my
        sxx += dx * dx
        syy += dy * dy
        sxy += dx * dy
    tr, det = sxx + syy, sxx * syy - sxy * sxy
    disc = math.sqrt(max(0.0, tr * tr / 4 - det))
    big, small = tr / 2 + disc, tr / 2 - disc
    return big <= 0 or small <= 1e-6 * big or small / n < 1e-4


def _normalise(p):
    n = len(p)
    mx, my = sum(q[0] for q in p) / n, sum(q[1] for q in p) / n
    s = sum(math.hypot(q[0] - mx, q[1] - my) for q in p) / n
    return mx, my, (s if s > 1e-9 else 1.0)


def _det3(a):
    return (a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
            + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]))


def _inverse3(a):
    det = _det3(a)
    scale = max(abs(v) for row in a for v in row)
    if not abs(det) > 1e-14 * scale ** 3:
        return None
    r = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            i1, i2, j1, j2 = (j + 1) % 3, (j + 2) % 3, (i + 1) % 3, (i + 2) % 3
            r[i][j] = (a[i1][j1] * a[i2][j2] - a[i1][j2] * a[i2][j1]) / det
    return r


def _solve3(a, b):
    """Solves a·x = b (3x3, partial pivoting); None when singular."""
    m = [list(a[i]) + [b[i]] for i in range(3)]
    scale = max(abs(a[i][j]) for i in range(3) for j in range(3))
    for c in range(3):
        piv = max(range(c, 3), key=lambda r: abs(m[r][c]))
        if not abs(m[piv][c]) > 1e-13 * scale:
            return None
        m[c], m[piv] = m[piv], m[c]
        for r in range(3):
            if r != c:
                f = m[r][c] / m[c][c]
                for k in range(c, 4):
                    m[r][k] -= f * m[c][k]
    return [m[0][3] / m[0][0], m[1][3] / m[1][1], m[2][3] / m[2][2]]


def fit_circle(p):
    """The least-squares circle: the algebraic fit (Kasa) on centred, scaled points, refined geometrically (Gauss-Newton on
    the distances); None when it can't be solved."""
    if len(p) < 3:
        return None
    mx, my, s = _normalise(p)
    n = [[0.0] * 3 for _ in range(3)]
    b = [0.0] * 3
    for q in p:
        x, y = (q[0] - mx) / s, (q[1] - my) / s
        z, r = -(x * x + y * y), (x, y, 1.0)
        for i in range(3):
            b[i] += r[i] * z
            for j in range(3):
                n[i][j] += r[i] * r[j]
    sol = _solve3(n, b)
    if sol is None:
        return None
    cx, cy = -sol[0] / 2, -sol[1] / 2
    r2 = cx * cx + cy * cy - sol[2]
    if not r2 > 0:
        return None
    a, c, rad = mx + cx * s, my + cy * s, math.sqrt(r2) * s
    for _ in range(50):
        jt = [[0.0] * 3 for _ in range(3)]
        g = [0.0] * 3
        for q in p:
            dx, dy = q[0] - a, q[1] - c
            d = math.hypot(dx, dy)
            if d < 1e-12:
                continue
            j = (-dx / d, -dy / d, -1.0)
            res = d - rad
            for i in range(3):
                g[i] -= j[i] * res
                for k in range(3):
                    jt[i][k] += j[i] * j[k]
        step = _solve3(jt, g)
        if step is None or not _finite(*step):
            break
        a, c, rad = a + step[0], c + step[1], rad + step[2]
        if abs(step[0]) + abs(step[1]) + abs(step[2]) < 1e-10:
            break
    if not rad > 0 or not _finite(a, c):
        return None
    return IrisFit(a, c, rad, rad, 0.0)


def _eigenvalues3(a):
    """The real eigenvalues of a 3x3 matrix: the real roots of its characteristic cubic, polished by Newton steps."""
    tr = a[0][0] + a[1][1] + a[2][2]
    c2 = (a[0][0] * a[1][1] - a[0][1] * a[1][0] + a[0][0] * a[2][2] - a[0][2] * a[2][0]
          + a[1][1] * a[2][2] - a[1][2] * a[2][1])
    pa, pb, pc = -tr, c2, -_det3(a)
    q = (3 * pb - pa * pa) / 9
    r = (9 * pa * pb - 27 * pc - 2 * pa ** 3) / 54
    disc = q ** 3 + r * r
    roots = []

    def cbrt(v):
        return math.copysign(abs(v) ** (1 / 3.0), v)
    if disc > 0:
        sq = math.sqrt(disc)
        roots.append(cbrt(r + sq) + cbrt(r - sq) - pa / 3)
    else:
        th = math.acos(max(-1.0, min(1.0, r / math.sqrt(-q ** 3)))) if q < 0 else 0.0
        m2 = 2 * math.sqrt(max(0.0, -q))
        roots += [m2 * math.cos((th + 2 * math.pi * k) / 3) - pa / 3 for k in range(3)]
    out = []
    for x in roots:
        x0 = x
        for _ in range(4):
            f, df = ((x + pa) * x + pb) * x + pc, (3 * x + 2 * pa) * x + pb
            if abs(df) < 1e-300:
                break
            x -= f / df
        out.append(x if math.isfinite(x) else x0)
    return out


def _null_vector(a, lam):
    rows = [[a[i][0] - (lam if i == 0 else 0), a[i][1] - (lam if i == 1 else 0), a[i][2] - (lam if i == 2 else 0)]
            for i in range(3)]
    best, best_n = None, 0.0
    for i, j in ((0, 1), (0, 2), (1, 2)):
        u, w = rows[i], rows[j]
        c = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]]
        n = c[0] ** 2 + c[1] ** 2 + c[2] ** 2
        if n > best_n:
            best_n, best = n, c
    return best if best_n > 0 else None


def fit_ellipse(p):
    """The direct least-squares ellipse (Fitzgibbon, Pilu and Fisher 1999, in the stable form of Halir and Flusser 1998) on
    centred, scaled points; None when it can't be solved or isn't an ellipse."""
    if len(p) < 5:
        return None
    mx, my, s = _normalise(p)
    s1 = [[0.0] * 3 for _ in range(3)]
    s2 = [[0.0] * 3 for _ in range(3)]
    s3 = [[0.0] * 3 for _ in range(3)]
    for q in p:
        x, y = (q[0] - mx) / s, (q[1] - my) / s
        d1, d2 = (x * x, x * y, y * y), (x, y, 1.0)
        for i in range(3):
            for j in range(3):
                s1[i][j] += d1[i] * d1[j]
                s2[i][j] += d1[i] * d2[j]
                s3[i][j] += d2[i] * d2[j]
    s3i = _inverse3(s3)
    if s3i is None:
        return None
    t = [[-sum(s3i[i][k] * s2[j][k] for k in range(3)) for j in range(3)] for i in range(3)]
    m = [[s1[i][j] + sum(s2[i][k] * t[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    mm = [[m[2][j] / 2 for j in range(3)], [-m[1][j] for j in range(3)], [m[0][j] / 2 for j in range(3)]]
    best, best_cond = None, 0.0
    for lam in _eigenvalues3(mm):
        v = _null_vector(mm, lam)
        if v is None:
            continue
        cond = (4 * v[0] * v[2] - v[1] * v[1]) / (v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
        if cond > best_cond:
            best_cond, best = cond, v
    if best is None:
        return None
    A, B, C = best
    D, E, F = (t[i][0] * A + t[i][1] * B + t[i][2] * C for i in range(3))
    if A + C < 0:
        A, B, C, D, E, F = -A, -B, -C, -D, -E, -F
    den = B * B - 4 * A * C
    if not den < 0:
        return None
    u0, v0 = (2 * C * D - B * E) / den, (2 * A * E - B * D) / den
    f0 = A * u0 * u0 + B * u0 * v0 + C * v0 * v0 + D * u0 + E * v0 + F
    th = 0.5 * math.atan2(B, A - C)
    ct, st = math.cos(th), math.sin(th)
    la, lb = A * ct * ct + B * ct * st + C * st * st, A * st * st - B * ct * st + C * ct * ct
    if not (-f0 / la > 0) or not (-f0 / lb > 0):
        return None
    return IrisFit(mx + u0 * s, my + v0 * s, math.sqrt(-f0 / la) * s, math.sqrt(-f0 / lb) * s, math.degrees(th), True)


def inside(poly, x, y):
    """Whether a point lies inside a polygon (even-odd rule); False for fewer than 3 points."""
    if poly is None or len(poly) < 3:
        return False
    res, j = False, len(poly) - 1
    for i in range(len(poly)):
        xi, yi, xj, yj = poly[i][0], poly[i][1], poly[j][0], poly[j][1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            res = not res
        j = i
    return res


# ----------------------------------------------------------------------------------------------- one mark
_KNOWN = ("frame_id", "eye", "step_index", "state", "pupil", "iris_r", "iris_points", "iris", "eye_outline",
          "eye_outline_open", "lid_top", "lid_bottom", "by", "time")


class ManualMark:
    """One frame's mark as labels_manual.json holds it. Keys this version does not know are kept."""

    def __init__(self, frame_id=0, eye="left", step_index=0, state=VISIBLE, pupil=None, iris_r=None, iris_points=None,
                 iris=None, outline=None, outline_closed=False, lid_top=None, lid_bottom=None, by="user", time=""):
        self.frame_id, self.eye, self.step_index, self.state = int(frame_id), eye, int(step_index), state
        self.pupil = pupil                     # [x, y] or None unless visible (and until marked)
        self.iris_r = iris_r                   # the iris radius (the fit's mean), or None
        self.iris_points = iris_points if iris_points is not None else []
        self.iris = iris                       # IrisFit or None
        self.outline = outline if outline is not None else []   # around the eye opening, in click order
        self.outline_closed = outline_closed
        self.lid_top, self.lid_bottom = lid_top, lid_bottom     # files from before the outline
        self.by, self.time = by, time
        self.extra = None

    @property
    def has_shapes(self):
        return bool(self.iris_points or self.outline or self.lid_top is not None or self.lid_bottom is not None)

    @property
    def is_empty(self):
        """A visible mark with nothing in it: not worth keeping."""
        return self.state == VISIBLE and self.pupil is None and not self.has_shapes and self.iris_r is None

    @property
    def done(self):
        """The frame counts as marked: a pupil, or closed, or not visible (shapes alone don't)."""
        return self.state != VISIBLE or self.pupil is not None

    def clone(self):
        c = copy.copy(self)
        c.pupil = list(self.pupil) if self.pupil is not None else None
        c.lid_top = list(self.lid_top) if self.lid_top is not None else None
        c.lid_bottom = list(self.lid_bottom) if self.lid_bottom is not None else None
        c.iris_points = [list(p) for p in self.iris_points]
        c.outline = [list(p) for p in self.outline]
        c.iris = self.iris.clone() if self.iris is not None else None
        c.extra = dict(self.extra) if self.extra is not None else None
        return c

    def to_json(self):
        d = {"frame_id": self.frame_id, "eye": self.eye, "step_index": self.step_index, "state": self.state,
             "pupil": _pt(self.pupil) if self.state == VISIBLE else None,
             "iris_r": _jnum(self.iris_r) if self.iris_r is not None else None,
             "iris_points": _pts(self.iris_points), "iris": self.iris.to_json() if self.iris is not None else None,
             "eye_outline": _pts(self.outline) if self.outline_closed else None}
        if not self.outline_closed and self.outline:
            d["eye_outline_open"] = _pts(self.outline)
        if self.lid_top is not None:
            d["lid_top"] = _pt(self.lid_top)
        if self.lid_bottom is not None:
            d["lid_bottom"] = _pt(self.lid_bottom)
        d["by"], d["time"] = self.by, self.time
        if self.extra:
            d.update(self.extra)
        return d

    @staticmethod
    def from_json(d):
        """A mark from one entry of "frames"; None when it has no frame_id, eye or known state, or is visible with neither a
        pupil nor shapes."""
        if not isinstance(d, dict):
            return None
        frame, eye, state = _num(d.get("frame_id")), d.get("eye"), d.get("state")
        if frame is None or eye not in ("left", "right") or state not in STATES:
            return None
        si = _num(d.get("step_index"))
        m = ManualMark(int(frame), eye, int(si) if si is not None else 0, state,
                       pupil=_point(d.get("pupil")) if state == VISIBLE else None, iris_r=_num(d.get("iris_r")),
                       iris_points=_points(d.get("iris_points")), iris=IrisFit.from_json(d.get("iris")),
                       lid_top=_point(d.get("lid_top")), lid_bottom=_point(d.get("lid_bottom")),
                       by=d["by"] if isinstance(d.get("by"), str) else "user",
                       time=d["time"] if isinstance(d.get("time"), str) else "")
        closed_outline = _points(d.get("eye_outline"))
        if len(closed_outline) >= 3:
            m.outline, m.outline_closed = closed_outline, True
        else:
            m.outline = _points(d.get("eye_outline_open"))
        if state == VISIBLE and m.pupil is None and not m.has_shapes:
            return None
        extra = {k: v for k, v in d.items() if k not in _KNOWN}
        m.extra = extra or None
        return m


# ----------------------------------------------------------------------------------------------- the file
class ManualLabels:
    """labels_manual.json of one recording: the user's marks, one per frame and eye. save() writes it atomically; no other
    file of the recording is ever written."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.marks = []                 # in file order
        self._by = {}
        self._extra = None
        self.load_error = None          # why the file could not be read (then treated as empty, replaced on the first save)

    @property
    def path(self):
        return self.folder / FILE_NAME

    @staticmethod
    def load(folder):
        """The marks in folder; none when there is no file yet."""
        lab = ManualLabels(folder)
        if not lab.path.exists():
            return lab
        try:
            root = json.loads(lab.path.read_text(encoding="utf-8-sig"))
            if not isinstance(root, dict):
                raise ValueError("not a JSON object")
            frames = root.get("frames")
            if isinstance(frames, list):
                for o in frames:
                    m = ManualMark.from_json(o)
                    if m is not None:
                        lab.set(m)
            extra = {k: v for k, v in root.items() if k not in ("version", "frames")}
            lab._extra = extra or None
        except (OSError, ValueError) as e:
            lab.marks, lab._by = [], {}
            lab.load_error = "Couldn't read " + FILE_NAME + " (" + str(e) + ")."
        return lab

    def get(self, frame_id, eye):
        return self._by.get((int(frame_id), eye))

    def set(self, m):
        """Adds the mark, or replaces the one of the same frame and eye in its place."""
        key = (m.frame_id, m.eye)
        old = self._by.get(key)
        if old is not None:
            self.marks[self.marks.index(old)] = m
        else:
            self.marks.append(m)
        self._by[key] = m

    def remove(self, frame_id, eye):
        m = self._by.pop((int(frame_id), eye), None)
        if m is None:
            return False
        self.marks.remove(m)
        return True

    def to_json(self):
        """The file's text: version 1, one frame per line."""
        s = '{"version": ' + str(VERSION)
        for k, v in (self._extra or {}).items():
            s += ", " + _dumps(k) + ": " + _dumps(v)
        s += ', "frames": ['
        s += ",".join("\n  " + _dumps(m.to_json()) for m in self.marks)
        return s + ("\n]}\n" if self.marks else "]}\n")

    def save(self):
        """Writes the file atomically (labels_manual.json.tmp, flushed, then replaced over the old one in one step); a refused
        replace (another program has the file open) is tried again for up to REPLACE_WAIT_S. Raises OSError; the old file
        stays whole."""
        tmp = str(self.path) + ".tmp"
        try:
            with open(tmp, "wb") as f:
                f.write(self.to_json().encode("utf-8"))
                f.flush()
                os.fsync(f.fileno())
            t0 = time.perf_counter()
            while True:
                try:
                    os.replace(tmp, self.path)
                    break
                except PermissionError:
                    if time.perf_counter() - t0 >= REPLACE_WAIT_S:
                        raise
                    time.sleep(0.005)
        finally:
            try:
                if os.path.isfile(tmp):
                    os.remove(tmp)
            except OSError:
                pass


# ----------------------------------------------------------------------------------------------- the recording
class SessionFrame:
    """One labels.csv row: which eye, where its JPEG is in left.bin or right.bin, the prompt and the dot."""
    __slots__ = ("frame_id", "offset", "length", "step_index", "eye", "kind", "phase", "settle", "t",
                 "target_yaw", "target_pitch")

    def __init__(self, frame_id=0, eye=0, offset=0, length=0, step_index=0, kind="", phase="", settle=False,
                 t=math.nan, target_yaw=math.nan, target_pitch=math.nan):
        self.frame_id, self.eye, self.offset, self.length, self.step_index = frame_id, eye, offset, length, step_index
        self.kind, self.phase, self.settle, self.t = kind, phase, settle, t
        self.target_yaw, self.target_pitch = target_yaw, target_pitch

    @property
    def eye_name(self):
        return "left" if self.eye == 0 else "right"


def sessions(sessions_dir):
    """The recordings (folders with labels.csv) in sessions_dir, newest first (their names are their start times)."""
    d = Path(sessions_dir) if sessions_dir else None
    if d is None or not d.is_dir():
        return []
    return sorted((p for p in d.iterdir() if p.is_dir() and (p / "labels.csv").exists()), key=lambda p: p.name, reverse=True)


def _f(s):
    try:
        return float(s)
    except ValueError:
        return math.nan


def read_labels(folder):
    """labels.csv's rows, read by its header (older recordings have fewer columns); rows that don't parse are left out."""
    rows = []
    with open(Path(folder) / "labels.csv", encoding="utf-8-sig") as f:
        head = f.readline().rstrip("\r\n").split(",")

        def col(n):
            return head.index(n) if n in head else -1
        c_id, c_eye, c_off, c_len = col("frame_id"), col("eye"), col("byte_offset"), col("byte_len")
        c_t, c_step, c_kind, c_phase = col("t_session"), col("step_index"), col("kind"), col("phase")
        c_settle, c_ty, c_tp = col("settle"), col("target_yaw_deg"), col("target_pitch_deg")
        if min(c_id, c_eye, c_off, c_len) < 0:
            return rows
        for line in f:
            c = line.rstrip("\r\n").split(",")

            def at(i):
                return c[i] if 0 <= i < len(c) else ""
            if len(c) <= max(c_off, c_len):
                continue
            try:
                fid, off, ln = int(at(c_id)), int(at(c_off)), int(at(c_len))
            except ValueError:
                continue
            eye = at(c_eye)
            if eye not in ("left", "right"):
                continue
            try:
                step = int(at(c_step))
            except ValueError:
                step = 0
            rows.append(SessionFrame(fid, 0 if eye == "left" else 1, off, ln, step, at(c_kind), at(c_phase),
                                     at(c_settle) in ("1", "True", "true"), _f(at(c_t)), _f(at(c_ty)), _f(at(c_tp))))
    return rows


class SessionImages:
    """A recording's left.bin and right.bin opened for reading."""

    def __init__(self, folder):
        self._bins = []
        for name in ("left.bin", "right.bin"):
            p = Path(folder) / name
            self._bins.append(open(p, "rb") if p.exists() else None)
        self._gate = threading.Lock()

    def jpeg(self, f):
        """The frame's JPEG bytes; None when its file is missing or shorter."""
        with self._gate:
            s = self._bins[f.eye]
            if s is None or f.length <= 0 or f.offset < 0:
                return None
            size = os.fstat(s.fileno()).st_size
            if f.offset + f.length > size:
                return None
            s.seek(f.offset)
            b = s.read(f.length)
            return b if len(b) == f.length else None

    def gray(self, f):
        """The frame decoded to grey (uint8 H x W), or None."""
        b = self.jpeg(f)
        if b is None:
            return None
        return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_GRAYSCALE)

    def close(self):
        with self._gate:
            for b in self._bins:
                if b is not None:
                    b.close()
            self._bins = [None, None]


# ----------------------------------------------------------------------------------------------- frames to mark
FIXATION, PURSUIT, WINK, CLOSED_KIND = "fixation", "pursuit", "wink", "closed"
EXTRA_PER_STEP = 3        # frames per eye from each wink and closed prompt
PURSUIT_EVERY_S = 0.5     # seconds between the frames picked from a pursuit (the trainer interpolates up to 1 s apart)


class MarkItem:
    """A frame to mark, and how hard the current model finds it (hardest_first)."""

    def __init__(self, frame, kind):
        self.frame, self.kind = frame, kind
        self.hardness = math.nan      # 0..1; 2 when the model saw no eye; NaN before ranking
        self.gaze_err_deg = math.nan
        self.logvar = math.nan


def kind_of(f):
    """The kind of prompt a row belongs to, by its phase; None for the prompts not marked."""
    p = f.phase or ""
    if p.startswith("grid") or p in ("look_up_open", "look_down_open"):
        return FIXATION
    if p == "pursuit" or f.kind == "pursuit":
        return PURSUIT
    if p.startswith("wink"):
        return WINK
    if p in ("closed", "closed_tight"):
        return CLOSED_KIND
    return None


def pick(rows):
    """The frames to mark, in recording order (by prompt, the left eye first): the middle frame after the settle per fixation
    prompt and eye; a pursuit's frame nearest every PURSUIT_EVERY_S after the settle; EXTRA_PER_STEP spread over each wink
    and closed prompt. Settle frames are never picked."""
    groups, steps, kinds = {}, [], {}
    for f in rows:
        if f.step_index not in kinds:
            k = kind_of(f)
            kinds[f.step_index] = k
            if k is None:
                continue
            steps.append(f.step_index)
        if kinds[f.step_index] is None or f.settle:
            continue
        groups.setdefault((f.step_index, f.eye), []).append(f)
    picked = []
    for step in steps:
        for eye in (0, 1):
            lst = groups.get((step, eye))
            if not lst:
                continue
            srt = sorted(lst, key=lambda f: (f.t, f.frame_id))
            kind = kinds[step]
            if kind == FIXATION:
                picked.append(MarkItem(srt[len(srt) // 2], kind))
                continue
            if kind == PURSUIT:
                t0, end, at, last, slot = srt[0].t, srt[-1].t, 0, None, 0
                while t0 + slot * PURSUIT_EVERY_S <= end + 1e-9:
                    t = t0 + slot * PURSUIT_EVERY_S
                    while at + 1 < len(srt) and abs(srt[at + 1].t - t) <= abs(srt[at].t - t):
                        at += 1
                    if srt[at] is not last:
                        last = srt[at]
                        picked.append(MarkItem(last, kind))
                    slot += 1
                continue
            k = min(EXTRA_PER_STEP, len(srt))
            for j in range(k):
                picked.append(MarkItem(srt[int(math.floor((j + 0.5) * len(srt) / k))], kind))
    return picked


class Cancelled(Exception):
    """hardest_first was told to stop."""


def _percentiles(v):
    """Each finite value's rank among the finite ones, 0 (lowest) to 1 (highest), ties averaged; NaN stays NaN."""
    r = [math.nan] * len(v)
    idx = sorted((i for i in range(len(v)) if not math.isnan(v[i])), key=lambda i: v[i])
    a = 0
    while a < len(idx):
        b = a
        while b + 1 < len(idx) and v[idx[b + 1]] == v[idx[a]]:
            b += 1
        p = 1.0 if len(idx) == 1 else (a + b) / 2.0 / (len(idx) - 1)
        for k in range(a, b + 1):
            r[idx[k]] = p
        a = b + 1
    return r


def hardest_first(items, gray, model, cancel=None, progress=None):
    """The items hardest first for the current model: its hardness the higher of its percentile ranks in gaze log variance and
    in gaze error against the dot (fixation and pursuit); a frame where the model sees no eye first. Ties keep the recording
    order. gray(frame) -> uint8 image or None; model.predict as the contract's Predictor; cancel a threading.Event (raises
    Cancelled); progress(done). Run it on a background thread."""
    present = [False] * len(items)
    for i, it in enumerate(items):
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        g = gray(it.frame)
        raw = None
        if g is not None:
            name = it.frame.eye_name
            raw = model.predict({"left": g if name == "left" else None, "right": g if name == "right" else None}).get(name)
        present[i] = raw is not None
        it.logvar = float(raw["logvar"]) if raw is not None else math.nan
        f = it.frame
        it.gaze_err_deg = math.hypot(raw["yaw"] - f.target_yaw, raw["pitch"] - f.target_pitch) \
            if raw is not None and it.kind in (FIXATION, PURSUIT) and not math.isnan(f.target_yaw) \
            and not math.isnan(f.target_pitch) else math.nan
        if progress is not None:
            progress(i + 1)
    p_lv = _percentiles([x.logvar for x in items])
    p_err = _percentiles([x.gaze_err_deg for x in items])
    for i, it in enumerate(items):
        it.hardness = 2.0 if not present[i] else max(0.0 if math.isnan(p_lv[i]) else p_lv[i],
                                                     0.0 if math.isnan(p_err[i]) else p_err[i])
    order = sorted(range(len(items)), key=lambda i: (-items[i].hardness,
                                                     math.inf if math.isnan(items[i].gaze_err_deg) else -items[i].gaze_err_deg, i))
    return [items[i] for i in order]


# ----------------------------------------------------------------------------------------------- the image finder
CONFIDENT_AT = 0.5
AREA_FULL, AREA_NONE = 160.0 / (112 * 112), 320.0 / (112 * 112)
GLINT_LEVEL = 200
TEXTURE_FULL, TEXTURE_NONE = 22.0, 28.0


def _ramp(v, zero, one):
    return max(0.0, min(1.0, (v - zero) / (one - zero)))


def finder_confidence(area, circularity, contrast, dark_surround, texture, glint_distance, w, h):
    """How sure a blob is the pupil, 0..1, from its cues (each a 0..1 ramp, multiplied)."""
    return (_ramp(area, AREA_NONE * w * h, AREA_FULL * w * h) * _ramp(circularity, 0.30, 0.55) * _ramp(contrast, 15, 23)
            * min(_ramp(dark_surround, 0.05, 0), _ramp(texture, TEXTURE_NONE, TEXTURE_FULL)) * _ramp(glint_distance, 0.5, 1.0))


def find_pupil(gray):
    """The most confident pupil candidate in an 8-bit grey image over pupil.py's three dark levels (the first on a tie):
    {"x", "y", "diameter", "confidence"} in pixels of that image (centre of mass of the pixel indices), or None."""
    gray = np.ascontiguousarray(gray, np.uint8)
    h, w = gray.shape
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    lo = float(np.percentile(g, 0.5))
    glints = np.argwhere(gray >= GLINT_LEVEL)
    kernel = np.ones((3, 3), np.uint8)
    best = None
    for extra in (12, 20, 30):
        ith = int(math.floor(lo + extra))
        mask = np.where(g > ith, 0, 255).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for lab in range(1, n):
            x0, y0, bw, bh, area = (int(v) for v in stats[lab])
            if area < 25 or area > 0.05 * h * w:
                continue
            if x0 <= 1 or y0 <= 1 or x0 + bw >= w - 1 or y0 + bh >= h - 1:
                continue
            aspect, fill = min(bw, bh) / max(bw, bh), area / (bw * bh)
            if aspect < 0.55 or fill < 0.55:
                continue
            ys, xs = np.nonzero(labels[y0:y0 + bh, x0:x0 + bw] == lab)
            inner = float(g[ys + y0, xs + x0].astype(np.int64).sum()) / area
            # the ring: within 4 px (a 9x9 dilation) of the blob, not in it
            ax0, ay0, ax1, ay1 = max(0, x0 - 4), max(0, y0 - 4), min(w, x0 + bw + 4), min(h, y0 + bh + 4)
            blob = (labels[ay0:ay1, ax0:ax1] == lab).astype(np.uint8)
            ring = (cv2.dilate(blob, np.ones((9, 9), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0) & (blob == 0)
            gr = g[ay0:ay1, ax0:ax1][ring]
            outer = float(gr.astype(np.int64).sum()) / gr.size if gr.size else inner
            contrast = outer - inner
            if contrast < 15:
                continue
            cx, cy = (xs + x0).sum() / area, (ys + y0).sum() / area
            r = math.sqrt(area / math.pi)
            r0, r1 = r + 2, 2.5 * r + 4
            yy0, yy1 = max(0, int(math.floor(cy - r1))), min(h - 1, int(math.ceil(cy + r1)))
            xx0, xx1 = max(0, int(math.floor(cx - r1))), min(w - 1, int(math.ceil(cx + r1)))
            YY, XX = np.mgrid[yy0:yy1 + 1, xx0:xx1 + 1]
            d = np.sqrt((XX - cx) ** 2 + (YY - cy) ** 2)
            ann = (d >= r0) & (d <= r1)
            an = int(ann.sum())
            dark = int((g[yy0:yy1 + 1, xx0:xx1 + 1][ann] <= ith).sum())
            gi = gray.astype(np.int32)
            sub = gi[yy0:yy1 + 1, xx0:xx1 + 1]
            nonglint = ann & (sub < GLINT_LEVEL)
            tn = int(nonglint.sum())
            inner_px = nonglint & (XX < w - 1) & (YY < h - 1)
            ys2, xs2 = np.nonzero(inner_px)
            ys2, xs2 = ys2 + yy0, xs2 + xx0
            tex = float((np.abs(gi[ys2, xs2 + 1] - gi[ys2, xs2]) + np.abs(gi[ys2 + 1, xs2] - gi[ys2, xs2])).sum())
            if len(glints):
                nearest = math.sqrt(float(((glints[:, 1] - cx) ** 2 + (glints[:, 0] - cy) ** 2).min()))
            else:
                nearest = math.inf
            conf = finder_confidence(area, fill * aspect, contrast, dark / an if an else 0.0, tex / tn if tn else 0.0,
                                     nearest / r, w, h)
            if best is None or conf > best["confidence"]:
                best = {"x": float(cx), "y": float(cy), "diameter": 2.0 * r, "confidence": conf}
    return best


# ----------------------------------------------------------------------------------------------- hints
class MarkHint:
    """A guess at the pupil to show while marking, in camera pixels; r the image finder's radius (0 for the model)."""
    __slots__ = ("has", "x", "y", "r", "confidence")

    def __init__(self, has=False, x=0.0, y=0.0, r=0.0, confidence=0.0):
        self.has, self.x, self.y, self.r, self.confidence = has, x, y, r, confidence


NO_HINT = MarkHint()


def _crop_px(rect, width, height):
    def edge(v, n):
        return min(max(int(math.floor(v * n + 0.5)), 0), n)
    x0, y0 = min(edge(rect[0], width), width - 1), min(edge(rect[1], height), height - 1)
    x1, y1 = max(edge(rect[2], width), x0 + 1), max(edge(rect[3], height), y0 + 1)
    return x0, y0, x1 - x0, y1 - y0


def input_spec(model):
    """(input size, {eye: crop rect or None}) of the model's input as the live view shows it: a v3 model's crops when it is
    ready, else the whole frame at 112 (as Facet's EyeInputSpec.WholeFrame)."""
    meta = getattr(model, "meta", None) if model is not None and getattr(model, "ready", False) else None
    if not isinstance(meta, dict):
        return 112, {"left": None, "right": None}
    size = meta.get("input_size", 112)
    size = int(size) if isinstance(size, (int, float)) and not isinstance(size, bool) and 8 <= size <= 1024 else 112
    crop = meta.get("crop") if isinstance(meta.get("crop"), dict) else {}
    return size, {e: crop.get(e) if isinstance(crop.get(e), list) and len(crop.get(e)) == 4 else None for e in ("left", "right")}


def finder_hint(gray, right, model=None):
    """The image finder's best candidate (confident or not) on the model's input as the live view shows it (v3: the eye's
    crop; the right eye unmirrored), mapped back to camera pixels."""
    if gray is None:
        return NO_HINT
    size, crops = input_spec(model)
    h, w = gray.shape
    rect = crops["right" if right else "left"]
    cx, cy, cw, ch = _crop_px(rect, w, h) if rect is not None else (0, 0, w, h)
    img = cv2.resize(np.ascontiguousarray(gray[cy:cy + ch, cx:cx + cw]), (size, size), interpolation=cv2.INTER_AREA)
    f = find_pupil(img)
    if f is None:
        return NO_HINT
    x, y = cx + (f["x"] + 0.5) / size * cw, cy + (f["y"] + 0.5) / size * ch
    return MarkHint(True, x, y, f["diameter"] / 2 * cw / size, f["confidence"])


def model_hint(gray, right, model):
    """The model's own pupil (a model with the pupil output) in camera pixels, kept inside the frame; none without one."""
    if gray is None or model is None or not getattr(model, "ready", False):
        return NO_HINT
    eye = "right" if right else "left"
    raw = model.predict({"left": None if right else gray, "right": gray if right else None}).get(eye)
    if raw is None or raw.get("pupil") is None:
        return NO_HINT
    u, v, vis = raw["pupil"]
    h, w = gray.shape
    x, y = model.input_to_camera(eye, u, v, w, h)
    return MarkHint(True, max(0.0, min(w, x)), max(0.0, min(h, y)), 0.0, float(vis))


# ----------------------------------------------------------------------------------------------- marking one recording
PUPIL, IRIS, LIDS = "pupil", "iris", "lids"


def points_of(m, tool):
    """A tool's points in a mark: the pupil (one), the iris edge points, the outline's points; empty without."""
    if m is None:
        return []
    if tool == PUPIL:
        return [m.pupil] if m.pupil is not None else []
    return m.iris_points if tool == IRIS else m.outline


def _utcnow():
    return _dt.datetime.now(_dt.timezone.utc)


class MarkSession:
    """Marking one recording: the frames to mark (items), the one shown, and the marks, saved after every change and undoable
    one step at a time. Opens at the first frame not yet marked after the last marked one. A point is placed or moved as an
    edit (begin_edit, set_point as often as the mouse moves, end_edit), saved once at its end."""

    def __init__(self, folder, items, labels=None):
        self.folder = Path(folder)
        self.items = list(items)
        self.labels = labels if labels is not None else ManualLabels.load(folder)
        self._undo = []
        self._edit_item = self._edit_before = self._editing = None
        self._edited = False
        self.clock = _utcnow           # tests set it
        self.changed = []              # callbacks: the marks or the frame shown changed
        self.image_w = self.image_h = 0  # the camera frame's size, for the iris fit's largest radius
        self.save_error = None
        self.index = self.resume_index()

    def _changed(self):
        for fn in list(self.changed):
            fn()

    @property
    def current(self):
        return self.items[self.index] if 0 <= self.index < len(self.items) else None

    def mark_of(self, it):
        return None if it is None else self.labels.get(it.frame.frame_id, it.frame.eye_name)

    @property
    def current_mark(self):
        return self.mark_of(self.current)

    def _is_done(self, it):
        m = self.mark_of(it)
        return m is not None and m.done

    @property
    def marked(self):
        return sum(1 for it in self.items if self._is_done(it))

    @property
    def all_marked(self):
        return len(self.items) > 0 and self.marked == len(self.items)

    @property
    def progress_text(self):
        return f"{self.marked} of {len(self.items)} marked"

    @property
    def can_undo(self):
        return bool(self._undo)

    def resume_index(self):
        """The first unmarked frame after the last marked one (else the first unmarked; else the last)."""
        last = -1
        for i, it in enumerate(self.items):
            if self._is_done(it):
                last = i
        for i in range(last + 1, len(self.items)):
            if not self._is_done(self.items[i]):
                return i
        for i, it in enumerate(self.items):
            if not self._is_done(it):
                return i
        return max(0, len(self.items) - 1)

    def reorder(self, order, resume):
        """A new order of the same frames: resume goes to the first unmarked one, else the frame shown stays."""
        shown = self.current
        self.items = list(order)
        self.index = self.resume_index() if resume else max(0, self.items.index(shown) if shown in self.items else 0)
        self._changed()

    def go(self, i):
        if not self.items:
            return
        self.end_edit()
        self.index = max(0, min(len(self.items) - 1, i))
        self._changed()

    def next(self):
        self.go(self.index + 1)

    def previous(self):
        self.go(self.index - 1)

    skip = next

    @property
    def can_close_outline(self):
        m = self.current_mark
        return m is not None and not m.outline_closed and len(m.outline) >= 3

    def _stamp(self):
        return self.clock().astimezone(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _working(self):
        """This frame's mark to change: a copy of it, or a new visible one."""
        cur = self.current_mark
        if cur is not None:
            m = cur.clone()
        else:
            f = self.current.frame
            m = ManualMark(f.frame_id, f.eye_name, f.step_index, VISIBLE)
        m.time = self._stamp()
        return m

    def _refit(self, m):
        m.iris = fit_iris(m.iris_points, self.image_w, self.image_h)
        m.iris_r = m.iris.mean_r if m.iris is not None else None

    def _put(self, it, m):
        if m is None or m.is_empty:
            self.labels.remove(it.frame.frame_id, it.frame.eye_name)
        else:
            self.labels.set(m)

    def _apply(self, m):
        self.end_edit()
        it = self.current
        before = self.mark_of(it)
        self._undo.append((it, before.clone() if before is not None else None))
        self._put(it, m)
        self._save()

    def _save(self):
        try:
            self.labels.save()
            self.save_error = None
        except OSError as e:
            self.save_error = "Couldn't save your marks (" + str(e) + ")."
        self._changed()

    def begin_edit(self):
        """Starts changing this frame's points (a press); nothing is saved until end_edit."""
        self.end_edit()
        if self.current is None:
            return
        cur = self.current_mark
        self._edit_item, self._edit_before = self.current, (cur.clone() if cur is not None else None)
        self._editing, self._edited = self._working(), False

    def set_point(self, tool, index, x, y):
        """Puts point index of the tool's shape at (x, y), camera pixels; -1 adds one (the pupil has only index 0). A pupil makes
        the frame visible. The iris is fitted again. Shown at once, saved at end_edit. Returns the index."""
        if self._editing is None:
            self.begin_edit()
        if self._editing is None:
            return -1
        m, p = self._editing, [float(x), float(y)]
        if tool == PUPIL:
            m.pupil, m.state, index = p, VISIBLE, 0
        else:
            pts = m.iris_points if tool == IRIS else m.outline
            if index < 0 or index >= len(pts):
                pts.append(p)
                index = len(pts) - 1
            else:
                pts[index] = p
            if tool == IRIS:
                self._refit(m)
        self._edited = True
        self._put(self._edit_item, m)
        self._changed()
        return index

    def end_edit(self):
        """Ends an edit: saved as one undo step when it changed anything."""
        if self._editing is None:
            return
        it, before, changed = self._edit_item, self._edit_before, self._edited
        self._editing = self._edit_item = self._edit_before = None
        if not changed:
            return
        self._undo.append((it, before))
        self._save()

    def mark_pupil(self, x, y):
        self.begin_edit()
        self.set_point(PUPIL, 0, x, y)
        self.end_edit()

    def add_point(self, tool, x, y):
        self.begin_edit()
        self.set_point(tool, -1, x, y)
        self.end_edit()

    def move_point(self, tool, index, x, y):
        self.begin_edit()
        self.set_point(tool, index, x, y)
        self.end_edit()

    def close_outline(self):
        """Closes the open outline (3 points or more); False when there is none to close."""
        if not self.can_close_outline:
            return False
        m = self._working()
        m.outline_closed = True
        self._apply(m)
        return True

    def remove_last_point(self, tool):
        """Backspace: the tool's last point on this frame; without one, the last change (undo)."""
        if not points_of(self.current_mark, tool):
            return self.undo()
        m = self._working()
        if tool == PUPIL:
            m.pupil = None
        elif tool == IRIS:
            m.iris_points.pop()
            self._refit(m)
        else:
            m.outline.pop()
            m.outline_closed = False
        self._apply(m)
        return True

    def clear_shape(self, tool):
        """Delete: clears the tool's shape on this frame (the pupil; the iris points and fit; the outline and old lid points)."""
        cur = self.current_mark
        if cur is None:
            return False
        if tool == LIDS:
            anything = bool(cur.outline) or cur.lid_top is not None or cur.lid_bottom is not None
        elif tool == IRIS:
            anything = bool(cur.iris_points) or cur.iris_r is not None
        else:
            anything = cur.pupil is not None
        if not anything:
            return False
        m = self._working()
        if tool == PUPIL:
            m.pupil = None
        elif tool == IRIS:
            m.iris_points, m.iris, m.iris_r = [], None, None
        else:
            m.outline, m.outline_closed, m.lid_top, m.lid_bottom = [], False, None, None
        self._apply(m)
        return True

    def copy_from_previous(self):
        """K: the iris points and outline of the nearest earlier frame in the list of the same eye that has either, onto this
        frame (its pupil stays). The item copied from, or None."""
        it = self.current
        if it is None:
            return None
        for i in range(self.index - 1, -1, -1):
            src_item = self.items[i]
            src = self.mark_of(src_item)
            if src_item.frame.eye != it.frame.eye or src is None or (not src.iris_points and not src.outline):
                continue
            m = self._working()
            m.iris_points = [list(p) for p in src.iris_points]
            self._refit(m)
            m.outline = [list(p) for p in src.outline]
            m.outline_closed = src.outline_closed
            self._apply(m)
            return src_item
        return None

    def mark_state(self, state):
        """Closed or not visible, then the next frame: the pupil goes, the outline stays; closed also clears the iris."""
        if self.current is None:
            return
        m = self._working()
        m.state, m.pupil = state, None
        if state == CLOSED:
            m.iris_points, m.iris, m.iris_r = [], None, None
        self._apply(m)
        self.next()

    def accept(self, h):
        """A hint taken as the pupil centre."""
        if h is not None and h.has:
            self.mark_pupil(h.x, h.y)

    def undo(self):
        """Takes back the last change and shows its frame."""
        self.end_edit()
        if not self._undo:
            return False
        it, before = self._undo.pop()
        self._put(it, before)
        if it in self.items:
            self.index = self.items.index(it)
        self._save()
        return True


def _f1(v):
    return f"{v:.1f}"


def tool_status(m, tool):
    """What the tool shows and what the next click does, in a line."""
    if tool == PUPIL:
        if m is None or m.pupil is None:
            if m is not None and m.state == CLOSED:
                return "Pupil: marked closed. Click the pupil's centre if it shows."
            if m is not None and m.state == NOT_VISIBLE:
                return "Pupil: marked not visible. Click its centre if it shows."
            return "Pupil: click its centre."
        return f"Pupil: at {_f1(m.pupil[0])}, {_f1(m.pupil[1])}. Click elsewhere or drag it to move it."
    if tool == IRIS:
        n = len(m.iris_points) if m is not None else 0
        if n == 0:
            return "Iris: click points on its visible edge, all around where you can see it."
        pts = f"{n} point" if n == 1 else f"{n} points"
        if n < CIRCLE_POINTS:
            return f"Iris: {pts}, click at least {CIRCLE_POINTS} around the edge."
        f = m.iris
        if f is None:
            return f"Iris: {pts}, points don't fit a circle yet. Move them or add more around the edge."
        shape = f"ellipse {_f1(2 * f.rx)} × {_f1(2 * f.ry)} px" if f.ellipse else f"circle, radius {_f1(f.rx)} px"
        return f"Iris: {pts}, click more around the edge ({shape}). Drag a point to move it."
    n = len(m.outline) if m is not None else 0
    if n == 0:
        return "Lids: click around the eye opening, along the upper lid and back along the lower lid."
    pts = f"{n} point" if n == 1 else f"{n} points"
    if m.outline_closed:
        return f"Lids: outline closed, {pts}. Drag points to adjust, Delete to start again."
    return f"Lids: {pts}, click the next one" + ("; Enter or a click on the first point closes the outline." if n >= 3 else ".")


def mark_summary(m):
    """What this frame holds, in a line."""
    if m is None:
        return "Not marked yet."
    parts = []
    if m.state == CLOSED:
        parts.append("closed")
    elif m.state == NOT_VISIBLE:
        parts.append("pupil not visible")
    elif m.pupil is not None:
        parts.append(f"pupil at {_f1(m.pupil[0])}, {_f1(m.pupil[1])}")
    else:
        parts.append("no pupil yet")
    n = len(m.iris_points)
    if m.iris is not None:
        f = m.iris
        parts.append((f"iris ellipse {_f1(2 * f.rx)} × {_f1(2 * f.ry)}" if f.ellipse else f"iris circle, radius {_f1(f.rx)}")
                     + f" px from {n} points")
    elif n:
        parts.append(f"iris {n} point{'' if n == 1 else 's'}, not fitted yet")
    elif m.iris_r is not None:
        parts.append(f"iris radius {_f1(m.iris_r)} px")
    if m.outline:
        parts.append("eye outline " + ("closed, " if m.outline_closed else "open, ") + f"{len(m.outline)} points")
    if m.lid_top is not None or m.lid_bottom is not None:
        parts.append("lid points")
    return "Marked: " + ", ".join(parts) + "."
