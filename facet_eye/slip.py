# Dream Air Eye Tracking: headset slip following, for the trainer and live tracking (developed in Facet's eye tracking).
# Ported from Facet's eye tracking (payload/eye/tools/facet_eye/slip.py). The app imports this file: never import torch or onnx here.
"""Headset slip: where the face sits in each eye camera's picture compared with where it sat in training, so the eye crop
can follow it (cv2 and numpy only; live tracking in eyetrack/live.py uses SlipFollower).

A slip moves the face in the picture while the camera-fixed parts stay put (the LED reflections, the lens housing), and
the model fails once the eye is more than about 5 px (of 200) from where it learned it. Measured on the user's
recordings with known shifts: a crop that follows the true shift gives the accuracy back (0.3-1.2 deg instead of up to
12 deg at 20 px).

The measure: the mean of the open-eye frames of the last half second, as gradient magnitude (blurred, the camera-fixed
bright spots left out), is searched for a central patch of the reference (normalised cross-correlation, TM_CCOEFF_NORMED,
sub-pixel by a parabola through the peak). On the user's frames with known shifts it is right to about 1 px (worst 2-4
px) from 10 frames on. The follower takes the median of the last few measures, moves the crop toward it at a limited
speed past a small deadband, and never further than the patch's border (20 % of the frame).

The reference is the trainer's (model_meta.json "slip_reference": every recording lined up to it before training, so
the crop that follows it shows the eye where the model learned it), or one taken live at a calibration for older models.
"""
import base64
import math

import cv2
import numpy as np

SAT = 200.0            # a mean brightness above this is a camera-fixed bright spot (the LED reflections): left out
SAT_GROW = 5           # ... and this many pixels around it (dilation kernel size)
BLUR = 1.5             # Gaussian sigma before and after the gradient
BORDER_FRAC = 0.2      # the reference patch leaves out this much of each side: the largest slip that can be measured
OPEN_MIN = 0.6         # frames with the eye at least this open are used (lids and blinks change the picture)
WINDOW_S = 0.5         # one measure per this long ...
MIN_FRAMES = 10        # ... from at least this many open frames
PEAK_MIN = 0.5         # a match below this is no match (eye hidden, headset off)
KEEP = 5               # the follower's target: the median of this many accepted measures
DEADBAND_PX = 1.5      # the crop moves only when the target is this far from it ...
RATE_PX_S = 15.0       # ... at most this fast
CAPTURE_FRAMES = 120   # a live reference: the mean of this many open frames
REF_FORMAT = "facet-slip-ref-1"


def border(width, height):
    return int(round(BORDER_FRAC * min(width, height)))


def bright_mask(mean):
    """Camera-fixed bright spots of a mean picture (float or uint8 H x W) -> bool H x W."""
    m = (np.asarray(mean, np.float32) > SAT).astype(np.uint8)
    return cv2.dilate(m, np.ones((SAT_GROW, SAT_GROW), np.uint8)).astype(bool)


def prep(mean, mask):
    """A mean picture -> the gradient magnitude the match uses (float32), zero on the bright spots."""
    m = cv2.GaussianBlur(np.asarray(mean, np.float32), (0, 0), BLUR, borderType=cv2.BORDER_REFLECT_101)
    gx = cv2.Sobel(m, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(m, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    g = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), BLUR, borderType=cv2.BORDER_REFLECT_101)
    g[mask] = 0.0
    return g


def _parabola(a, b, c):
    d = a - 2.0 * b + c
    return 0.0 if abs(d) < 1e-9 else max(-0.5, min(0.5, 0.5 * (a - c) / d))


class Reference:
    """Where the face sat: one eye's mean open-eye picture (uint8), its bright spots and the patch the match searches for."""

    def __init__(self, mean_u8):
        g = np.asarray(mean_u8)
        self.gray = np.ascontiguousarray(g if g.dtype == np.uint8 else np.clip(g.astype(np.float32) + 0.5, 0, 255).astype(np.uint8))
        h, w = self.gray.shape
        self.b = border(w, h)
        self.mask = bright_mask(self.gray)
        self.grad = prep(self.gray, self.mask)
        self.patch = np.ascontiguousarray(self.grad[self.b:h - self.b, self.b:w - self.b])

    @property
    def shape(self):
        return self.gray.shape

    def measure(self, mean):
        """(dx, dy, peak): how far the face in `mean` (a picture of this size) sits from the reference, camera px
        (+x right, +y down); peak is the normalised correlation (1 = the same picture)."""
        g = prep(mean, self.mask)       # the camera-fixed spots stay where the reference has them
        res = cv2.matchTemplate(g, self.patch, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (x, y) = cv2.minMaxLoc(res)
        dx = _parabola(res[y, x - 1], res[y, x], res[y, x + 1]) if 0 < x < res.shape[1] - 1 else 0.0
        dy = _parabola(res[y - 1, x], res[y, x], res[y + 1, x]) if 0 < y < res.shape[0] - 1 else 0.0
        return float(x + dx - self.b), float(y + dy - self.b), float(peak)

    def to_json(self):
        h, w = self.gray.shape
        return {"format": REF_FORMAT, "width": w, "height": h, "gray": base64.b64encode(self.gray.tobytes()).decode("ascii")}

    @classmethod
    def from_json(cls, d):
        """None when d isn't a reference this code reads."""
        try:
            if d.get("format") != REF_FORMAT:
                return None
            w, h = int(d["width"]), int(d["height"])
            px = np.frombuffer(base64.b64decode(d["gray"]), np.uint8)
            return cls(px.reshape(h, w).copy()) if px.size == w * h and min(w, h) >= 20 else None
        except (KeyError, TypeError, ValueError, AttributeError):
            return None


def shift(gray, dx, dy):
    """The picture moved by (dx, dy) whole pixels, the edges repeated (how a crop beyond the frame is filled)."""
    dx, dy = int(round(dx)), int(round(dy))
    if dx == 0 and dy == 0:
        return gray
    h, w = gray.shape
    pad = max(abs(dx), abs(dy))
    big = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    return np.ascontiguousarray(big[pad - dy:pad - dy + h, pad - dx:pad - dx + w])


class SlipFollower:
    """One eye: feed every camera frame with the eye's openness; `offset` is where the crop should move (camera px,
    whole pixels). Without a reference it takes one live when asked (`capture`), and follows from there."""

    def __init__(self, reference=None, max_px=None):
        self.reference = reference
        self.max_px = max_px
        self.offset_x = self.offset_y = 0.0
        self.target = None
        self.peak = float("nan")
        self.measures = []
        self._sum = None
        self._n = 0
        self._t0 = None
        self._t_last = None
        self._capture = None        # [sum, n] while taking a live reference
        self.trained = reference is not None

    # ------------------------------------------------------------------ state
    @property
    def offset(self):
        return int(round(self.offset_x)), int(round(self.offset_y))

    @property
    def state(self):
        if self._capture is not None:
            return "capturing"
        return "following" if self.reference is not None else "no reference"

    def capture(self):
        """Take a new live reference from the next open frames (a calibration: where the headset sits now is right).
        A trained reference is kept: it says where the model learned the eye."""
        if self.trained:
            return
        self._capture = [None, 0]

    def reset(self):
        self.offset_x = self.offset_y = 0.0
        self.target = None
        self.measures.clear()
        self._sum, self._n, self._t0 = None, 0, None

    # ------------------------------------------------------------------ frames
    def feed(self, gray, openness, t):
        """gray: the camera frame (uint8 H x W); openness: the eye's openness now (None when not known); t: seconds."""
        dt = 0.0 if self._t_last is None else max(0.0, min(0.5, t - self._t_last))
        self._t_last = t
        self._step(dt)
        if gray is None or openness is None or not openness >= OPEN_MIN:
            return
        if self._capture is not None:
            self._feed_capture(gray)
            return
        if self.reference is None or gray.shape != self.reference.shape:
            return
        if self._sum is None:
            self._sum, self._n, self._t0 = np.zeros(gray.shape, np.float32), 0, t
        self._sum += gray
        self._n += 1
        if t - self._t0 >= WINDOW_S:
            if self._n >= MIN_FRAMES:
                self._measure(self._sum / self._n)
            self._sum, self._n, self._t0 = None, 0, None

    def _feed_capture(self, gray):
        c = self._capture
        if c[0] is None or c[0].shape != gray.shape:
            c[0], c[1] = np.zeros(gray.shape, np.float32), 0
        c[0] += gray
        c[1] += 1
        if c[1] >= CAPTURE_FRAMES:
            self.reference = Reference(c[0] / c[1])
            self._capture = None
            self.reset()

    def _measure(self, mean):
        dx, dy, peak = self.reference.measure(mean)
        self.peak = peak
        if peak < PEAK_MIN:
            return
        self.measures.append((dx, dy))
        del self.measures[:-KEEP]
        tx = float(np.median([m[0] for m in self.measures]))
        ty = float(np.median([m[1] for m in self.measures]))
        lim = self.max_px if self.max_px is not None else self.reference.b
        self.target = (max(-lim, min(lim, tx)), max(-lim, min(lim, ty)))

    def _step(self, dt):
        if self.target is None or dt <= 0:
            return
        ex, ey = self.target[0] - self.offset_x, self.target[1] - self.offset_y
        dist = math.hypot(ex, ey)
        if dist <= DEADBAND_PX:
            return
        k = min(1.0, RATE_PX_S * dt / dist)
        self.offset_x += ex * k
        self.offset_y += ey * k


# ----------------------------------------------------------------------------------------------- training
def open_rows(session, eye, labels, n):
    """Up to n rows of one eye with the eye fully open (by its labels), spread over the recording."""
    from .data import OPEN
    rows = [r for r, y in zip(session.rows, labels) if r["eye"] == eye and r.get("settle") != "1"
            and y is not None and y[OPEN] >= 0.9]
    return rows[:: max(1, len(rows) // n)] if rows else []


def session_means(sessions, n=300, log=print):
    """{session name: {eye: mean open-eye picture (float32)}} (eyes without enough open frames left out)."""
    out = {}
    for s in sessions:
        labels = [s.label(r, {}) for r in s.rows]
        for eye in ("left", "right"):
            rows = open_rows(s, eye, labels, n)
            frames = [f for f in s.decode(rows) if f is not None] if len(rows) >= 20 else []
            shapes = {f.shape for f in frames}
            if len(frames) >= 20 and len(shapes) == 1:
                out.setdefault(s.name, {})[eye] = np.mean([f.astype(np.float32) for f in frames], 0)
    return out


def align_sessions(sessions, log=print):
    """Lines every recording up to one reference per eye: ({eye: Reference}, {session name: {eye: (dx, dy)}}), the
    offset being how far that recording's face sits from the reference (the crop is moved by it). The reference is the
    biggest recording's picture, then the mean of all of them lined up to it, measured again."""
    means = session_means(sessions, log=log)
    refs, offsets = {}, {}
    for eye in ("left", "right"):
        have = [(s, means[s.name][eye]) for s in sessions if eye in means.get(s.name, {})]
        if not have:
            continue
        shape = max({m.shape for _, m in have}, key=lambda sh: sum(m.shape == sh for _, m in have))
        have = [(s, m) for s, m in have if m.shape == shape]
        first = max(have, key=lambda sm: len(sm[0].rows))[1]
        ref = Reference(first)
        for _ in range(2):
            got = {s.name: ref.measure(m) for s, m in have}
            good = [(s, m) for s, m in have if got[s.name][2] >= PEAK_MIN]
            if not good:
                break
            ref = Reference(np.mean([shift(np.clip(m, 0, 255).astype(np.uint8), -got[s.name][0], -got[s.name][1])
                                     .astype(np.float32) for s, m in good], 0))
        refs[eye] = ref
        for s, m in have:
            dx, dy, peak = ref.measure(m)
            if peak >= PEAK_MIN:
                offsets.setdefault(s.name, {})[eye] = (int(round(dx)), int(round(dy)))
            log(f"Slip: {s.name} {eye}: the face sits {dx:+.1f}, {dy:+.1f} px from the reference (match {peak:.2f})"
                + ("" if peak >= PEAK_MIN else ", not lined up"))
    return refs, offsets
