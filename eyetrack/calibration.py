"""Per-eye calibration (models/calibration.json): the gaze correction, the eyelid curve and what the calibration
sections measure.

Ported from Facet's eye tracking (app/Eye/EyeCalibration.cs).

The file keeps this app's original keys (per eye "A", "open_ref", "closed_ref"), so a calibration.json from an older
version loads unchanged, plus Facet's section keys: per eye "half_ref", "quarter_ref", "three_quarter_ref",
"offset_deg", "wink_dip", "blink_close_below", "blink_drop", "squint_max", "wide_max", "squint_open",
"squint_neutral", "wide_neutral"; at the top "blink_pair_ms", "blink_other_open", "wink_other_open", "gaze_centre"
and "sections" (when each section was last done). A key not measured is not written and changes nothing. Keys this
module does not know are kept when the file is saved again.
"""
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np

NAN = float("nan")
EYES = ("left", "right")

# The closure (0 open .. 1 shut) of the winking eye at each wink_dip value.
WINK_DIP_AT = (0.2, 0.4, 0.6, 0.8, 1.0)
# A squint floors the eye's openness at this much at least (the blink latch's quick-drop rule needs under 0.6).
SQUINT_FLOOR_MIN = 0.6
# The wink guard starts for an eye still reading at least this open when the other eye's blink condition is met
# (without the blink section's own value).
WINK_OPEN_ABOVE_DEFAULT = 0.65

# Calibration section ids (Facet's EyeSections).
SECTION_LIDS = "lids"
SECTION_LID_LEVELS = "lid_levels"
SECTION_WINKS = "winks"
SECTION_BLINK = "blink"
SECTION_SQUINT_WIDE = "squint_wide"
SECTION_GAZE = "gaze"          # the quick calibration
SECTION_RECENTRE = "recentre"
SECTION_NEUTRAL = "neutral"

_EYE_KEYS = ("A", "open_ref", "closed_ref", "half_ref", "quarter_ref", "three_quarter_ref", "offset_deg", "wink_dip",
             "blink_close_below", "blink_drop", "squint_max", "wide_max", "squint_open", "squint_neutral", "wide_neutral")
_TOP_KEYS = ("left", "right", "blink_pair_ms", "blink_other_open", "wink_other_open", "gaze_centre", "sections")
_DATE_FMT = "%Y-%m-%dT%H:%M:%S"


def _isnan(v):
    return v != v


def _clamp(v, lo, hi):
    return min(hi, max(lo, v))


def _ix(eye):
    return eye if isinstance(eye, int) else EYES.index(eye)


def identity():
    """Row-major 2x3: a00 a01 a02 a10 a11 a12."""
    return [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def median(values):
    """numpy.median: the middle value, or the mean of the two middle ones."""
    s = sorted(float(v) for v in values)
    n = len(s)
    return s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2


class EyeCal:
    """One eye's calibration."""

    def __init__(self):
        self.A = identity()
        self.open_ref, self.closed_ref = 1.0, 0.0
        # raw openness half-closed: the openness curve's middle point (0.5); NaN = a straight line from closed to open
        self.half_ref = NAN
        # raw openness a quarter and three-quarters open (the In-between eyelids section); NaN = not measured
        self.quarter_ref = self.three_quarter_ref = NAN
        # Recentre: degrees added after A
        self.offset_yaw = self.offset_pitch = 0.0
        # how far this eye's raw openness drops below open_ref while the other eye winks, at the winking eye's closure
        # WINK_DIP_AT; None = not measured (no wink guard for this eye)
        self.wink_dip = None
        # this eye's blink thresholds in calibrated openness; NaN = the config's
        self.blink_close_below = self.blink_drop = NAN
        # raw squint and wide at their most, and the raw openness while squinting; NaN = not measured
        self.squint_max = self.wide_max = self.squint_open = NAN
        # raw squint and wide with the eyes relaxed: they send 0 there
        self.squint_neutral = self.wide_neutral = 0.0
        self.extra = {}

    def clone(self):
        e = EyeCal()
        e.__dict__.update(self.__dict__)
        e.A = list(self.A)
        e.wink_dip = list(self.wink_dip) if self.wink_dip is not None else None
        e.extra = dict(self.extra)
        return e

    def map(self, o):
        """Raw openness to calibrated (1 = relaxed open, 0 = gently closed): a straight line from closed_ref to open_ref,
        or through the measured in-between points (a quarter, half and three-quarters open), each used only when it reads
        more than 0.05 above the last point used and 0.05 under open, so the curve always rises. Past either end the
        nearest line goes on."""
        lo, hi = self.closed_ref, self.open_ref
        if hi - lo < 0.2:
            return o
        r0, l0 = lo, 0.0
        for i, r in enumerate((self.quarter_ref, self.half_ref, self.three_quarter_ref)):
            lv = 0.25 * (i + 1)
            if _isnan(r) or r <= r0 + 0.05 or r >= hi - 0.05:
                continue
            if o <= r:
                return l0 + (lv - l0) * (o - r0) / (r - r0)
            r0, l0 = r, lv
        return l0 + (1 - l0) * (o - r0) / (hi - r0)

    def dip_at(self, c):
        """The wink dip at the winking eye's closure c (0..1), between the measured points; NaN when not measured."""
        d = self.wink_dip
        if d is None or len(d) != len(WINK_DIP_AT):
            return NAN
        if c <= 0:
            return 0.0
        if c <= WINK_DIP_AT[0]:
            return d[0] * c / WINK_DIP_AT[0]
        for i in range(1, len(WINK_DIP_AT)):
            if c <= WINK_DIP_AT[i]:
                return d[i - 1] + (d[i] - d[i - 1]) * (c - WINK_DIP_AT[i - 1]) / (WINK_DIP_AT[i] - WINK_DIP_AT[i - 1])
        return d[-1]

    @staticmethod
    def scale(v, neutral, most):
        """Raw squint or wide to what is sent: 0 at the neutral, 1 at the measured most (1 when not measured), never
        under 0."""
        top = 1.0 if _isnan(most) else most
        span = top - neutral
        if span < 0.05:
            return max(0.0, v - neutral)
        return max(0.0, (v - neutral) / span)


class EyeCalibration:
    """Per-eye affine gaze correction [yaw', pitch'] = A . [yaw, pitch, 1] plus the recentre offset, the eyelid curve and
    the sections' measurements. eyes[0] is the left eye, eyes[1] the right."""

    def __init__(self):
        self.eyes = [EyeCal(), EyeCal()]
        # the user's blink pairing window; NaN = the config's blink_pair_ms
        self.blink_pair_ms = NAN
        # how open the other eye still reads when the first eye's blink latches: in the user's blinks (90th percentile)
        # and in the user's winks (the lowest); NaN = not measured
        self.blink_other_open = self.wink_other_open = NAN
        # where the gaze sits on average while aligned (degrees, both eyes as one), learned by the auto-align after a
        # Recentre or quick calibration; NaN = not learned yet
        self.centre_yaw = self.centre_pitch = NAN
        # section id -> when it was last done (local time, ISO 8601)
        self.sections = {}
        self.extra = {}

    # ------------------------------------------------------------------ values
    @property
    def wink_open_above(self):
        """The wink guard starts only for an eye reading at least this open when the other eye's blink condition is met:
        above how open the trailing eye of the user's blinks reads, below how open the open eye of the user's winks
        reads. When the two overlap, blinks win."""
        b, w, d = self.blink_other_open, self.wink_other_open, WINK_OPEN_ABOVE_DEFAULT
        lo = NAN if _isnan(b) else b + 0.05
        hi = NAN if _isnan(w) else w - 0.03
        if _isnan(lo) and _isnan(hi):
            v = d
        elif _isnan(hi):
            v = max(d, lo)
        elif _isnan(lo):
            v = min(d, hi)
        else:
            v = (lo + hi) / 2 if lo <= hi else lo
        return _clamp(v, 0.5, 0.9)

    def clone(self):
        c = EyeCalibration()
        c.eyes = [e.clone() for e in self.eyes]
        c.blink_pair_ms, c.blink_other_open, c.wink_other_open = self.blink_pair_ms, self.blink_other_open, self.wink_other_open
        c.centre_yaw, c.centre_pitch = self.centre_yaw, self.centre_pitch
        c.sections = dict(self.sections)
        c.extra = dict(self.extra)
        return c

    def done(self, section):
        """When section was last done (datetime); None when never."""
        s = self.sections.get(section)
        if not isinstance(s, str):
            return None
        try:
            return datetime.fromisoformat(s)
        except ValueError:
            return None

    def mark_done(self, section, when=None):
        self.sections[section] = (when or datetime.now()).strftime(_DATE_FMT)

    def take_quick(self, fit):
        """A quick calibration's fit taken in: each eye's affine (the recentre offset goes back to 0: the fit already
        centres), and its eyelid references unless the "Eyes open and closed" section measured them."""
        lids = self.done(SECTION_LIDS) is not None
        for d, f in zip(self.eyes, fit.eyes):
            d.A = list(f.A)
            d.offset_yaw = d.offset_pitch = 0.0
            if not lids:
                d.open_ref, d.closed_ref, d.half_ref = f.open_ref, f.closed_ref, NAN

    def gaze(self, eye, yaw, pitch):
        d = self.eyes[_ix(eye)]
        A = d.A
        return (A[0] * yaw + A[1] * pitch + A[2] + d.offset_yaw,
                A[3] * yaw + A[4] * pitch + A[5] + d.offset_pitch)

    def openness(self, eye, o):
        return self.eyes[_ix(eye)].map(o)

    def apply(self, eye, r):
        """One eye's raw prediction (Predictor.predict's per-eye dict) to the calibrated one: gaze through A plus the
        offset, the openness curve, squint and wide from their neutral to their most, and a squint that no longer reads
        as closed (while the squint is strong and the eye reads nearer the measured squint openness than shut, the
        openness is at least the measured squint openness and SQUINT_FLOOR_MIN). None when r is None."""
        if r is None:
            return None
        d = self.eyes[_ix(eye)]
        y, p = self.gaze(eye, r["yaw"], r["pitch"])
        raw_open = r["open"]
        op = d.map(raw_open)
        sq = EyeCal.scale(r.get("squint", 0.0), d.squint_neutral, d.squint_max)
        wd = EyeCal.scale(r.get("wide", 0.0), d.wide_neutral, d.wide_max)
        if not _isnan(d.squint_open) and sq > 0.25 and raw_open >= d.closed_ref + 0.5 * (d.squint_open - d.closed_ref):
            floor = min(1.0, max(SQUINT_FLOOR_MIN, d.map(d.squint_open))) * min(1.0, (sq - 0.25) / 0.25)
            if op < floor:
                op = floor
        out = dict(r)
        out.update(yaw=y, pitch=p, open=op, squint=sq, wide=wd,
                   brow_up=r.get("brow_up", 0.0), brow_down=r.get("brow_down", 0.0))
        return out

    def wink_floor(self, eye, other_closure):
        """The lowest calibrated openness at which this eye still counts as open while the other eye is closed by
        other_closure (its measured wink dip under its open reference, through its openness curve); NaN when not
        measured."""
        d = self.eyes[_ix(eye)]
        dip = d.dip_at(other_closure)
        return NAN if _isnan(dip) else d.map(d.open_ref - dip)

    # ------------------------------------------------------------------ fitting
    @staticmethod
    def fit(pred, truth):
        """(yaw, pitch) pairs, model vs truth, to a 2x3 affine (row-major list of 6). 0 points = identity, 1-2 = offset
        only, 3 or more = least squares, then the diagonal clamped to 0.6..1.6 and the cross terms to +-0.3."""
        n = len(pred)
        if n == 0:
            return identity()
        P, T = np.asarray(pred, float).reshape(n, 2), np.asarray(truth, float).reshape(n, 2)

        def offset():
            o = (T - P).mean(0)
            return [1.0, 0.0, float(o[0]), 0.0, 1.0, float(o[1])]
        if n < 3:
            return offset()
        X = np.hstack([P, np.ones((n, 1))])
        if np.linalg.matrix_rank(X) < 3:   # all points on one line: keep the offset
            return offset()
        W, *_ = np.linalg.lstsq(X, T, rcond=None)
        A = [float(W[0, 0]), float(W[1, 0]), float(W[2, 0]), float(W[0, 1]), float(W[1, 1]), float(W[2, 1])]
        A[0], A[4] = _clamp(A[0], 0.6, 1.6), _clamp(A[4], 0.6, 1.6)
        A[1], A[3] = _clamp(A[1], -0.3, 0.3), _clamp(A[3], -0.3, 0.3)
        return A

    @staticmethod
    def lid_refs(open_values, closed_values):
        """The quick calibration's eyelid references from raw openness while looking at the dots and while the eyes were
        closed: medians; a closed reading above 0.35 counts as 0, and a span under 0.3 resets to (1, 0)."""
        o = median(open_values) if len(open_values) else 1.0
        c = median(closed_values) if len(closed_values) else 0.0
        if c > 0.35:
            c = 0.0
        if o - c < 0.3:
            o, c = 1.0, 0.0
        return o, c

    # ------------------------------------------------------------------ file
    @classmethod
    def load(cls, path):
        """Identity when the file is missing or unreadable. An eye missing from the file keeps the identity."""
        c = cls()
        try:
            root = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return c
        if isinstance(root, dict):
            c.read(root)
        return c

    def read(self, root):
        def num(d, k, fallback):
            v = d.get(k)
            if v is None:
                return fallback
            if isinstance(v, (list, dict)):
                raise TypeError(k)
            return float(v)

        def arr(v, n):
            if not isinstance(v, list) or len(v) != n:
                return None
            return [float(x) for x in v]

        for e, name in enumerate(EYES):
            d = root.get(name)
            if not isinstance(d, dict):
                continue
            eye = EyeCal()
            try:
                a = d.get("A")
                if isinstance(a, list) and len(a) == 2 and all(isinstance(r, list) and len(r) == 3 for r in a):
                    eye.A = [float(a[r][k]) for r in range(2) for k in range(3)]
                eye.open_ref = num(d, "open_ref", 1.0)
                eye.closed_ref = num(d, "closed_ref", 0.0)
                eye.half_ref = num(d, "half_ref", NAN)
                eye.quarter_ref = num(d, "quarter_ref", NAN)
                eye.three_quarter_ref = num(d, "three_quarter_ref", NAN)
                off = arr(d.get("offset_deg"), 2)
                if off:
                    eye.offset_yaw, eye.offset_pitch = off
                if "wink_dip" in d:
                    eye.wink_dip = arr(d["wink_dip"], len(WINK_DIP_AT))
                eye.blink_close_below = num(d, "blink_close_below", NAN)
                eye.blink_drop = num(d, "blink_drop", NAN)
                eye.squint_max = num(d, "squint_max", NAN)
                eye.wide_max = num(d, "wide_max", NAN)
                eye.squint_open = num(d, "squint_open", NAN)
                eye.squint_neutral = num(d, "squint_neutral", 0.0)
                eye.wide_neutral = num(d, "wide_neutral", 0.0)
            except (TypeError, ValueError):
                continue
            eye.extra = {k: v for k, v in d.items() if k not in _EYE_KEYS}
            self.eyes[e] = eye
        try:
            self.blink_pair_ms = num(root, "blink_pair_ms", NAN)
            self.blink_other_open = num(root, "blink_other_open", NAN)
            self.wink_other_open = num(root, "wink_other_open", NAN)
        except (TypeError, ValueError):
            pass
        try:
            gc = arr(root.get("gaze_centre"), 2)
            if gc:
                self.centre_yaw, self.centre_pitch = gc
        except (TypeError, ValueError):
            pass
        s = root.get("sections")
        if isinstance(s, dict):
            self.sections.update({k: v for k, v in s.items() if isinstance(v, str)})
        self.extra = {k: v for k, v in root.items() if k not in _TOP_KEYS}

    def to_dict(self):
        """The file's content (no NaN: an unmeasured key is left out)."""
        def eye_dict(e):
            d = {"A": [list(e.A[0:3]), list(e.A[3:6])], "open_ref": e.open_ref, "closed_ref": e.closed_ref}

            def opt(k, v):
                if not _isnan(v):
                    d[k] = v
            opt("half_ref", e.half_ref)
            opt("quarter_ref", e.quarter_ref)
            opt("three_quarter_ref", e.three_quarter_ref)
            if e.offset_yaw != 0 or e.offset_pitch != 0:
                d["offset_deg"] = [e.offset_yaw, e.offset_pitch]
            if e.wink_dip is not None:
                d["wink_dip"] = list(e.wink_dip)
            opt("blink_close_below", e.blink_close_below)
            opt("blink_drop", e.blink_drop)
            opt("squint_max", e.squint_max)
            opt("wide_max", e.wide_max)
            opt("squint_open", e.squint_open)
            if e.squint_neutral != 0:
                opt("squint_neutral", e.squint_neutral)
            if e.wide_neutral != 0:
                opt("wide_neutral", e.wide_neutral)
            d.update(e.extra)
            return d

        top = {"left": eye_dict(self.eyes[0]), "right": eye_dict(self.eyes[1])}
        for k, v in (("blink_pair_ms", self.blink_pair_ms), ("blink_other_open", self.blink_other_open),
                     ("wink_other_open", self.wink_other_open)):
            if not _isnan(v):
                top[k] = v
        if not (_isnan(self.centre_yaw) or _isnan(self.centre_pitch)):
            top["gaze_centre"] = [self.centre_yaw, self.centre_pitch]
        if self.sections:
            top["sections"] = {k: self.sections[k] for k in sorted(self.sections)}
        top.update(self.extra)
        return top

    def save(self, path):
        """Atomic write (a .tmp file, then replaced), so a reader never sees half a file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False), encoding="utf-8")
        os.replace(tmp, path)
