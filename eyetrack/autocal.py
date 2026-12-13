"""Things that keep live tracking right while you play, without you doing anything.

AutoLids     keeps learning what "fully open" looks like for you right now (headset position)
AutoAlign    keeps the gaze aligned as the headset is taken off and put back on, or slips
SlipDetector notices when the headset has moved on your face (compares the camera picture
             to the one taken at calibration) and asks for a quick calibration

AutoLids and AutoAlign are ported from Facet's eye tracking (app/Eye/EyeFilters.cs AutoLids,
app/Eye/EyeAutoAlign.cs).
"""
from collections import deque

import cv2
import numpy as np


class AutoLids:
    """Keeps learning what "fully open" reads as for this user. A 120 s window of raw openness per eye; every 10 s, with
    at least 600 samples of which at least 300 above 0.5, open_ref moves 15 % toward the 80th percentile of the open
    ones (clamped to 0.7..1.15). In memory only."""

    def __init__(self, calibration, window_s=120.0):
        self.calibration = calibration
        self.window_s = window_s
        self.samples = (deque(), deque())
        self.last_update = 0.0

    def feed(self, open_left, open_right, t):
        """Raw (uncalibrated) openness of the eyes present this frame; None = eye absent."""
        for e, v in enumerate((open_left, open_right)):
            if v is None:
                continue
            q = self.samples[e]
            q.append((t, v))
            while q and t - q[0][0] > self.window_s:
                q.popleft()
        if t - self.last_update < 10.0:
            return
        self.last_update = t
        for e, q in enumerate(self.samples):
            if len(q) < 600:
                continue
            vals = np.fromiter((v for _, v in q), float, len(q))
            opened = vals[vals > 0.5]
            if len(opened) < 300:
                continue
            target = float(np.clip(np.percentile(opened, 80), 0.7, 1.15))
            d = self.calibration.eyes[e]
            d.open_ref = d.open_ref + 0.15 * (target - d.open_ref)


class AutoAlign:
    """Keeps the gaze aligned by itself as the headset is taken off and put back on, or slips. Over a few minutes, where
    your gaze sits on average hardly changes; a headset that sits differently moves that average. So:

    - Reference: where the gaze sits on average (the median of open-eye gaze, sampled 4 times a second) in the LEARN_S
      after you aligned it (Recentre or the quick calibration), saved with the calibration (gaze_centre). Without one,
      the first LEARN_S of this run, not saved.
    - Put back on (no eyes for OFF_S or more, then eyes again; also when tracking starts): from the next MIN_SAMPLES
      samples (about 30 s of open eyes) the shift that brings their median back to the reference, reached at FAST_DEG_S
      and kept following at that rate as the estimate firms up, for LEARN_S.
    - Then, slowly (SLOW_DEG_S), the same over the last WINDOW_S, for slow slip.

    Never more than max_deg either way. The tracker adds offset_yaw/offset_pitch to the gaze it sends, and feeds the
    gaze before it.
    """
    SAMPLE_S, WINDOW_S, OFF_S, LEARN_S, OPEN_ABOVE, SLOW_DEG_S, FAST_DEG_S = 0.25, 240.0, 8.0, 120.0, 0.6, 0.03, 1.0
    MIN_SAMPLES = 120
    LEARNING, REALIGN, STEADY = "learning", "realign", "steady"

    def __init__(self, max_deg, ref_yaw=float("nan"), ref_pitch=float("nan"), enabled=True):
        self.max_deg = max(0.0, float(max_deg))
        self.enabled = enabled
        self.offset_yaw = self.offset_pitch = 0.0
        self.ref_yaw = self.ref_pitch = float("nan")
        if ref_yaw == ref_yaw and ref_pitch == ref_pitch:
            self.ref_yaw, self.ref_pitch = float(ref_yaw), float(ref_pitch)
            self.state = self.REALIGN
        else:
            self.state = self.LEARNING
        cap = int(self.WINDOW_S / self.SAMPLE_S) + 2
        self._samples = deque(maxlen=cap)   # (t, yaw, pitch)
        self._keep = False
        self._away = False
        self._learn_from = None
        self._last_t = None
        self._last_seen = None
        self._last_sample = float("-inf")
        self._med_y = self._med_p = 0.0

    def reference(self, yaw, pitch):
        """A reference saved meanwhile (another run learned it); taken unless this one is learning its own."""
        if self.state == self.LEARNING or yaw != yaw or pitch != pitch:
            return
        self.ref_yaw, self.ref_pitch = yaw, pitch

    def aligned(self, t):
        """You just aligned the gaze (Recentre, quick calibration): no shift, and the reference learned again, to be
        saved."""
        self.offset_yaw = self.offset_pitch = 0.0
        self._samples.clear()
        self.state = self.LEARNING
        self._keep = True
        self._learn_from = t
        self._away = False

    def feed(self, present, yaw, pitch, open_, t):
        """One frame: whether any eye is there with a usable gaze, the gaze before the shift, whether the eyes are open
        enough to count. True once a reference worth saving was learned (ref_yaw, ref_pitch)."""
        dt = 0.0 if self._last_t is None else max(0.0, min(1.0, t - self._last_t))
        self._last_t = t
        if self._learn_from is None:
            self._learn_from = t
        # no eyes for a while: frames with none, or no frames at all (the cameras may stop while the headset is off)
        if self._last_seen is not None and t - self._last_seen >= self.OFF_S:
            self._away = True
        if not present or yaw != yaw or pitch != pitch:
            return False
        self._last_seen = t
        if self._away:
            # put back on: what came before is another fit; a reference being learned then was for the old one
            self._away = False
            self._samples.clear()
            self._learn_from = t
            if self.state == self.LEARNING and self.ref_yaw != self.ref_yaw:
                self._keep = False
            else:
                self.state = self.REALIGN
        added = False
        if open_ and t - self._last_sample >= self.SAMPLE_S:
            self._last_sample = t
            self._samples.append((t, yaw, pitch))
            added = True
        while self._samples and t - self._samples[0][0] > self.WINDOW_S:
            self._samples.popleft()
        if len(self._samples) < self.MIN_SAMPLES:
            return False
        if added:
            arr = np.asarray(self._samples, float)
            self._med_y, self._med_p = float(np.median(arr[:, 1])), float(np.median(arr[:, 2]))
        if self.state == self.LEARNING:
            if t - self._learn_from < self.LEARN_S:
                return False
            self.ref_yaw, self.ref_pitch = self._med_y + self.offset_yaw, self._med_p + self.offset_pitch
            self.state = self.STEADY
            return self._keep
        if self.state == self.REALIGN:
            # fast, toward an estimate that firms up as the samples since the put-on grow, for LEARN_S
            self._toward(self.FAST_DEG_S * dt)
            if t - self._learn_from >= self.LEARN_S:
                self.state = self.STEADY
            return False
        self._toward(self.SLOW_DEG_S * dt)
        return False

    def _toward(self, step):
        """Moves the shift toward the one that puts the median on the reference, at most step."""
        m = self.max_deg
        wy = max(-m, min(m, self.ref_yaw - self._med_y))
        wp = max(-m, min(m, self.ref_pitch - self._med_p))
        self.offset_yaw += max(-step, min(step, wy - self.offset_yaw))
        self.offset_pitch += max(-step, min(step, wp - self.offset_pitch))


class SlipDetector:
    """Compares the camera picture with pictures taken during calibration (at several gaze
    directions, so eye movement itself doesn't count as a shift). The best-matching one tells
    how far the face has moved relative to the camera."""

    def __init__(self, warn_px=7.0, max_refs=12):
        self.refs = {"left": [], "right": []}
        self.shifts = {"left": deque(maxlen=15), "right": deque(maxlen=15)}
        self.warn_px = warn_px
        self.max_refs = max_refs
        self.last = 0.0
        self.win = cv2.createHanningWindow((100, 100), cv2.CV_32F)

    @staticmethod
    def _prep(g):
        small = cv2.resize(g, (100, 100), interpolation=cv2.INTER_AREA).astype(np.float32)
        return cv2.GaussianBlur(small, (5, 5), 0)

    def clear(self):
        for e in self.refs:
            self.refs[e].clear()
            self.shifts[e].clear()

    def add_reference(self, grays):
        for e, g in grays.items():
            if g is not None and e in self.refs:
                self.refs[e].append(self._prep(g))
                del self.refs[e][:-self.max_refs]
                self.shifts[e].clear()

    def set_reference(self, grays):
        self.clear()
        self.add_reference(grays)

    def feed(self, grays, opens, t):
        """Returns the estimated headset shift in camera pixels (median over ~15 s)."""
        if t - self.last < 1.0:
            return self.value()
        self.last = t
        for e, g in grays.items():
            if g is None or opens.get(e, 0) < 0.6:
                continue
            refs = self.refs.get(e)
            if not refs or len(refs) < self.max_refs // 2:
                # no calibration pictures yet: collect some from normal use (one every second)
                self.add_reference({e: g})
                continue
            cur = self._prep(g)
            best = max((cv2.phaseCorrelate(r, cur, self.win) for r in refs), key=lambda r: r[1])
            if best[1] > 0.2:
                self.shifts[e].append(2.0 * float(np.hypot(*best[0])))  # back to 200 px scale
        return self.value()

    def value(self):
        vals = [np.median(q) for q in self.shifts.values() if len(q) >= 8]
        return float(min(vals)) if vals else 0.0   # both eyes must agree the headset moved

    @property
    def moved(self):
        return self.value() > self.warn_px
