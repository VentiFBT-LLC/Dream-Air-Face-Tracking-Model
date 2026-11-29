"""Cheap check that the cameras are actually seeing eyes (headset on, stream not frozen).

The first recordings had no eyes in them at all (headset off / frozen picture), so the
recorder and the app warn about that before wasting a session.
"""
import time
from collections import deque

import numpy as np

from .mjpeg import decode_gray


class EyeVisibility:
    def __init__(self, sample_every_s=0.2, window_s=2.5, repeat_warning_s=10.0):
        self.sample_every_s = sample_every_s
        self.window = int(max(3, window_s / sample_every_s))
        self.repeat_warning_s = repeat_warning_s
        self.hist = {}       # eye -> deque of small float images
        self.last_sample = {}
        self._last_msg, self._last_msg_t = None, 0.0

    def feed(self, eye, jpeg):
        """Give it frames; returns True when a new sample was taken (time to call problem())."""
        if jpeg is None:
            return False
        now = time.perf_counter()
        if now - self.last_sample.get(eye, -1e9) < self.sample_every_s:
            return False
        img = decode_gray(jpeg)
        if img is None:
            return False
        self.last_sample[eye] = now
        small = img[::4, ::4].astype(np.float32)
        self.hist.setdefault(eye, deque(maxlen=self.window)).append(small)
        return True

    def status(self):
        """Per-eye list of issues (empty list = looks fine). Eyes with too few samples are skipped."""
        out = {}
        for eye, h in self.hist.items():
            issues = []
            if len(h) < 3:
                out[eye] = issues
                continue
            last = h[-1]
            if last.mean() < 12:
                issues.append("image is almost black")
            elif last.mean() > 240:
                issues.append("image is washed out")
            elif last.std() < 6:
                issues.append("image has no detail (no eye in view?)")
            motion = np.mean([np.abs(a - b).mean() for a, b in zip(list(h)[1:], list(h)[:-1])])
            if motion < 0.4:
                issues.append("image isn't changing at all (headset not on your face, or camera frozen)")
            out[eye] = issues
        return out

    def problem(self, force=False):
        """One readable warning, or None. Repeats the same warning at most every repeat_warning_s."""
        parts = [f"{eye} camera: {', '.join(i)}" for eye, i in sorted(self.status().items()) if i]
        if not parts:
            self._last_msg = None
            return None
        msg = "; ".join(parts)
        now = time.perf_counter()
        if force or msg != self._last_msg or now - self._last_msg_t > self.repeat_warning_s:
            self._last_msg, self._last_msg_t = msg, now
            return msg
        return None
