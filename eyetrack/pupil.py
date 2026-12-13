"""Pupil size from the IR eye image (no training needed).

In IR the pupil is the darkest round blob. We find it, measure its diameter in pixels,
and turn that into 0..1 using your own recent range (so it adapts to you and the headset
position): 0 = as small as your pupils have been lately, 1 = as large.

A model with the pupil output (facet-eye v3.1) says where the pupil is and how sure it is
that the pupil shows; the blob is then taken only near that point, and only while the
model sees the pupil. Without that output the darkest round blob anywhere counts, while
the eye reads open.
"""
from collections import deque

import cv2
import numpy as np

# the model must be at least this sure the pupil shows (its visibility output)
VISIBLE_MIN = 0.5
# a blob counts as the model's pupil when its centre is this close to the model's point (fraction of the image width)
NEAR_FRAC = 0.12


def measure_pupil(gray, near=None, max_dist=None):
    """Returns (diameter_px, (cx, cy)) or None when no convincing pupil is visible.
    near: (x, y) in camera pixels where the pupil should be; only blobs within max_dist of it count."""
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    lo = float(np.percentile(g, 0.5))
    h, w = gray.shape
    if near is not None and max_dist is None:
        max_dist = NEAR_FRAC * w
    best = None
    for extra in (12, 20, 30):
        _, mask = cv2.threshold(g, lo + extra, 255, cv2.THRESH_BINARY_INV)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask)
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < 25 or area > 0.05 * h * w:
                continue
            if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
                continue  # shadows at the image edge, not a pupil
            if near is not None and np.hypot(cents[i][0] - near[0], cents[i][1] - near[1]) > max_dist:
                continue  # not where the model sees the pupil
            aspect = min(bw, bh) / max(bw, bh)
            fill = area / float(bw * bh)       # a circle fills ~0.785 of its box
            if aspect < 0.55 or fill < 0.55:
                continue
            # lashes are thin and dark; the pupil is compact and darker than its surroundings
            inner = float(g[labels == i].mean())
            ring = cv2.dilate((labels == i).astype(np.uint8), np.ones((9, 9), np.uint8)) - (labels == i).astype(np.uint8)
            outer = float(g[ring > 0].mean()) if ring.any() else inner
            contrast = outer - inner
            if contrast < 15:
                continue
            score = contrast * aspect * fill * np.sqrt(area)
            if best is None or score > best[0]:
                d = 2.0 * np.sqrt(area / np.pi)
                best = (score, d, tuple(cents[i]))
        if best is not None:
            break
    if best is None:
        return None
    return best[1], best[2]


class PupilMeter:
    """Per-eye pupil size, normalised against your own recent range."""

    def __init__(self, window=3600, smooth=0.15):
        self.hist = deque(maxlen=window)   # about 30-60 s of samples
        self.value = 0.5
        self.smooth = smooth

    def update(self, gray, openness, centre=None, visible=None):
        """centre (camera pixels) and visible (0..1): the model's pupil output, when the model has one."""
        if gray is None:
            return self.value
        if visible is not None:
            if visible < VISIBLE_MIN:      # the model doesn't see the pupil: keep the last value
                return self.value
        elif openness < 0.7:               # eyelid covers the pupil: keep the last value
            return self.value
        m = measure_pupil(gray, near=centre)
        if m is None:
            return self.value
        d = m[0]
        if len(self.hist) > 30:
            med = float(np.median(self.hist))
            if d > 1.8 * med or d < 0.45 * med:   # implausible jump: probably a shadow
                return self.value
        self.hist.append(d)
        if len(self.hist) < 30:
            return self.value
        lo, hi = np.percentile(self.hist, (5, 95))
        if hi - lo < 1.0:
            return self.value
        v = float(np.clip((d - lo) / (hi - lo), 0, 1))
        self.value += self.smooth * (v - self.value)
        return self.value
