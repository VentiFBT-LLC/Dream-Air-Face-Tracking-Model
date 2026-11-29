"""Pupil size from the IR eye image (no training needed).

In IR the pupil is the darkest round blob. We find it, measure its diameter in pixels,
and turn that into 0..1 using your own recent range (so it adapts to you and the headset
position): 0 = as small as your pupils have been lately, 1 = as large.
"""
from collections import deque

import cv2
import numpy as np


def measure_pupil(gray):
    """Returns (diameter_px, (cx, cy)) or None when no convincing pupil is visible."""
    g = cv2.GaussianBlur(gray, (5, 5), 0)
    lo = float(np.percentile(g, 0.5))
    best = None
    for extra in (12, 20, 30):
        _, mask = cv2.threshold(g, lo + extra, 255, cv2.THRESH_BINARY_INV)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask)
        h, w = gray.shape
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < 25 or area > 0.05 * h * w:
                continue
            if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
                continue  # shadows at the image edge, not a pupil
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

    def update(self, gray, openness):
        if gray is None or openness < 0.7:  # eyelid covers the pupil: keep the last value
            return self.value
        m = measure_pupil(gray)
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
