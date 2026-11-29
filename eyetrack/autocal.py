"""Things that keep live tracking right while you play, without you doing anything.

PlaySaver      saves camera frames during normal use (more often when the model is unsure),
               so background training can learn your real conditions (no answers needed)
AutoLids       keeps learning what "fully open" looks like for you right now (headset position)
DriftCorrector slowly keeps your average gaze where it was right after calibration
SlipDetector   notices when the headset has moved on your face (compares the camera picture
               to the one taken at calibration) and asks for a quick calibration
"""
import shutil
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


class PlaySaver:
    def __init__(self, play_dir, keep_frames=60000, log=print):
        from .recorder import SessionWriter
        self.root = Path(play_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self._prune(keep_frames)
        self.writer = SessionWriter(self.root / datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))
        self.last = 0.0
        self.n = 0
        self.log = log

    def _prune(self, keep_frames):
        """Keeps the newest play recordings, about `keep_frames` images (oldest deleted first)."""
        folders = sorted([p for p in self.root.iterdir() if p.is_dir()], reverse=True)
        total = 0
        for f in folders:
            n = 0
            lp = f / "labels.csv"
            if lp.exists():
                n = max(0, sum(1 for _ in open(lp, "rb")) - 1)
            total += n
            if total > keep_frames:
                shutil.rmtree(f, ignore_errors=True)

    def offer(self, jpegs, raw, t):
        """Call every frame. Saves both eyes every 0.4 s when the model is unsure, else every 3 s."""
        if not raw or len(jpegs) < 2:
            return
        unsure = any(v["logvar"] > -3.0 or 0.25 < v["open"] < 0.75 for v in raw.values())
        gap = 0.4 if unsure else 3.0
        if t - self.last < gap:
            return
        self.last = t
        for eye, jpeg in jpegs.items():
            self.writer.put(eye, jpeg, {"t_session": round(t, 3), "kind": "play", "phase": "play", "settle": 0})
        self.n += 1

    def close(self):
        self.writer.close()
        if self.n == 0:
            shutil.rmtree(self.writer.folder, ignore_errors=True)


class AutoLids:
    def __init__(self, calib, window_s=120.0):
        self.calib = calib
        self.samples = {"left": deque(), "right": deque()}
        self.window_s = window_s
        self.last_update = 0.0

    def feed(self, raw, t):
        for e, v in raw.items():
            q = self.samples[e]
            q.append((t, v["open"]))
            while q and t - q[0][0] > self.window_s:
                q.popleft()
        if t - self.last_update < 10.0:
            return
        self.last_update = t
        for e, q in self.samples.items():
            if len(q) < 600:
                continue
            vals = np.array([v for _, v in q])
            opened = vals[vals > 0.5]
            if len(opened) < 300:
                continue
            target = float(np.clip(np.percentile(opened, 80), 0.7, 1.15))
            d = self.calib.data[e]
            d["open_ref"] = d.get("open_ref", 1.0) + 0.15 * (target - d.get("open_ref", 1.0))


class DriftCorrector:
    def __init__(self, max_deg=3.0, rate_deg_s=0.03, baseline_s=90.0, window_s=240.0):
        self.max_deg, self.rate, self.baseline_s, self.window_s = max_deg, rate_deg_s, baseline_s, window_s
        self.reset(time.perf_counter())

    def reset(self, t):
        self.t0 = t
        self.hist = deque()
        self.baseline = None
        self.offset = np.zeros(2)
        self.last_t = t
        self._last_sample = 0.0

    def feed(self, yaw, pitch, open_ok, t):
        dt = max(0.0, t - self.last_t)
        self.last_t = t
        if open_ok and t - self._last_sample > 0.25:
            self._last_sample = t
            self.hist.append((t, yaw, pitch))
        while self.hist and t - self.hist[0][0] > self.window_s:
            self.hist.popleft()
        if len(self.hist) < 120:
            return self.offset
        med = np.median(np.array([(y, p) for _, y, p in self.hist]), axis=0)
        if self.baseline is None:
            if t - self.t0 >= self.baseline_s:
                self.baseline = med
            return self.offset
        want = np.clip(self.baseline - med, -self.max_deg, self.max_deg)
        step = np.clip(want - self.offset, -self.rate * dt, self.rate * dt)
        self.offset = np.clip(self.offset + step, -self.max_deg, self.max_deg)
        return self.offset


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
