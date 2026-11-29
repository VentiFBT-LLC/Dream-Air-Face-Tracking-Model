"""Turns recorded sessions into training arrays (no torch needed here).

Each eye image becomes one sample. The right eye is mirrored so both eyes look like a
left eye to the network (twice the data for one shared model); its yaw labels are
mirrored too. A second input channel tells the network which eye it is.

Gaze labels are per eye: the dot's direction from the head is turned into the
direction from each eye (they differ by a degree or two because of your IPD).
"""
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

NAN = float("nan")
NCOL = 10
# phase names -> ids stored in label column 7 (used for per-prompt scores and top-up sessions)
PHASES = ["other", "grid", "grid_check", "pursuit", "open_relaxed", "closed", "closed_tight", "half_closed",
          "wink_left", "wink_right", "look_down_open", "look_up_open", "squint", "wide", "brow_up", "brow_down",
          "slow_blink", "slow_squint", "slow_wide", "slow_brow", "blink_natural", "play"]
PHASE_ID = {p: i for i, p in enumerate(PHASES)}


def prep_u8(gray, eye, size):
    """Camera image -> size x size uint8, right eye mirrored. Same in training and live."""
    img = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    if eye == "right":
        img = img[:, ::-1]
    return np.ascontiguousarray(img)


def normalize(u8_batch):
    """uint8 [N,H,W] -> float32 [N,H,W] with per-image zero mean / unit std."""
    x = u8_batch.astype(np.float32)
    m = x.mean(axis=(1, 2), keepdims=True)
    s = x.std(axis=(1, 2), keepdims=True)
    return (x - m) / np.maximum(s, 4.0)


def to_input(u8_batch, eye_ids):
    """uint8 [N,H,W] + eye ids [N] (0 left, 1 right) -> float32 [N,2,H,W] network input."""
    x = normalize(u8_batch)
    e = np.broadcast_to(np.asarray(eye_ids, np.float32)[:, None, None], x.shape)
    return np.stack([x, e], axis=1).astype(np.float32)


def eye_gaze(yaw_deg, pitch_deg, eye, ipd_m, dist_m):
    """Direction from one eye to a target given as direction from the head centre."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    # the panel is flat, so points off-centre are further away
    r = dist_m / max(math.cos(y) * math.cos(p), 0.2)
    x, h, z = r * math.cos(p) * math.sin(y), r * math.sin(p), r * math.cos(p) * math.cos(y)
    ex = -ipd_m / 2 if eye == "left" else ipd_m / 2
    dx = x - ex
    return math.degrees(math.atan2(dx, z)), math.degrees(math.atan2(h, math.hypot(dx, z)))


def _f(v):
    try:
        return float(v) if v != "" else NAN
    except ValueError:
        return NAN


class SessionData:
    """All usable samples from one session folder (re-loadable while it is still recording)."""

    def __init__(self, folder, size, ipd_mm=64.0):
        self.folder = Path(folder)
        self.size = size
        self.ipd_mm = ipd_mm
        self.rows_read = 0
        self.images = []          # list of uint8 [size,size]
        self.labels = []          # float32 [10]: yaw, pitch, open, squint, wide, eye, gaze_ok, phase_id, brow_up, brow_down
        self.groups = []          # step index (for held-out validation blocks)
        self.meta = {}
        self._csv_pos = 0
        self._header = None

    @property
    def name(self):
        return self.folder.name

    def _settings(self):
        mp = self.folder / "meta.json"
        dist, ipd = 1.0, self.ipd_mm
        if mp.exists():
            try:
                self.meta = json.loads(mp.read_text(encoding="utf-8"))
                dist = float(self.meta.get("geometry", {}).get("distance_m", dist))
                if self.meta.get("ipd_mm"):
                    ipd = float(self.meta["ipd_mm"])
            except (OSError, ValueError):
                pass
        return dist, ipd / 1000.0

    def update(self):
        """Reads rows added since the last call. Returns how many new samples were added."""
        csv_path = self.folder / "labels.csv"
        if not csv_path.exists():
            return 0
        dist, ipd = self._settings()
        bins = {}
        sizes = {}
        for eye in ("left", "right"):
            p = self.folder / f"{eye}.bin"
            sizes[eye] = p.stat().st_size if p.exists() else 0
            bins[eye] = open(p, "rb") if p.exists() else None
        added = 0
        try:
            with open(csv_path, "rb") as f:
                f.seek(self._csv_pos)
                data = f.read()
            pos = self._csv_pos
            for raw in data.splitlines(keepends=True):
                if not raw.endswith(b"\n"):
                    break                       # half-written line: next time
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                if self._header is None:
                    self._header = next(csv.reader([line]))
                    pos += len(raw)
                    continue
                rec = next(csv.reader([line]), [])
                if len(rec) != len(self._header):
                    pos += len(raw)
                    continue
                row = dict(zip(self._header, rec))
                eye = row["eye"]
                off, ln = int(row["byte_offset"]), int(row["byte_len"])
                if bins.get(eye) is None or off + ln > sizes.get(eye, 0):
                    break                       # frame not on disk yet: retry from this row next time
                pos += len(raw)
                self.rows_read += 1
                if self._add(row, eye, bins[eye], off, ln, dist, ipd):
                    added += 1
            self._csv_pos = pos
        finally:
            for b in bins.values():
                if b:
                    b.close()
        return added

    def _add(self, row, eye, binf, off, ln, dist, ipd):
        if row.get("settle") == "1" or row.get("kind") == "message":
            return False
        binf.seek(off)
        gray = cv2.imdecode(np.frombuffer(binf.read(ln), np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return False
        side = "l" if eye == "left" else "r"
        yaw, pitch = _f(row.get("target_yaw_deg", "")), _f(row.get("target_pitch_deg", ""))
        valid = _f(row.get(f"gaze_valid_{side}", "1"))
        openness = _f(row.get(f"openness_{side}", ""))
        if math.isnan(valid):
            valid = 1.0 if (math.isnan(openness) or openness >= 0.6) else 0.0
        gaze_ok = 1.0 if (valid >= 0.5 and not math.isnan(yaw) and not math.isnan(pitch)) else 0.0
        if gaze_ok:
            yaw, pitch = eye_gaze(yaw, pitch, eye, ipd, dist)
            if eye == "right":
                yaw = -yaw  # image is mirrored
        else:
            yaw = pitch = NAN
        self.images.append(prep_u8(gray, eye, self.size))
        self.labels.append(np.array([yaw, pitch, openness, _f(row.get("squint", "")), _f(row.get("wide", "")),
                                     0.0 if eye == "left" else 1.0, gaze_ok,
                                     float(PHASE_ID.get(row.get("phase", ""), 0)),
                                     _f(row.get("brow_up", "")), _f(row.get("brow_down", ""))], np.float32))
        self.groups.append(int(row.get("step_index") or 0))
        return True

    def arrays(self):
        if not self.images:
            return (np.zeros((0, self.size, self.size), np.uint8), np.zeros((0, NCOL), np.float32),
                    np.zeros((0,), np.int64))
        return np.stack(self.images), np.stack(self.labels), np.asarray(self.groups, np.int64)


def find_sessions(data_dir):
    d = Path(data_dir)
    if not d.exists():
        return []
    return sorted(p for p in d.iterdir() if p.is_dir() and (p / "labels.csv").exists())


def label_summary(labels):
    """Readable counts of what kind of labels we have."""
    if len(labels) == 0:
        return "no samples"
    g = int(np.nansum(labels[:, 6]))
    o = int(np.sum(~np.isnan(labels[:, 2])))
    closed = int(np.sum(labels[:, 2] < 0.2))
    sq = int(np.sum(labels[:, 3] > 0.5))
    wd = int(np.sum(labels[:, 4] > 0.5))
    bu = int(np.sum(labels[:, 8] > 0.5))
    bd = int(np.sum(labels[:, 9] > 0.5))
    return f"{len(labels)} images: {g} with gaze, {o} with eyelid labels ({closed} closed), {sq} squint, {wd} wide, {bu} brow up, {bd} brow down"
