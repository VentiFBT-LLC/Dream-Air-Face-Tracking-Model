# Dream Air Eye Tracking: recordings to training samples, and the live preprocessing reference, model format "facet-eye" v3
# (the trainer developed in Facet's eye tracking). Ported from Facet's eye tracking (payload/eye/tools/facet_eye/data.py),
# which built on this app's recording format and dataset.py. The app imports this file: never import torch or onnx here.
"""Reads recording sessions (labels.csv, left.bin, right.bin, meta.json) and turns them into training samples.

Each eye image is one sample. The right eye is mirrored so both eyes look like a left eye (one shared network); its yaw
label is mirrored with it, and a second input channel says which eye it is. Before resizing, each eye is cropped to the
eye-region rectangle of the model (model_meta.json "crop"), so the eye fills more of the network input.

Labels per sample (float32, NaN = unknown):
    0 yaw, 1 pitch      per-eye gaze, degrees (right eye: mirrored yaw)
    2 openness          1 relaxed open .. 0 shut
    3 squint, 4 wide    0..1
    5 eye               0 left, 1 right
    6 gaze_ok           1 when the eye looks at the dot
    7 phase id          index into PHASES
    8 brow_up, 9 brow_down
    10 onset            1 for a wink prompt's settle time (see WINK_ONSET_S)
    11 pupil_x, 12 pupil_y   where the pupil is in the network input (after the crop and the right eye's mirror), 0..1
                        from the left or top edge; NaN unless a mark (or a mark propagated to this frame) says so
    13 pupil_visible    1 visible, 0 closed or hidden, NaN unknown
The labels are the recording's own (each prompt step states openness, squint, wide and whether the gaze counts). Sessions
from before the labelled protocol (meta.json config "label_version" under LABEL_VERSION, e.g. build-30 recordings) lack some of them, so two
rules fill them in, for those sessions only:
  - squint prompts get an openness label (SQUINT_OPEN at full squint), so a squint is never learnt as a closed eye;
  - a wink keeps the open eye at 1 from WINK_ONSET_S into the prompt (the prompt's settle time included), so the start of
    a wink, where the other eye is closing, teaches the open eye to stay open.

Pupil labels come from the user's hand marks (labels_manual.json in the session folder, see read_marks), spread to the
frames around each mark (Session.pupil_targets), plus "not visible" wherever the step says the eye is shut.
"""
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from . import slip

NAN = float("nan")
NCOL = 14
YAW, PITCH, OPEN, SQUINT, WIDE, EYE, GAZE_OK, PHASE, BROW_UP, BROW_DOWN, ONSET, PUP_X, PUP_Y, PUP_VIS = range(NCOL)
PHASES = ["other", "grid", "grid_check", "pursuit", "open_relaxed", "closed", "closed_tight", "half_closed",
          "wink_left", "wink_right", "look_down_open", "look_up_open", "squint", "wide", "brow_up", "brow_down",
          "slow_blink", "slow_squint", "slow_wide", "slow_brow", "blink_natural", "play", "grid_edge", "lid_75", "lid_25",
          "grid_inner"]
PHASE_ID = {p: i for i, p in enumerate(PHASES)}
FIXATION = (PHASE_ID["grid"], PHASE_ID["grid_check"], PHASE_ID["grid_edge"], PHASE_ID["grid_inner"])
LABEL_VERSION = 2       # sessions at this meta.json config "label_version" or later carry every label in their steps

SQUINT_OPEN = 0.6       # openness of a full squint: the calibration's squint floor (Facet's EyeCalibration.SquintFloorMin), well above the 0.35 blink threshold
WINK_ONSET_S = 1.5      # a wink prompt's open eye counts as open from this long after the prompt starts
MAX_GAZE_DEG = 40.0     # gaze labels beyond this on either axis are dropped (head turned away from a world-fixed dot)
EYES = ("left", "right")
# eye-region crop, normalised [x0, y0, x1, y1] of the camera frame (unmirrored): the eye sits in the upper half, on the
# outer side of each camera (the Dream Air's cameras look up from below the eyes)
DEFAULT_CROP = {"left": (0.0, 0.0, 0.68, 0.68), "right": (0.32, 0.0, 1.0, 0.68)}

# pupil marks (labels_manual.json): how one mark is spread to the frames around it
MANUAL_FILE = "labels_manual.json"
PUPIL_FIXATION = ("grid", "grid_check", "grid_edge", "grid_inner", "look_up_open", "look_down_open")   # one mark labels its step
PUPIL_PURSUIT = ("pursuit",)          # marks are interpolated in time
PROPAGATE_S = 3.0       # fixation: a mark labels the frames of its step (after the settle) up to this far from it in time
PURSUIT_GAP_S = 1.0     # pursuit: two marks at most this far apart are interpolated
MOVE_PX = 3.0           # a frame whose pupil sits more than this (camera px) from where the mark says is dropped (a saccade)
MATCH_MIN = 0.6         # ... and so is one whose eye patch no longer matches the marked frame's (a blink, the lid)
SHUT_OPEN = 0.1         # a step that labels the eye this shut (or less) has no visible pupil

# natural blinks (blink_natural prompts carry no openness label): found in the images, see Session.blink_targets
BLINK_PHASES = ("blink_natural",)
BLINK_SIZE = 64         # the eye crop is compared at this size
BLINK_MAX_S = 0.6       # a longer change is no blink (a look away, a held closure): left unlabelled
BLINK_EDGE = 3          # frames this close to a blink but under the threshold are left unlabelled (the lid moving)
BLINK_MIN_RISE = 8.0    # a prompt's typical blink must change the image at least this much (0..255) over its open frames
BLINK_GAZE_OPEN = 0.6   # a blink frame under this openness has no gaze label


# ----------------------------------------------------------------------------------------------- live preprocessing
def crop_px(rect, width, height):
    """Normalised [x0, y0, x1, y1] -> pixel (x, y, w, h): each edge floor(v * size + 0.5), clamped, at least 1 pixel."""
    def edge(v, n):
        return min(max(int(math.floor(v * n + 0.5)), 0), n)
    x0, y0 = min(edge(rect[0], width), width - 1), min(edge(rect[1], height), height - 1)
    x1, y1 = max(edge(rect[2], width), x0 + 1), max(edge(rect[3], height), y0 + 1)
    return x0, y0, x1 - x0, y1 - y0


def prep_eye(gray, eye, size, rect=None, mirror=True, offset=None):
    """Camera frame (uint8 H x W, grey) -> size x size uint8: crop to rect (None = whole frame) moved by offset (whole
    camera px (dx, dy): where the face slipped to, slip.SlipFollower; beyond the frame the edge pixels repeat), resize
    with cv2.INTER_AREA, then mirror the right eye. Same in training and live."""
    if rect is not None:
        x, y, w, h = crop_px(rect, gray.shape[1], gray.shape[0])
        dx, dy = (int(round(offset[0])), int(round(offset[1]))) if offset else (0, 0)
        x, y = x + dx, y + dy
        if x < 0 or y < 0 or x + w > gray.shape[1] or y + h > gray.shape[0]:
            pad = max(-x, -y, x + w - gray.shape[1], y + h - gray.shape[0])
            gray = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            x, y = x + pad, y + pad
        gray = gray[y:y + h, x:x + w]
    img = cv2.resize(np.ascontiguousarray(gray), (size, size), interpolation=cv2.INTER_AREA)
    if mirror and eye == "right":
        img = img[:, ::-1]
    return np.ascontiguousarray(img)


def normalise(u8):
    """uint8 [..., H, W] -> float32, per image (x - mean) / max(std, 4) (numpy float32 mean and population std)."""
    x = u8.astype(np.float32)
    m = x.mean(axis=(-2, -1), keepdims=True)
    s = x.std(axis=(-2, -1), keepdims=True)
    return (x - m) / np.maximum(s, np.float32(4.0))


def to_input(u8_batch, eye_ids):
    """uint8 [N, H, W] + eye ids [N] (0 left, 1 right) -> float32 [N, 2, H, W] network input."""
    x = normalise(u8_batch)
    e = np.broadcast_to(np.asarray(eye_ids, np.float32)[:, None, None], x.shape)
    return np.ascontiguousarray(np.stack([x, e], axis=1), dtype=np.float32)


# ----------------------------------------------------------------------------------------------- labels
def eye_direction(yaw_deg, pitch_deg, eye, ipd_m, dist_m):
    """A dot given as a direction from the head centre, on a flat panel dist_m ahead, seen from one eye."""
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    r = dist_m / max(math.cos(y) * math.cos(p), 0.2)
    x, h, z = r * math.cos(p) * math.sin(y), r * math.sin(p), r * math.cos(p) * math.cos(y)
    dx = x - (-ipd_m / 2 if eye == "left" else ipd_m / 2)
    return math.degrees(math.atan2(dx, z)), math.degrees(math.atan2(h, math.hypot(dx, z)))


def _num(v):
    try:
        return float(v) if v not in ("", None) else NAN
    except ValueError:
        return NAN


def _key(row):
    try:
        return int(row["frame_id"]), row["eye"]
    except (KeyError, TypeError, ValueError):
        return None


def read_marks(path):
    """labels_manual.json (version 1) -> {(frame_id, eye): {"state", "pupil", "iris_r"}}: "pupil" is (x, y) in pixels of the
    unmirrored camera frame (0 = the left or top edge, a pixel's centre at +0.5), None unless the state is "visible".
    A missing or unreadable file, or another version, has no marks; a later entry for the same frame replaces an earlier.
    A "visible" entry without a readable pupil (only shapes marked so far) is skipped. The shapes (iris_points, iris,
    eye_outline) and every other key are ignored for now."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(doc, dict) or doc.get("version") != 1 or not isinstance(doc.get("frames"), list):
        return {}
    out = {}
    for f in doc["frames"]:
        try:
            key, state = (int(f["frame_id"]), str(f["eye"])), f["state"]
        except (KeyError, TypeError, ValueError):
            continue
        if key[1] not in EYES or state not in ("visible", "closed", "not_visible"):
            continue
        pupil = None
        if state == "visible":
            try:
                pupil = (float(f["pupil"][0]), float(f["pupil"][1]))
            except (KeyError, TypeError, ValueError, IndexError):
                continue
            if not all(math.isfinite(v) for v in pupil):
                continue
        iris = f.get("iris_r")
        iris = float(iris) if isinstance(iris, (int, float)) and math.isfinite(iris) and iris > 0 else None
        out[key] = {"state": state, "pupil": pupil, "iris_r": iris}
    return out


def _match(ref, at, img, pred, half, search):
    """Where the patch of `ref` around `at` (camera px) sits in `img`, searched within `search` px of `pred`: (x, y, score),
    score the normalised correlation (1 = the same patch). Images are float32, lightly blurred."""
    pad = half + search + 2
    h, w = img.shape
    rp = cv2.copyMakeBorder(ref, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    ip = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    ix, iy = min(max(int(math.floor(at[0])), 0), w - 1), min(max(int(math.floor(at[1])), 0), h - 1)
    fx, fy = at[0] - ix, at[1] - iy
    jx = min(max(int(math.floor(pred[0] - fx + 0.5)), 0), w - 1)
    jy = min(max(int(math.floor(pred[1] - fy + 0.5)), 0), h - 1)
    tmpl = rp[iy + pad - half:iy + pad + half + 1, ix + pad - half:ix + pad + half + 1]
    if float(tmpl.std()) < 2.0:
        return pred[0], pred[1], 0.0
    region = ip[jy + pad - half - search:jy + pad + half + search + 1, jx + pad - half - search:jx + pad + half + search + 1]
    res = cv2.matchTemplate(region, tmpl, cv2.TM_CCOEFF_NORMED)
    py, px = np.unravel_index(int(np.argmax(res)), res.shape)
    score = float(res[py, px])

    def sub(a, c, b):
        d = a - 2 * c + b
        return 0.5 * (a - b) / d if d < 0 else 0.0
    dx = sub(res[py, px - 1], res[py, px], res[py, px + 1]) if 0 < px < res.shape[1] - 1 else 0.0
    dy = sub(res[py - 1, px], res[py, px], res[py + 1, px]) if 0 < py < res.shape[0] - 1 else 0.0
    return jx - search + px + dx + fx, jy - search + py + dy + fy, score


class Session:
    """One recording folder: its rows and labels (images are decoded on demand)."""

    def __init__(self, folder, ipd_mm=64.0, marks=None):
        """marks: the pupil marks file to use (None: the session's own labels_manual.json)."""
        self.folder = Path(folder)
        self.meta = {}
        try:
            self.meta = json.loads((self.folder / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        geo = self.meta.get("geometry") or {}
        self.dist_m = float(geo.get("distance_m") or 1.0)
        self.ipd_m = float(self.meta.get("ipd_mm") or ipd_mm) / 1000.0
        self.rows = self._read_rows()
        self.marks = read_marks(marks if marks is not None else self.folder / MANUAL_FILE)
        self.pupil_stats = {}
        self.slip_offset = {}       # {eye: (dx, dy)} camera px: where this recording's face sits (slip.align_sessions)

    @property
    def name(self):
        return self.folder.name

    @property
    def labelled(self):
        """Recorded with the labelled protocol: the steps' labels are used as they are, no label rules on top."""
        try:
            return int((self.meta.get("config") or {}).get("label_version") or 0) >= LABEL_VERSION
        except (TypeError, ValueError):
            return False

    @property
    def complete(self):
        """Reached its end: meta.json (written when a recording ends) says when, and not that it was stopped. A recording or
        calibration section that didn't reach its done screen is never trained on (the same rule as eyetrack/recordings.py)."""
        return bool(self.meta.get("ended")) and not self.meta.get("aborted")

    @property
    def full(self):
        """A complete recording (not a top-up): can be held out to test a model."""
        m = self.meta
        return bool(m.get("ended")) and not m.get("aborted") and not m.get("topup") and m.get("note") != "top-up" \
            and sum(1 for r in self.rows if r["settle"] != "1") > 15000

    def _read_rows(self):
        p = self.folder / "labels.csv"
        if not p.exists():
            return []
        sizes = {e: (self.folder / f"{e}.bin").stat().st_size if (self.folder / f"{e}.bin").exists() else 0 for e in EYES}
        rows = []
        with open(p, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row.get("kind") == "message" or row.get("eye") not in EYES:
                    continue
                try:
                    off, ln = int(row["byte_offset"]), int(row["byte_len"])
                except (KeyError, ValueError):
                    continue
                if off + ln > sizes[row["eye"]]:
                    break                                  # still being written
                rows.append(row)
        start = {}
        for r in rows:
            t = _num(r.get("t_session"))
            s = r.get("step_index") or "0"
            if not math.isnan(t):
                start[s] = min(start.get(s, t), t)
        for r in rows:
            t = _num(r.get("t_session"))
            r["_t"] = t
            r["_t_in_step"] = t - start.get(r.get("step_index") or "0", t) if not math.isnan(t) else NAN
        return rows

    def label(self, row, opts):
        """Label vector for one row, or None when the row is not used."""
        eye = row["eye"]
        side = "l" if eye == "left" else "r"
        phase = row.get("phase", "")
        pid = PHASE_ID.get(phase, 0)
        openness = _num(row.get(f"openness_{side}"))
        old = not self.labelled
        if row.get("settle") == "1":
            # the start of a wink (older sessions only): only the eye that stays open, once the prompt has been heard
            if not (old and opts.get("wink_onset", True) and phase in ("wink_left", "wink_right") and openness > 0.5
                    and row["_t_in_step"] >= WINK_ONSET_S):
                return None
        yaw, pitch = _num(row.get("target_yaw_deg")), _num(row.get("target_pitch_deg"))
        valid = _num(row.get(f"gaze_valid_{side}", "1"))
        if math.isnan(valid):
            valid = 1.0 if (math.isnan(openness) or openness >= 0.6) else 0.0
        squint = _num(row.get("squint"))
        so = opts.get("squint_open", SQUINT_OPEN)
        if old and so is not None:
            if phase == "squint" and math.isnan(openness):
                openness = 1.0 - (1.0 - so) * (1.0 if math.isnan(squint) else squint)
            elif phase == "slow_squint" and math.isnan(openness) and not math.isnan(squint):
                openness = 1.0 - (1.0 - so) * squint
        gaze_ok = valid >= 0.5 and not math.isnan(yaw) and not math.isnan(pitch)
        if gaze_ok and not opts.get("squint_gaze", True) and phase in ("squint", "slow_squint", "closed_tight"):
            gaze_ok = False
        if gaze_ok:
            yaw, pitch = eye_direction(yaw, pitch, eye, self.ipd_m, self.dist_m)
            if eye == "right":
                yaw = -yaw
            # a dot further out than the eyes turn: the head moved (world-fixed dots), the eye isn't on it
            gaze_ok = abs(yaw) <= MAX_GAZE_DEG and abs(pitch) <= MAX_GAZE_DEG
        if not gaze_ok:
            yaw = pitch = NAN
        settle = row.get("settle") == "1"
        return [yaw, pitch, openness, squint, _num(row.get("wide")), 0.0 if eye == "left" else 1.0,
                1.0 if gaze_ok else 0.0, float(pid), _num(row.get("brow_up")), _num(row.get("brow_down")),
                1.0 if settle else 0.0, NAN, NAN, 0.0 if (not settle and openness <= SHUT_OPEN) else NAN]

    def _bare_label(self, row):
        """A marked frame the other labels leave out (in a prompt's settle time): its pupil label only."""
        y = [NAN] * NCOL
        y[EYE] = 0.0 if row["eye"] == "left" else 1.0
        y[GAZE_OK] = 0.0
        y[PHASE] = float(PHASE_ID.get(row.get("phase", ""), 0))
        y[ONSET] = 1.0 if row.get("settle") == "1" else 0.0
        return y

    def blink_targets(self, crop):
        """Openness labels for natural blinking, from the images: {(frame_id, eye): openness}.

        Per blink prompt and eye, each frame's crop (BLINK_SIZE) is compared with the prompt's median frame, which is the
        open eye (blinks are a small part of a prompt): d = mean absolute difference. A blink is a run of frames over
        median(d) + 4 MAD + 3, at most BLINK_MAX_S long. Its frames get openness 1 - (d - base) / (peak - base), clipped
        to 0..1, where base = median(d) and peak = the prompt's median blink peak (a full blink); so a partial blink is
        labelled partly open. Frames under the threshold and more than BLINK_EDGE frames from a blink are labelled open (1).
        A prompt whose typical blink changes the image less than BLINK_MIN_RISE over base is left unlabelled.
        """
        groups = {}
        for r in self.rows:
            if r.get("phase") in BLINK_PHASES and r.get("settle") != "1" and _key(r) is not None:
                groups.setdefault((r.get("step_index") or "0", r["eye"]), []).append(r)
        out = {}
        for (_, eye), rows in groups.items():
            rows.sort(key=lambda r: r["_t"])
            frames = self.decode(rows)
            ok = [(r, f) for r, f in zip(rows, frames) if f is not None]
            if len(ok) < 30:
                continue
            rows = [r for r, _ in ok]
            ims = np.stack([prep_eye(f, eye, BLINK_SIZE, crop.get(eye) if crop else None, mirror=False,
                                     offset=self.slip_offset.get(eye))
                            for _, f in ok]).astype(np.float32)
            d = np.abs(ims - np.median(ims, 0)).mean((1, 2))
            base = float(np.median(d))
            thr = base + 4.0 * float(np.median(np.abs(d - base))) + 3.0
            t = np.array([r["_t"] for r in rows])
            events, i = [], 0
            while i < len(d):
                if d[i] <= thr:
                    i += 1
                    continue
                j = i
                while j < len(d) and d[j] > thr:
                    j += 1
                events.append((i, j))
                i = j
            blinks = [(i, j) for i, j in events if t[j - 1] - t[i] <= BLINK_MAX_S]
            if not blinks:
                continue
            peak = float(np.median([d[i:j].max() for i, j in blinks]))
            if peak - base < BLINK_MIN_RISE:
                continue
            near = np.zeros(len(d), bool)
            for i, j in events:
                near[max(0, i - BLINK_EDGE):j + BLINK_EDGE] = True
            for k, r in enumerate(rows):
                if not near[k]:
                    out[_key(r)] = 1.0
            for i, j in blinks:
                for k in range(i, j):
                    out[_key(rows[k])] = float(min(max(1.0 - (d[k] - base) / (peak - base), 0.0), 1.0))
        return out

    def pupil_targets(self):
        """Pupil labels from the marks: {(frame_id, eye): (x, y, visible)}, x and y in pixels of the unmirrored camera frame
        (NaN when not visible). Sets pupil_stats (marks used, frames labelled, frames dropped).
          - Every mark labels its own frame.
          - A visible mark on a fixation prompt (PUPIL_FIXATION) labels the prompt's other frames of that eye, after the
            settle time and up to PROPAGATE_S from it.
          - Pursuit (PUPIL_PURSUIT): the frames between two visible marks at most PURSUIT_GAP_S apart get the position
            interpolated in time.
          - Each such frame's pupil is found again by matching the marked frame's eye patch near that position; the frame is
            dropped when the patch moved more than MOVE_PX (a saccade) or no longer matches (MATCH_MIN: a blink, the lid).
          - closed and not_visible marks label only their frame; a prompt that says the eye is shut is already labelled
            not visible (label()).
        """
        groups, rows_of = {}, {}
        for r in self.rows:
            k = _key(r)
            if k is None:
                continue
            g = (r.get("step_index") or "0", r["eye"])
            rows_of.setdefault(g, []).append(r)
            if k in self.marks:
                groups.setdefault(g, []).append(r)
        out, dropped = {}, 0
        for g, marked in groups.items():
            for r in marked:
                m = self.marks[_key(r)]
                out[_key(r)] = (m["pupil"][0], m["pupil"][1], 1.0) if m["state"] == "visible" else (NAN, NAN, 0.0)
            seen = [(r["_t"], r, self.marks[_key(r)]) for r in marked if self.marks[_key(r)]["state"] == "visible"
                    and not math.isnan(r["_t"])]
            phase = marked[0].get("phase", "")
            if not seen or phase not in PUPIL_FIXATION + PUPIL_PURSUIT:
                continue
            seen.sort(key=lambda s: s[0])
            cands = [r for r in rows_of[g] if r.get("settle") != "1" and _key(r) not in self.marks and not math.isnan(r["_t"])]
            plan = []           # (row, predicted position, the mark whose patch is matched)
            for r in cands:
                t = r["_t"]
                if phase in PUPIL_FIXATION:
                    near = min(seen, key=lambda s: abs(s[0] - t))
                    if abs(near[0] - t) <= PROPAGATE_S:
                        plan.append((r, near[2]["pupil"], near))
                else:
                    for a, b in zip(seen, seen[1:]):
                        if a[0] < t < b[0] and b[0] - a[0] <= PURSUIT_GAP_S:
                            f = (t - a[0]) / (b[0] - a[0])
                            pa, pb = a[2]["pupil"], b[2]["pupil"]
                            plan.append((r, (pa[0] + f * (pb[0] - pa[0]), pa[1] + f * (pb[1] - pa[1])),
                                         a if f < 0.5 else b))
                            break
            if not plan:
                continue
            refs = {id(s[1]): s for _, _, s in plan}
            ref_rows = [s[1] for s in refs.values()]
            frames = self.decode(ref_rows + [p[0] for p in plan])
            blur = [None if f is None else cv2.GaussianBlur(f.astype(np.float32), (0, 0), 1.0) for f in frames]
            ref_img = {id(r): b for r, b in zip(ref_rows, blur)}
            for (r, pred, s), img in zip(plan, blur[len(ref_rows):]):
                ref = ref_img[id(s[1])]
                if img is None or ref is None or img.shape != ref.shape:
                    dropped += 1
                    continue
                iris = s[2]["iris_r"]
                half = int(round(min(max(1.2 * iris, 8), 30))) if iris else max(8, int(round(0.07 * min(img.shape))))
                x, y, score = _match(ref, s[2]["pupil"], img, pred, half, int(math.ceil(MOVE_PX)) + 3)
                if score >= MATCH_MIN and math.hypot(x - pred[0], y - pred[1]) <= MOVE_PX:
                    out[_key(r)] = (x, y, 1.0)
                else:
                    dropped += 1
        self.pupil_stats = {"marks": sum(len(v) for v in groups.values()), "frames": len(out),
                            "visible": sum(1 for v in out.values() if v[2] > 0.5), "dropped": dropped}
        return out

    def decode(self, rows):
        """Grey camera frames of rows (None where a JPEG does not decode)."""
        files = {e: open(self.folder / f"{e}.bin", "rb") for e in EYES}
        try:
            out = []
            for r in rows:
                f = files[r["eye"]]
                f.seek(int(r["byte_offset"]))
                out.append(cv2.imdecode(np.frombuffer(f.read(int(r["byte_len"])), np.uint8), cv2.IMREAD_GRAYSCALE))
            return out
        finally:
            for f in files.values():
                f.close()

    def load(self, size, crop, opts=None):
        """(images uint8 [N, size, size], labels float32 [N, NCOL], step index int64 [N]). Pupil labels (from the marks)
        are mapped into the network input: crop (moved by the recording's slip offset), scale to 0..1, mirror the right
        eye."""
        opts = opts or {}
        pupils = self.pupil_targets() if self.marks else {}
        blinks = self.blink_targets(crop) if opts.get("blink_labels", True) else {}
        keep, labels = [], []
        for r in self.rows:
            y = self.label(r, opts)
            if y is None and _key(r) in pupils:
                y = self._bare_label(r)
            b = blinks.get(_key(r))
            if y is not None and b is not None:
                y[OPEN] = b
                if b < BLINK_GAZE_OPEN:
                    y[YAW] = y[PITCH] = NAN
                    y[GAZE_OK] = 0.0
                if b <= SHUT_OPEN:
                    y[PUP_VIS] = 0.0
            if y is not None:
                keep.append(r)
                labels.append(y)
        ims, ys, groups = [], [], []
        for r, y, g in zip(keep, labels, self.decode(keep)):
            if g is None:
                continue
            eye = r["eye"]
            off = self.slip_offset.get(eye) or (0, 0)
            ims.append(prep_eye(g, eye, size, crop.get(eye) if crop else None, offset=off))
            p = pupils.get(_key(r))
            if p is not None:
                y[PUP_X] = y[PUP_Y] = NAN
                y[PUP_VIS] = p[2]
                if p[2] > 0.5:
                    x0, y0, w, h = crop_px(crop[eye], g.shape[1], g.shape[0]) if crop else (0, 0, g.shape[1], g.shape[0])
                    if crop:
                        x0, y0 = x0 + int(round(off[0])), y0 + int(round(off[1]))
                    u, v = (p[0] - x0) / w, (p[1] - y0) / h
                    if eye == "right":
                        u = 1.0 - u
                    if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
                        y[PUP_X], y[PUP_Y] = u, v
                    else:
                        y[PUP_VIS] = NAN          # outside the eye crop: the network can't see it
            ys.append(y)
            groups.append(int(r.get("step_index") or 0))
        if not ims:
            return np.zeros((0, size, size), np.uint8), np.zeros((0, NCOL), np.float32), np.zeros((0,), np.int64)
        return np.stack(ims), np.asarray(ys, np.float32), np.asarray(groups, np.int64)


def find_sessions(*dirs):
    out = []
    for d in dirs:
        d = Path(d)
        if d.is_dir():
            out += sorted(p for p in d.iterdir() if p.is_dir() and (p / "labels.csv").exists())
    return out


# ----------------------------------------------------------------------------------------------- automatic crop
def auto_crop(sessions, every=3, cover=0.9, min_frac=0.6, max_frac=0.8):
    """Per eye, the square where the image follows the gaze: per pixel, how much of its brightness a quadratic in the
    dot's direction explains (R^2) over the fixation prompts; the smallest square holding `cover` of that (above the
    median), clamped to min_frac..max_frac of the frame. Falls back to DEFAULT_CROP without enough fixations. Frames are
    lined up first (moved back by each recording's slip offset), so the square fits the lined-up recordings."""
    crop = {}
    for eye in EYES:
        r2s, shape = [], None
        for s in sessions:
            rows = [r for r in s.rows if r["eye"] == eye and r.get("settle") != "1"
                    and PHASE_ID.get(r.get("phase", ""), 0) in FIXATION]
            rows = rows[::every]
            labs = [s.label(r, {}) for r in rows]
            pick = [(r, y) for r, y in zip(rows, labs) if y is not None and y[GAZE_OK] > 0.5]
            if len(pick) < 200:
                continue
            frames = s.decode([r for r, _ in pick])
            off = s.slip_offset.get(eye)
            if off:
                frames = [None if f is None else slip.shift(f, -off[0], -off[1]) for f in frames]
            ok = [(f, y) for f, y in zip(frames, (y for _, y in pick)) if f is not None]
            if shape is None:
                shape = ok[0][0].shape
            ok = [(f, y) for f, y in ok if f.shape == shape]
            X = np.stack([cv2.resize(f, (100, 100), interpolation=cv2.INTER_AREA) for f, _ in ok]).reshape(len(ok), -1)
            X = X.astype(np.float32)
            yy = np.array([y[YAW] for _, y in ok], np.float32) / 20
            pp = np.array([y[PITCH] for _, y in ok], np.float32) / 20
            if eye == "right":
                yy = -yy                       # labels are mirrored; the frame here is not
            A = np.stack([np.ones_like(yy), yy, pp, yy * yy, pp * pp, yy * pp], 1)
            coef, *_ = np.linalg.lstsq(A, X, rcond=None)
            res = X - A @ coef
            r2s.append((1 - res.var(0) / np.maximum(X.var(0), 1e-3)).reshape(100, 100))
        if not r2s:
            crop[eye] = DEFAULT_CROP[eye]
            continue
        h, w = shape
        r2 = cv2.resize(cv2.GaussianBlur(np.mean(r2s, 0).astype(np.float32), (0, 0), 2), (w, h))
        wgt = np.clip(r2 - np.median(r2), 0, None)
        wgt /= max(float(wgt.sum()), 1e-9)
        n = min(w, h)
        best = None
        for side in range(int(n * min_frac), int(n * max_frac) + 1, 2):
            for y0 in range(0, h - side + 1, 2):
                c = np.concatenate([[0.0], np.cumsum(wgt[y0:y0 + side].sum(0))])
                mass = c[side:] - c[:-side]
                x0 = int(np.argmax(mass))
                if mass[x0] >= cover:
                    best = (x0, y0, side)
                    break
            if best:
                break
        if best is None:
            side = int(n * max_frac)
            ys, xs = np.mgrid[0:h, 0:w]
            cx, cy = float((wgt * xs).sum()), float((wgt * ys).sum())
            best = (int(min(max(cx - side / 2, 0), w - side)), int(min(max(cy - side / 2, 0), h - side)), side)
        x0, y0, side = best
        crop[eye] = (x0 / w, y0 / h, (x0 + side) / w, (y0 + side) / h)
    return crop
