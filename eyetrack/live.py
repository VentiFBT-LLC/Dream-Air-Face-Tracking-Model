"""Live eye tracking: camera frames -> your model -> calibration -> clean-up -> VRCFT.

Ported from Facet's eye tracking (app/Eye/EyeModel.cs, EyePreprocess.cs EyeInputSpec, EyePost.cs, EyeFilters.cs,
EyeEngine.cs, EyeProtocol.cs EyeQuickCalibration), which built on this app's earlier live.py.

Steps, in order:
  1. the model (facet-eye v3: each eye's crop; older models: the whole frame), reloaded when the trainer writes a new one
  2. the per-eye calibration (calibration.json: gaze fit, recentre, the eyelid curve, squint and wide ranges)
  3. the outlier gate: gaze readings the model is unsure of, eyes pointing apart, and one-frame jumps are dropped
  4. "independent" (default): each eye's own gaze and eyelid; a lost eye borrows the other's gaze; both eyes starting
     to close together is a blink; a measured wink never pulls the open eye shut.
     "fused": one confident gaze plus a small vergence, eyelids pulled together unless it's a real wink
  5. One Euro filters, eyelids that never slow down a blink, the auto-align (keep gaze aligned), pupils

The headset slip follower (facet_eye.slip.SlipFollower, one per eye) moves each eye's crop to where the face sits in the
camera picture now, against the model's trained reference (model_meta.json slip_reference) or one taken live after a
gaze calibration (and once 2 s after tracking starts).
"""
import json
import math
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from facet_eye.data import crop_px, eye_direction, prep_eye, to_input
from facet_eye.slip import OPEN_MIN as SLIP_OPEN_MIN, PEAK_MIN as SLIP_PEAK_MIN, Reference as SlipReference, SlipFollower

from .calibration import WINK_OPEN_ABOVE_DEFAULT, EyeCalibration, SECTION_GAZE, SECTION_RECENTRE
from .config import DEFAULTS, resolve_path
from .mjpeg import decode_gray
from .osc import OscSender

EYES = ("left", "right")
NAN = float("nan")
_LIVE = DEFAULTS["live"]
# a camera frame older than this counts as that eye missing
STALE_FRAME_S = 0.5
# without a trained slip reference, a live one is taken this long after tracking starts
SLIP_AUTO_CAPTURE_S = 2.0
# the slip follower's measures failing this long while the eye is open counts as the headset moved
SLIP_LOST_S = 5.0


def _clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def _isnan(v):
    return v != v


# --------------------------------------------------------------------------- filters
class OneEuro:
    """One Euro filter (Casiez, Roussel & Vogel, 2012). The first sample passes through."""

    def __init__(self, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = None
        self.dx = 0.0
        self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        """The next sample passes through (the derivative is kept)."""
        self.x, self.t = None, None

    def set(self, x, t):
        """Sets the state without filtering."""
        self.x, self.t = x, t

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.t, self.dx = x, t, 0.0
            return x
        dt = max(t - self.t, 1e-4)
        self.t = t
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * abs(self.dx)
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        return self.x


# The highest "under this the eye is shut" level: above it only a fast drop latches a blink, so a lid lowered slowly or
# held half-way shows as it is instead of snapping shut. The lowest close-below the blink section sets is CLOSE_BELOW_MIN.
CLOSE_BELOW_MAX = 0.35
CLOSE_BELOW_MIN = 0.2


class LidFilter:
    """Eyelid smoothing that never slows down a blink: closing follows at once, opening is smoothed, and a quick drop is a
    blink held fully closed for at least min_closed_s (VRChat only samples the value now and then).

    The blink condition: a fall of at least `drop` within the window to under 0.6, or under `close_below` (never above
    CLOSE_BELOW_MAX). `confirm_frames`: the latch needs that many frames in a row meeting the condition, unless the caller
    says the frame is part of a blink of both eyes. `keep_closed`: a latched blink is not released this frame (the other
    eye of a blink of both eyes is still shut).
    """

    def __init__(self, min_cutoff, beta, drop=0.3, window_s=0.12, min_closed_s=0.09, close_below=0.35):
        self.open_f = OneEuro(min_cutoff, beta)
        self.drop, self.window_s, self.min_closed_s, self.close_below = drop, window_s, min_closed_s, close_below
        self.confirm_frames = 1
        self.hist = []           # [(t, x)] within the window
        self.value = None
        self.blink_until = 0.0
        self.in_blink = False
        self.blink_start = float("-inf")
        self._run = 0

    @property
    def shut_below(self):
        return min(self.close_below, CLOSE_BELOW_MAX)

    @property
    def hist_max(self):
        return max((v for _, v in self.hist), default=float("-inf"))

    @property
    def hist_last(self):
        return self.hist[-1][1]

    def blink_condition(self, x, t):
        """Whether x at t meets the blink condition, without changing the filter."""
        m = x
        for tt, v in self.hist:
            if t - tt <= self.window_s and v > m:
                m = v
        return (m - x >= self.drop and x < 0.6) or x < self.shut_below

    def __call__(self, x, t, agreed=False, keep_closed=False):
        self.hist = [(tt, v) for tt, v in self.hist if t - tt <= self.window_s]
        self.hist.append((t, x))
        recent_max = self.hist_max
        cond = (recent_max - x >= self.drop and x < 0.6) or x < self.shut_below
        self._run = self._run + 1 if cond else 0
        if cond and (self.in_blink or self._run >= self.confirm_frames or agreed):
            if not self.in_blink:
                self.blink_until = t + self.min_closed_s
                self.blink_start = t
            self.in_blink = True
        elif self.in_blink and x > 0.5 and t >= self.blink_until and not keep_closed:
            self.in_blink = False
        if self.in_blink or t < self.blink_until:
            self.value = 0.0
            self.open_f.set(0.0, t)
            return 0.0
        if self.value is not None and x < self.value:
            self.value = x                     # closing: no lag
            self.open_f.set(x, t)
            return x
        self.value = self.open_f(x, t)
        return self.value


# --------------------------------------------------------------------------- model
class InputSpec:
    """How a model wants its input made, from its model_meta.json. Older models (no "format"): the whole frame. facet-eye
    v3: each eye's crop rectangle first. Then both: INTER_AREA to size x size, the right eye mirrored, to_input."""
    FORMAT = "facet-eye"
    VERSION = 3

    def __init__(self, size=112, mirror_right=True, crop=None):
        self.size, self.mirror_right, self.crop = size, mirror_right, crop

    @property
    def facet_model(self):
        """A facet-eye v3 model (held-out metrics, a crop per eye); False for older models."""
        return self.crop is not None

    @classmethod
    def from_meta(cls, meta):
        """(spec, None), or (None, what to tell the user) when this app can't run the model."""
        meta = meta or {}

        def num(k):
            v = meta.get(k)
            return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None
        s = num("input_size")
        size = int(s) if s is not None and 8 <= s <= 1024 and s == math.floor(s) else 112
        m = meta.get("right_eye_mirrored")
        mirror = m if isinstance(m, bool) else True
        fmt = meta.get("format")
        if fmt is None:
            return cls(size, mirror, None), None
        if fmt != cls.FORMAT:
            return None, f"This eye model's format ({fmt}) is not one this app knows."
        version = num("version") or 0.0
        if math.floor(version) > cls.VERSION:
            return None, "This eye model needs a newer version of this app."
        if math.floor(version) != cls.VERSION:
            return None, f"This eye model's version ({version:g}) is not one this app knows."
        if meta.get("resize") != "area" or meta.get("normalise") != "per_image_std4":
            return None, (f"This eye model's preprocessing ({meta.get('resize') or '?'}, {meta.get('normalise') or '?'}) "
                          "is not one this app knows.")
        inp = meta.get("input")
        if isinstance(inp, dict) and "channels" in inp and inp["channels"] != ["image", "eye_id"]:
            return None, "This eye model's input channels are not the ones this app makes."
        crops = {}
        cd = meta.get("crop") if isinstance(meta.get("crop"), dict) else {}
        for e in EYES:
            r = cd.get(e)
            ok = isinstance(r, list) and len(r) == 4 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in r)
            if ok:
                r = [float(v) for v in r]
                ok = all(0 <= v <= 1 for v in r) and r[2] > r[0] and r[3] > r[1]
            if not ok:
                return None, f"This eye model's {e} eye crop is missing or not a rectangle."
            crops[e] = r
        return cls(size, mirror, crops), None

    def crop_rect(self, eye, w, h, offset=None):
        """The eye's crop in a w x h frame in pixels (x, y, cw, ch), as prep_eye cuts it (moved by the slip offset, whole
        camera px (dx, dy)); the whole frame for older models."""
        if self.crop is None:
            return 0, 0, w, h
        x, y, cw, ch = crop_px(self.crop[eye], w, h)
        if offset:
            x, y = x + int(round(offset[0])), y + int(round(offset[1]))
        return x, y, cw, ch

    def input_to_camera(self, eye, u, v, w, h, offset=None):
        """A point in the model's input as displayed (the right eye unmirrored), 0..1 each way with 0 the left or top edge,
        to camera pixels (continuous: pixel (0, 0)'s centre is (0.5, 0.5))."""
        x, y, cw, ch = self.crop_rect(eye, w, h, offset)
        return x + u * cw, y + v * ch

    def camera_to_input(self, eye, x, y, w, h, offset=None):
        cx, cy, cw, ch = self.crop_rect(eye, w, h, offset)
        return (x - cx) / cw, (y - cy) / ch

    def prep(self, gray, eye, offset=None):
        """The model's 8-bit input for one camera frame, as the model sees it (the right eye mirrored); offset: the slip
        follower's (dx, dy) camera px the crop moves by."""
        return prep_eye(gray, eye, self.size, rect=self.crop[eye] if self.crop else None, mirror=self.mirror_right,
                        offset=offset)


class Predictor:
    """Runs model.onnx of the models folder: both eyes in one batch, each made as model_meta.json says, the right eye's
    yaw negated back, eyes beyond 70 degrees or not finite dropped. The folder is checked every 2 s; a new model.onnx loads
    in the background and replaces the running one unless it is worse (Predictor.worse) or this app can't run it."""
    RELOAD_CHECK_S = 2.0
    # how much worse a held-out error may be (the held-out recordings of the two models may differ)
    HELD_OUT_MARGIN = 1.1

    def __init__(self, models_dir, log=print, threads=1):
        self.dir = Path(models_dir)
        self.log = log
        self.threads = max(1, int(threads))
        self._run_lock = threading.Lock()
        self._load_lock = threading.Lock()
        self.sess = None
        self.meta = {}
        self.spec = InputSpec()
        self.scale = 20.0
        self.gaze_err = NAN
        self.held_out = False
        self.pupil_index = -1
        self.mtime = None
        self.loads = 0
        self.last_error = None
        self._input_name = "input"
        self._last_check = float("-inf")
        self._pending = None
        self.reload(force=True)

    @property
    def ready(self):
        return self.sess is not None

    @property
    def size(self):
        return self.spec.size

    @property
    def has_pupil_output(self):
        return self.sess is not None and self.pupil_index >= 0

    @staticmethod
    def worse(new_err, new_held_out, old_err, old_held_out):
        """The worse-model guard. Both errors held out (both facet-eye v3): a new one over HELD_OUT_MARGIN times the
        running one's is worse. Otherwise one above 3 degrees and 1.5 times the running one's. Unknown errors never block."""
        if not (old_err > 0 and new_err > 0):
            return False
        if new_held_out and old_held_out:
            return new_err > Predictor.HELD_OUT_MARGIN * old_err
        return new_err > 3.0 and new_err > 1.5 * old_err

    def _say(self, text):
        self.last_error = text
        try:
            self.log(text)
        except Exception:
            pass

    def reload(self, force=False):
        """Loads model.onnx when its modification time changed. Without force it only looks every 2 s. True when a new
        model now runs."""
        with self._load_lock:
            now = time.perf_counter()
            if not force and now - self._last_check < self.RELOAD_CHECK_S:
                return False
            self._last_check = now
            p = self.dir / "model.onnx"
            try:
                mtime = p.stat().st_mtime_ns
            except OSError:
                return False
            if mtime == self.mtime:
                return False
            try:
                data = p.read_bytes()
                meta_p = self.dir / "model_meta.json"
                meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
                if not isinstance(meta, dict):
                    meta = {}
                spec, refusal = InputSpec.from_meta(meta)
                sess = self._open(data) if spec is not None else None
            except Exception as exc:  # file may be mid-write: try again shortly
                self._say(f"Couldn't load the model yet ({exc}).")
                return False
            if spec is None:
                self.mtime = mtime          # not retried until the file changes
                self._say(refusal)
                return False
            m = meta.get("metrics")
            new_err = m.get("gaze_err_deg") if isinstance(m, dict) else None
            new_err = float(new_err) if isinstance(new_err, (int, float)) and not isinstance(new_err, bool) else NAN
            if self.sess is not None and self.worse(new_err, spec.facet_model, self.gaze_err, self.held_out):
                self.mtime = mtime
                held = "held-out " if spec.facet_model and self.held_out else ""
                self._say(f"Ignored a new model that is worse ({held}gaze error {new_err:.1f}° vs {self.gaze_err:.1f}°).")
                return False
            names = [o.name for o in sess.get_outputs()]
            g = meta.get("gaze_scale_deg")
            with self._run_lock:
                self.sess, self.meta, self.spec, self.mtime = sess, meta, spec, mtime
                self.scale = float(g) if isinstance(g, (int, float)) and not isinstance(g, bool) else 20.0
                self.gaze_err, self.held_out = new_err, spec.facet_model
                self.pupil_index = names.index("pupil") if "pupil" in names else -1
                self._input_name = sess.get_inputs()[0].name
                self.loads += 1
            self.last_error = None
            try:
                self.log("Loaded eye model" + (f" (gaze error {new_err:.2f}°)" if new_err > 0 else "") + ".")
            except Exception:
                pass
            return True

    def _open(self, data):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # no busy-waiting between frames: the threads would otherwise spin on cores a VR game needs
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        sess = ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
        n = len(sess.get_outputs())
        if n < 5:
            raise ValueError(f"model.onnx has {n} outputs; the eye model has at least 5 (gaze, gaze_logvar, openness, squint, wide)")
        return sess

    def _poll(self):
        """Checks the folder in the background (never stalls tracking while a new model loads)."""
        p = self._pending
        if p is not None and p.is_alive():
            return
        if time.perf_counter() - self._last_check < self.RELOAD_CHECK_S:
            return
        self._pending = threading.Thread(target=self.reload, daemon=True)
        self._pending.start()

    def prep(self, gray, eye, offset=None):
        """What the running model sees of one camera frame (8-bit, size x size, the right eye mirrored)."""
        return self.spec.prep(gray, eye, offset)

    def input_to_camera(self, eye, u, v, frame_w, frame_h, offset=None):
        """A point in the model's input as displayed (e.g. the pupil output's u, v) to camera pixels (x, y)."""
        return self.spec.input_to_camera(eye, u, v, frame_w, frame_h, offset)

    def predict(self, grays, offsets=None):
        """grays: {'left': img or None, 'right': img or None} -> {eye: dict}; an eye not seen is absent. offsets: {eye:
        (dx, dy)} the slip follower's crop offsets (None: not moved)."""
        self._poll()
        eyes = [e for e in EYES if grays.get(e) is not None]
        if not eyes:
            return {}
        offsets = offsets or {}
        with self._run_lock:
            sess, spec, scale, pidx = self.sess, self.spec, self.scale, self.pupil_index
            if sess is None:
                return {}
            u8 = np.stack([spec.prep(grays[e], e, offsets.get(e)) for e in eyes])
            x = to_input(u8, [0.0 if e == "left" else 1.0 for e in eyes])
            res = sess.run(None, {self._input_name: x})
        gaze, logvar, op, sq, wd = res[:5]
        bu = res[5] if len(res) > 5 else None
        bd = res[6] if len(res) > 6 else None
        pu = res[pidx] if 0 <= pidx < len(res) else None
        out = {}
        for i, e in enumerate(eyes):
            yaw, pitch = float(gaze[i, 0]) * scale, float(gaze[i, 1]) * scale
            if not (math.isfinite(yaw) and math.isfinite(pitch)) or abs(yaw) > 70 or abs(pitch) > 70:
                continue   # nonsense output (e.g. no eye in view): this eye is not seen
            if e == "right":
                yaw = -yaw
            d = {"yaw": yaw, "pitch": pitch, "logvar": float(logvar[i, 0] + logvar[i, 1]) / 2.0,
                 "open": float(op[i, 0]), "squint": float(sq[i, 0]), "wide": float(wd[i, 0]),
                 "brow_up": float(bu[i, 0]) if bu is not None else 0.0,
                 "brow_down": float(bd[i, 0]) if bd is not None else 0.0, "pupil": None}
            if pu is not None and pu.shape[0] > i and pu.size >= (i + 1) * 3:
                u, v, logit = (float(a) for a in pu[i, :3])
                if math.isfinite(u) and math.isfinite(v) and not math.isnan(logit):
                    if e == "right" and spec.mirror_right:
                        u = 1.0 - u
                    d["pupil"] = (u, v, 1.0 / (1.0 + math.exp(-_clip(logit, -60.0, 60.0))))
            out[e] = d
        return out


# --------------------------------------------------------------------------- post-processing
class GateCounters:
    """Frames rejected or held by each rule of the outlier gate."""
    __slots__ = ("confidence", "disagreement", "jump_held", "hold_expired", "lid_dip", "wink_guard")

    def __init__(self):
        for k in self.__slots__:
            setattr(self, k, 0)

    def as_dict(self):
        return {k: getattr(self, k) for k in self.__slots__}


def certainty(logvar, gate_logvar_abs=-2.5):
    """The model's certainty about an eye's gaze, 0..1, from its log-variance: 1 at -6 falling linearly to 0 at
    gate_logvar_abs (where the gate drops the eye)."""
    return _clip((gate_logvar_abs - logvar) / max(0.5, gate_logvar_abs + 6.0), 0.0, 1.0)


def _conf(logvar):
    return math.exp(-0.5 * max(-6.0, min(6.0, logvar)))


class PostProcessor:
    """eye_mode "independent" (default): each eye on its own. "fused": one fused gaze plus vergence, eyelids pulled
    together. Both with the outlier gate when outlier_gate is on. The mode and the gate are read once, at construction;
    everything else (offsets, filter settings, gains) from the live config dict as it is now.

    Call: post(p, t, cal=None) with p = {eye: calibrated prediction (EyeCalibration.apply)}, an absent eye missing or
    None; cal: the calibration that made it (the user's wink and blink measurements). Returns the output dict.
    """
    MEDIAN_WINDOW, MEDIAN_MIN_SAMPLES = 61, 15
    CLEARLY_WORSE = 0.5          # gate rule 2 (independent): under this fraction of the other eye's weight
    PAIR_HOLD_MAX_S, PAIR_OPEN_BELOW, PAIR_CLOSE_BELOW = 0.5, 0.65, 0.4
    LID_DROP_DEFAULT = 0.3
    _FUSED = 2                   # jump-hold slot of the fused gaze (0 left, 1 right)

    def __init__(self, lc):
        self.lc = lc
        g = self._g
        self.gate = bool(g("outlier_gate"))
        self.independent = str(g("eye_mode")).lower() != "fused"
        gc, gb, lc_, lb = g("gaze_min_cutoff"), g("gaze_beta"), g("lid_min_cutoff"), g("lid_beta")
        self.f_yaw, self.f_pitch, self.f_verg = OneEuro(gc, gb), OneEuro(gc, gb), OneEuro(0.5, 0.0)
        self.f_eye_yaw = [OneEuro(gc, gb), OneEuro(gc, gb)]
        self.f_eye_pitch = [OneEuro(gc, gb), OneEuro(gc, gb)]
        self.f_squint = [OneEuro(lc_, lb), OneEuro(lc_, lb)]
        self.f_wide = [OneEuro(lc_, lb), OneEuro(lc_, lb)]
        self.f_brow_up = [OneEuro(lc_, lb), OneEuro(lc_, lb)]
        self.f_brow_down = [OneEuro(lc_, lb), OneEuro(lc_, lb)]
        cb = g("blink_close_below")
        self.lid = [LidFilter(lc_, lb, close_below=cb), LidFilter(lc_, lb, close_below=cb)]
        if self.gate:
            for f in self.lid:
                f.confirm_frames = max(1, int(g("lid_confirm_frames")))
        self.vergence = 0.0
        self.wink_frames = 0
        self.counters = GateCounters()
        self._logvars = ([], [])
        self._last_good_t = NAN
        # gate rule 3 per slot; held is also the gaze held while no eye gives one
        self._pending = [False] * 3
        self._has_held = [False] * 3
        self._held = [(0.0, 0.0)] * 3
        self._pend = [(0.0, 0.0)] * 3
        self._confirms = [0] * 3
        self._held_frames = [0] * 3
        # independent mode, per eye
        self._in = [(0.0, 0.0), (0.0, 0.0)]          # what went into the eye's gaze filter last
        self._off = [(0.0, 0.0), (0.0, 0.0)]         # this eye minus the other, last seen both valid
        self._from = [(0.0, 0.0), (0.0, 0.0)]        # the borrowed or held gaze when the eye came back
        self._return_t = [float("-inf")] * 2
        self._lost = [False, False]
        self._guard = [False, False]
        self._guard_level = [0.0, 0.0]
        self._last_t = None

    def _g(self, k):
        v = self.lc.get(k)
        return _LIVE[k] if v is None else v

    def reset_gaze(self):
        """After a calibration: the gaze filters start afresh."""
        self.f_yaw.reset()
        self.f_pitch.reset()
        for e in range(2):
            self.f_eye_yaw[e].reset()
            self.f_eye_pitch[e].reset()
            self._return_t[e] = float("-inf")
            self._lost[e] = False
        for k in range(3):
            self._pending[k] = False
            self._held_frames[k] = 0
            self._has_held[k] = False

    def _unsure(self, e, logvar):
        """Gate rule 1 for one present eye: whether its gaze is too uncertain. Its log-variance then joins the window."""
        win = self._logvars[e]
        bad = logvar > self._g("gate_logvar_abs") or (
            len(win) >= self.MEDIAN_MIN_SAMPLES and logvar > float(np.median(win)) + self._g("gate_logvar_rel"))
        win.append(logvar)
        if len(win) > self.MEDIAN_WINDOW:
            del win[0]
        return bad

    def _jump_hold(self, k, yaw, pitch):
        """Gate rule 3 for one slot: a gaze more than jump_deg from the last accepted one is held until the next frame(s)
        land within jump_confirm_deg of it (a saccade confirms itself, a glitch does not), never longer than
        jump_max_held_frames."""
        hy, hp = self._held[k]
        if not self._has_held[k] or math.hypot(yaw - hy, pitch - hp) <= self._g("jump_deg"):
            self._pending[k] = False
            self._held_frames[k] = 0
            return False
        py, pp = self._pend[k]
        if self._pending[k] and math.hypot(yaw - py, pitch - pp) <= self._g("jump_confirm_deg"):
            self._confirms[k] += 1
        else:
            self._pending[k] = True
            self._confirms[k] = 0
        self._pend[k] = (yaw, pitch)
        self._held_frames[k] += 1
        if self._confirms[k] >= self._g("jump_confirm_frames") or self._held_frames[k] > self._g("jump_max_held_frames"):
            self._pending[k] = False
            self._held_frames[k] = 0
            return False
        return True

    def __call__(self, p, t, cal=None):
        P = [p.get("left"), p.get("right")]
        if self.independent:
            return self._independent(P, t, cal)
        return self._fused(P, t)

    def _brows(self, e, bu, bd, avg_bu, avg_bd, t):
        link, gain = self._g("brow_link"), self._g("brow_gain")
        bu = _clip((bu + link * (avg_bu - bu)) * gain, 0.0, 1.0)
        bd = _clip((bd + link * (avg_bd - bd)) * gain, 0.0, 1.0)
        if bu > bd:
            bd = 0.0
        else:
            bu = 0.0
        return _clip(self.f_brow_up[e](bu, t), 0.0, 1.0), _clip(self.f_brow_down[e](bd, t), 0.0, 1.0)

    # ------------------------------------------------------------------ independent
    def _independent(self, P, t, cal):
        g = self._g
        gate = self.gate
        cb = g("blink_close_below")
        gabs = g("gate_logvar_abs")
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t
        pres = [P[0] is not None, P[1] is not None]
        opn, lid_f, w, cert = [1.0, 1.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]
        for e in range(2):
            if pres[e]:
                opn[e] = _clip(P[e]["open"], 0.0, 1.2)
            lid_f[e] = _clip((opn[e] - cb) / 0.3, 0.0, 1.0)
            if pres[e]:
                w[e] = _conf(P[e]["logvar"]) * lid_f[e]
                cert[e] = certainty(P[e]["logvar"], gabs)
        if gate:
            for e in range(2):
                if pres[e] and self._unsure(e, P[e]["logvar"]):
                    if w[e] > 0:
                        self.counters.confidence += 1
                    w[e] = 0.0
            # rule 2: converging and crossing are real; only eyes pointing apart (or split vertically) are not, and then
            # only a clearly less confident eye is dropped
            if w[0] > 0 and w[1] > 0 and (P[1]["yaw"] - P[0]["yaw"] > g("max_divergence_deg")
                                          or abs(P[0]["pitch"] - P[1]["pitch"]) > g("max_pitch_diff_deg")):
                if w[0] < self.CLEARLY_WORSE * w[1]:
                    w[0] = 0.0
                    self.counters.disagreement += 1
                elif w[1] < self.CLEARLY_WORSE * w[0]:
                    w[1] = 0.0
                    self.counters.disagreement += 1

        # each eye's own gaze, with gate rule 3 per eye
        valid = [w[0] > 1e-6, w[1] > 1e-6]
        own = [(0.0, 0.0), (0.0, 0.0)]
        any_ = held_any = False
        for e in range(2):
            if not valid[e]:
                continue
            y, pi = P[e]["yaw"], P[e]["pitch"]
            if gate and self._jump_hold(e, y, pi):
                y, pi = self._held[e]
                held_any = True
            else:
                self._held[e] = (y, pi)
                self._has_held[e] = True
            own[e] = (y, pi)
            any_ = True
        if gate and any_:
            self._last_good_t = t
        if held_any:
            self.counters.jump_held += 1
        if valid[0] and valid[1]:
            dy, dp = own[0][0] - own[1][0], own[0][1] - own[1][1]
            self._off = [(dy, dp), (-dy, -dp)]
        elif dt > 0:
            decay = g("borrow_offset_decay_s")
            k = math.exp(-dt / decay) if decay > 0 else 0.0
            self._off = [(a * k, b * k) for a, b in self._off]

        blend_s = g("borrow_blend_ms") / 1000.0
        yo, po = g("yaw_offset_deg"), g("pitch_offset_deg")
        sent, borrow = [(0.0, 0.0), (0.0, 0.0)], [False, False]
        for e in range(2):
            other = 1 - e
            if valid[e]:
                if self._lost[e]:
                    self._lost[e] = False
                    self._return_t[e] = t
                    self._from[e] = self._in[e]
                y, pi = own[e]
                if blend_s > 0 and t - self._return_t[e] < blend_s:
                    k = (t - self._return_t[e]) / blend_s
                    fy, fp = self._from[e]
                    y, pi = fy + k * (y - fy), fp + k * (pi - fp)
            else:
                self._lost[e] = True
                if valid[other]:
                    y, pi = own[other][0] + self._off[e][0], own[other][1] + self._off[e][1]
                    borrow[e] = True
                else:
                    y, pi = self._in[e]   # no eye sees: hold where this eye was looking
            self._in[e] = (y, pi)
            sent[e] = (self.f_eye_yaw[e](y, t) + yo, self.f_eye_pitch[e](pi, t) + po)
        gaze_valid = True
        if gate and not (t - self._last_good_t <= g("hold_ms") / 1000.0):
            gaze_valid = False
            self.counters.hold_expired += 1
        (yaw_l, pitch_l), (yaw_r, pitch_r) = sent
        self.vergence = yaw_l - yaw_r
        c_l = cert[0] * lid_f[0] if valid[0] else 0.0
        c_r = cert[1] * lid_f[1] if valid[1] else 0.0
        cs = c_l + c_r
        if cs > 1e-6:
            comb = ((c_l * yaw_l + c_r * yaw_r) / cs, (c_l * pitch_l + c_r * pitch_r) / cs)
        else:
            comb = ((yaw_l + yaw_r) / 2, (pitch_l + pitch_r) / 2)
        out = {"left_yaw": yaw_l, "left_pitch": pitch_l, "right_yaw": yaw_r, "right_pitch": pitch_r,
               "vergence": self.vergence, "combined_yaw": comb[0], "combined_pitch": comb[1],
               "conf_l": c_l, "conf_r": c_r, "weight_l": w[0], "weight_r": w[1],
               "present_l": pres[0], "present_r": pres[1], "borrow_l": borrow[0], "borrow_r": borrow[1],
               "gaze_valid": gaze_valid}

        # eyelids: each on its own; both eyes starting to close within the pairing window latch and reopen together
        pair_s = (cal.blink_pair_ms if cal is not None and not _isnan(cal.blink_pair_ms) else g("blink_pair_ms")) / 1000.0
        wink_above = cal.wink_open_above if cal is not None else WINK_OPEN_ABOVE_DEFAULT
        lid = self.lid
        lid_in = list(opn)
        for e in range(2):
            d = cal.eyes[e] if cal is not None else None
            lid[e].close_below = d.blink_close_below if d is not None and not _isnan(d.blink_close_below) else cb
            lid[e].drop = d.blink_drop if d is not None and not _isnan(d.blink_drop) else self.LID_DROP_DEFAULT
        for e in range(2):
            other = 1 - e
            other_shut = pres[other] and (lid[other].in_blink or lid[other].blink_condition(opn[other], t))
            floor = cal.wink_floor(e, _clip(1 - opn[other], 0.0, 1.0)) if cal is not None and pres[e] and other_shut else NAN
            if _isnan(floor):
                self._guard[e] = False
                continue
            if not self._guard[e] and not lid[e].in_blink and opn[e] >= wink_above:
                self._guard[e] = True
                self._guard_level[e] = min(1.0, opn[e])
            if not self._guard[e]:
                continue
            if opn[e] >= floor:
                lid_in[e] = max(opn[e], self._guard_level[e])
                self.counters.wink_guard += 1
            else:
                self._guard[e] = False   # closed beyond its wink dip: its own reading again (a blink of both eyes)
        cond_l = pres[0] and lid[0].blink_condition(lid_in[0], t)
        cond_r = pres[1] and lid[1].blink_condition(lid_in[1], t)
        was_l, was_r = lid[0].in_blink, lid[1].in_blink
        agree_l = (cond_l and cond_r) or (was_r and t - lid[1].blink_start <= pair_s)
        agree_r = (cond_l and cond_r) or (was_l and t - lid[0].blink_start <= pair_s)
        paired = (was_l and was_r and abs(lid[0].blink_start - lid[1].blink_start) <= pair_s
                  and t - min(lid[0].blink_start, lid[1].blink_start) <= self.PAIR_HOLD_MAX_S)
        open_l = _clip(lid[0](lid_in[0], t, agree_l, paired and lid_in[0] < self.PAIR_OPEN_BELOW and lid_in[1] <= 0.5), 0.0, 1.0)
        open_r = _clip(lid[1](lid_in[1], t, agree_r, paired and lid_in[1] < self.PAIR_OPEN_BELOW and lid_in[0] <= 0.5), 0.0, 1.0)
        # a slow blink: one eye latched, the other closing too (its own reading under PAIR_CLOSE_BELOW) is shown shut with it
        if lid[0].in_blink and not lid[1].in_blink and pres[1] and lid_in[1] < self.PAIR_CLOSE_BELOW \
                and t - lid[0].blink_start <= self.PAIR_HOLD_MAX_S:
            open_r = 0.0
        if lid[1].in_blink and not lid[0].in_blink and pres[0] and lid_in[0] < self.PAIR_CLOSE_BELOW \
                and t - lid[1].blink_start <= self.PAIR_HOLD_MAX_S:
            open_l = 0.0
        if gate:
            if cond_l and not was_l and not lid[0].in_blink:
                self.counters.lid_dip += 1
            if cond_r and not was_r and not lid[1].in_blink:
                self.counters.lid_dip += 1
        out["open_l"], out["open_r"] = open_l, open_r

        # squint / wide: each eye's own; brows blended by brow_link (brow_gain 0 by default: not sent)
        conf_l, conf_r = w[0] + 0.05, w[1] + 0.05
        den = (conf_l if pres[0] else 0.0) + (conf_r if pres[1] else 0.0)

        def avg(k):
            if den <= 0:
                return 0.0
            return ((conf_l * P[0].get(k, 0.0) if pres[0] else 0.0) + (conf_r * P[1].get(k, 0.0) if pres[1] else 0.0)) / den
        avg_bu, avg_bd = avg("brow_up"), avg("brow_down")
        sg, wg = g("squint_gain"), g("wide_gain")
        for e, s in ((0, "l"), (1, "r")):
            x = P[e]
            sq = _clip(x.get("squint", 0.0) * sg, 0.0, 1.0) if x is not None else 0.0
            wd = _clip(x.get("wide", 0.0) * wg, 0.0, 1.0) if x is not None else 0.0
            if sq > wd:
                wd = 0.0
            else:
                sq = 0.0
            if opn[e] < 0.7:
                wd = 0.0
            out["squint_" + s] = _clip(self.f_squint[e](sq, t), 0.0, 1.0)
            out["wide_" + s] = _clip(self.f_wide[e](wd, t), 0.0, 1.0)
            out["brow_up_" + s], out["brow_down_" + s] = self._brows(
                e, x.get("brow_up", 0.0) if x is not None else 0.0, x.get("brow_down", 0.0) if x is not None else 0.0,
                avg_bu, avg_bd, t)
        return out

    # ------------------------------------------------------------------ fused
    def _fused(self, P, t):
        g = self._g
        gate = self.gate
        cb = g("blink_close_below")
        L, R = P
        pl, pr = L is not None, R is not None
        o_l = _clip(L["open"], 0.0, 1.2) if pl else 1.0
        o_r = _clip(R["open"], 0.0, 1.2) if pr else 1.0
        own_l, own_r = o_l, o_r   # each eye's own reading, before the linking below
        # eyelids: pulled together unless one is clearly shut and the other clearly open (a wink)
        if pl and pr:
            wink = bool(g("wink_enabled")) and abs(o_l - o_r) > 0.45 and min(o_l, o_r) < cb
            self.wink_frames = self.wink_frames + 1 if wink else 0
            if not (wink and self.wink_frames > 6):   # ~50 ms of agreement before trusting a wink
                c_l, c_r = _conf(L["logvar"]), _conf(R["logvar"])
                m = (c_l * o_l + c_r * o_r) / max(c_l + c_r, 1e-6)
                side = min(1.0, abs(0.5 * (L["yaw"] + R["yaw"])) / 25.0)
                k = g("lid_link") + (1.0 - g("lid_link")) * g("side_link_boost") * side
                o_l += k * (m - o_l)
                o_r += k * (m - o_r)

        # gaze confidence per eye
        w_l = _conf(L["logvar"]) * _clip((o_l - cb) / 0.3, 0.0, 1.0) if pl else 0.0
        w_r = _conf(R["logvar"]) * _clip((o_r - cb) / 0.3, 0.0, 1.0) if pr else 0.0
        if gate:
            if pl and self._unsure(0, L["logvar"]):
                if w_l > 0:
                    self.counters.confidence += 1
                w_l = 0.0
            if pr and self._unsure(1, R["logvar"]):
                if w_r > 0:
                    self.counters.confidence += 1
                w_r = 0.0
            if w_l > 0 and w_r > 0 and (abs(L["yaw"] - R["yaw"]) > g("max_vergence_deg")
                                        or abs(L["pitch"] - R["pitch"]) > g("max_pitch_diff_deg")):
                self.counters.disagreement += 1
                if w_l >= w_r:
                    w_r = 0.0
                else:
                    w_l = 0.0
        tot = w_l + w_r
        fuse = bool(g("fuse_eyes"))
        F = self._FUSED
        if tot > 1e-6:
            if fuse:
                yaw = (w_l * (L["yaw"] if pl else 0) + w_r * (R["yaw"] if pr else 0)) / tot
                pitch = (w_l * (L["pitch"] if pl else 0) + w_r * (R["pitch"] if pr else 0)) / tot
                if w_l > 0.2 * tot and w_r > 0.2 * tot:
                    # left eye turns right (+) and right eye turns left when converging
                    self.vergence = self.f_verg(_clip(L["yaw"] - R["yaw"], -1.0, 8.0), t)
            elif w_l >= w_r:
                yaw, pitch = L["yaw"], L["pitch"]
            else:
                yaw, pitch = R["yaw"], R["pitch"]
            hold = False
            if gate:
                self._last_good_t = t
                hold = self._jump_hold(F, yaw, pitch)
            if hold:
                yaw, pitch = self._held[F]
                self.counters.jump_held += 1
            else:
                self._held[F] = (yaw, pitch)
                self._has_held[F] = True
        else:
            yaw, pitch = self._held[F]   # both eyes closed: hold where they were looking
        yaw_f = self.f_yaw(yaw, t) + g("yaw_offset_deg")
        pitch_f = self.f_pitch(pitch, t) + g("pitch_offset_deg")
        gaze_valid = True
        if gate and not (t - self._last_good_t <= g("hold_ms") / 1000.0):
            gaze_valid = False
            self.counters.hold_expired += 1
        if fuse:
            ly, ry = yaw_f + self.vergence / 2, yaw_f - self.vergence / 2
        else:
            ly = ry = yaw_f
        gabs = g("gate_logvar_abs")
        out = {"left_yaw": ly, "left_pitch": pitch_f, "right_yaw": ry, "right_pitch": pitch_f,
               "vergence": self.vergence, "combined_yaw": yaw_f, "combined_pitch": pitch_f,
               "conf_l": certainty(L["logvar"], gabs) * _clip((o_l - cb) / 0.3, 0.0, 1.0) if w_l > 0 else 0.0,
               "conf_r": certainty(R["logvar"], gabs) * _clip((o_r - cb) / 0.3, 0.0, 1.0) if w_r > 0 else 0.0,
               "weight_l": w_l, "weight_r": w_r, "present_l": pl, "present_r": pr,
               "borrow_l": False, "borrow_r": False, "gaze_valid": gaze_valid}

        # squint / wide / brows: each eye blended toward the confidence-weighted average
        conf_l, conf_r = w_l + 0.05, w_r + 0.05
        den = (conf_l if pl else 0.0) + (conf_r if pr else 0.0)

        def avg(k):
            if den <= 0:
                return 0.0
            return ((conf_l * L.get(k, 0.0) if pl else 0.0) + (conf_r * R.get(k, 0.0) if pr else 0.0)) / den
        avg_sq, avg_wd, avg_bu, avg_bd = avg("squint"), avg("wide"), avg("brow_up"), avg("brow_down")
        link = g("expression_link")
        if pl and pr:
            side = min(1.0, abs(0.5 * (L["yaw"] + R["yaw"])) / 25.0)
            link = link + (1.0 - link) * g("side_link_boost") * side
        lid = self.lid
        agreed = False
        cond_l = cond_r = was_l = was_r = False
        if gate:
            cond_l, cond_r = lid[0].blink_condition(o_l, t), lid[1].blink_condition(o_r, t)
            # both eyes agree only on their own readings: the linking itself pulls a one-eye dip into the other eye
            agreed = pl and pr and lid[0].blink_condition(own_l, t) and lid[1].blink_condition(own_r, t)
            was_l, was_r = lid[0].in_blink, lid[1].in_blink
        sg, wg = g("squint_gain"), g("wide_gain")
        for e, s in ((0, "l"), (1, "r")):
            x = P[e]
            sq_raw = x.get("squint", 0.0) if x is not None else 0.0
            wd_raw = x.get("wide", 0.0) if x is not None else 0.0
            sq_raw += link * (avg_sq - sq_raw)
            wd_raw += link * (avg_wd - wd_raw)
            sq, wd = _clip(sq_raw * sg, 0.0, 1.0), _clip(wd_raw * wg, 0.0, 1.0)
            if sq > wd:
                wd = 0.0
            else:
                sq = 0.0
            oe = o_l if e == 0 else o_r
            if oe < 0.7:
                wd = 0.0
            out["open_" + s] = _clip(lid[e](oe, t, agreed), 0.0, 1.0)
            if e == 1:
                # blinks are almost always both eyes: one eye snapped shut and the other dropping closes both
                if gate:
                    if cond_l and not was_l and not lid[0].in_blink:
                        self.counters.lid_dip += 1
                    if cond_r and not was_r and not lid[1].in_blink:
                        self.counters.lid_dip += 1
                for a, sb in ((0, "r"), (1, "l")):
                    fa, fb = lid[a], lid[1 - a]
                    if fa.in_blink and not fb.in_blink and fb.hist:
                        drop = fb.hist_max - fb.hist_last
                        if drop >= 0.12 or fb.hist_last < 0.7:
                            out["open_" + sb] = 0.0
            out["squint_" + s] = _clip(self.f_squint[e](sq, t), 0.0, 1.0)
            out["wide_" + s] = _clip(self.f_wide[e](wd, t), 0.0, 1.0)
            out["brow_up_" + s], out["brow_down_" + s] = self._brows(
                e, x.get("brow_up", 0.0) if x is not None else 0.0, x.get("brow_down", 0.0) if x is not None else 0.0,
                avg_bu, avg_bd, t)
        return out


# --------------------------------------------------------------------------- outputs
def to_dreamair_packet(out, lc):
    """Binary packet for our own VRCFT module (vrcft-module/DreamAirModule.cs)."""
    import struct
    g = lc["gaze_gain"]
    sx = -1.0 if lc.get("invert_x") else 1.0
    sy = -1.0 if lc.get("invert_y") else 1.0

    def vec(yaw, pitch):
        y, p = math.radians(max(-80, min(80, g * yaw))), math.radians(max(-80, min(80, g * pitch)))
        return sx * math.cos(p) * math.sin(y), sy * math.sin(p)
    lx, ly = vec(out["left_yaw"], out["left_pitch"])
    rx, ry = vec(out["right_yaw"], out["right_pitch"])
    vals = [lx, ly, rx, ry, out["open_l"], out["open_r"], out["wide_l"], out["wide_r"],
            out["squint_l"], out["squint_r"], out.get("pupil_l", 0.5), out.get("pupil_r", 0.5),
            out.get("brow_up_l", 0.0), out.get("brow_up_r", 0.0), out.get("brow_down_l", 0.0), out.get("brow_down_r", 0.0)]
    return b"DAET" + struct.pack("<I", 1) + struct.pack("<16f", *[float(v) for v in vals])


def to_etvr(out, lc):
    """Degrees -> EyeTrackVR V2 values (gaze -1..1, lids 0..1)."""
    g, m = lc["gaze_gain"], math.tan(math.radians(lc["max_gaze_deg"]))

    sx = -1.0 if lc.get("invert_x") else 1.0
    sy = -1.0 if lc.get("invert_y") else 1.0

    def n(deg):
        return float(np.clip(g * math.tan(math.radians(max(-80, min(80, deg)))) / m, -1, 1))
    # The EyeTrackVR module reads eye widening from the eyelid value going above 1
    boost = lc.get("wide_lid_boost", 0.3)
    lid_l = out["open_l"] + boost * out["wide_l"] if out["open_l"] > 0.95 else out["open_l"]
    lid_r = out["open_r"] + boost * out["wide_r"] if out["open_r"] > 0.95 else out["open_r"]
    return {
        "EyeLeftX": sx * n(out["left_yaw"]), "EyeLeftY": sy * n(out["left_pitch"]),
        "EyeRightX": sx * n(out["right_yaw"]), "EyeRightY": sy * n(out["right_pitch"]),
        "EyeLidLeft": lid_l, "EyeLidRight": lid_r,
        "EyeSquintLeft": out["squint_l"], "EyeSquintRight": out["squint_r"],
        **({"PupilDilation": 0.5 * (out["pupil_l"] + out["pupil_r"])} if "pupil_l" in out else {}),
    }


def slip_text(out):
    """What the live status says about the headset slip follower ('' when nothing): each eye's crop offset when it is
    not (0, 0), e.g. "following a headset slip: left 12 px right, 3 px down", or that no reference is taken yet."""
    parts = []
    for eye, s in (("left", "l"), ("right", "r")):
        dx, dy = out.get("slip_" + s) or (0, 0)
        d = ([f"{abs(dx)} px {'right' if dx > 0 else 'left'}"] if dx else []) \
            + ([f"{abs(dy)} px {'down' if dy > 0 else 'up'}"] if dy else [])
        if d:
            parts.append(f"{eye} " + ", ".join(d))
    if parts:
        return "following a headset slip: " + "; ".join(parts)
    if out.get("slip_state") in ("no reference", "capturing"):
        return "headset slip: no reference yet"
    return ""


# --------------------------------------------------------------------------- quick calibration
class QuickCalibration:
    """About 13 s: five dots (1.8 s each, the median raw gaze after 0.8 s of settling), then the eyes closed (a 520 Hz
    beep after 1.5 s, 2.5 s collected after 1 s, a 990 Hz beep). Fits each eye's affine (EyeCalibration.fit) against the
    dot's direction from that eye (the dot's direction from the head, head_angles of its panel position, through
    facet_eye.data.eye_direction with the IPD), and the eyelid references (EyeCalibration.lid_refs). Fed with raw model
    output (before calibration) on the tracker thread."""
    DOT_S, DOT_SETTLE_S, CLOSE_WAIT_S, CLOSE_S, CLOSE_SETTLE_S = 1.8, 0.8, 1.5, 2.5, 1.0
    MIN_SAMPLES = 5

    def __init__(self, grid_yaw_deg, grid_pitch_deg, ipd_mm, dist_m, cues=None, points=None, head_angles=None):
        """head_angles(yaw, pitch): a panel target to its direction from the head (overlay Geometry.head_angles);
        None: the target is that direction already."""
        gy, gp = grid_yaw_deg * 0.7, grid_pitch_deg * 0.7
        self.points = list(points) if points else [(0.0, 0.0), (-gy, 0.0), (gy, 0.0), (0.0, gp), (0.0, -gp)]
        self.ipd_m, self.dist_m, self.cues = ipd_mm / 1000.0, dist_m, cues
        self.head_angles = head_angles
        self.start = None
        self._lock = threading.Lock()
        self.dots = [([], []) for _ in self.points]
        self.closed = ([], [])
        self._last_index = -2
        self._beep_close = self._beep_end = False

    @property
    def total_s(self):
        return len(self.points) * self.DOT_S + self.CLOSE_WAIT_S + self.CLOSE_S

    @property
    def _close_start(self):
        return len(self.points) * self.DOT_S

    def _say(self, text):
        if self.cues is not None:
            self.cues.say(text)

    def _beep(self, hz, ms):
        if self.cues is not None:
            self.cues.beep(hz, ms)

    def begin(self, now):
        with self._lock:
            self.start = now
        self._say("Quick calibration. Look at each dot.")

    def feed(self, raw, now):
        """One prediction's raw output (LiveTracker listener: raw, t)."""
        with self._lock:
            if self.start is None or now < self.start:
                return
            t = now - self.start
            if t < self._close_start:
                i = min(int(t / self.DOT_S), len(self.points) - 1)
                if t - i * self.DOT_S <= self.DOT_SETTLE_S:
                    return
                for e, name in enumerate(EYES):
                    if raw.get(name) is not None:
                        self.dots[i][e].append(raw[name])
            else:
                c = t - self._close_start - self.CLOSE_WAIT_S
                if c <= self.CLOSE_SETTLE_S or c >= self.CLOSE_S:
                    return
                for e, name in enumerate(EYES):
                    if raw.get(name) is not None:
                        self.closed[e].append(raw[name]["open"])

    def advance(self, now):
        """What to show at now: {"text", "target", "dot_scale", "index", "done"}; index is the dot (-1 while closing)."""
        t = now - self.start
        if t < self._close_start:
            i = min(int(t / self.DOT_S), len(self.points) - 1)
            in_dot = t - i * self.DOT_S
            self._last_index = i
            return {"text": "Look at the dot.", "target": self.points[i], "index": i, "done": False,
                    "dot_scale": 1 + 2 * max(0.0, 1 - in_dot / self.DOT_SETTLE_S)}
        if self._last_index != -1:
            self._last_index = -1
            self._say("Close both eyes until the beep.")
        c = t - self._close_start
        if c >= self.CLOSE_WAIT_S and not self._beep_close:
            self._beep_close = True
            self._beep(520, 120)
        if c >= self.CLOSE_WAIT_S + self.CLOSE_S:
            if not self._beep_end:
                self._beep_end = True
                self._beep(990, 180)
                self._say("Done.")
            return {"text": "", "target": (0.0, 0.0), "index": -1, "done": True, "dot_scale": 1.0}
        return {"text": "Close both eyes until the beep.", "target": (0.0, 0.0), "index": -1, "done": False, "dot_scale": 1.0}

    def truth(self, i, eye):
        """Where eye (0 left, 1 right) should look at dot i: the dot's direction from the head, seen from that eye."""
        y, p = self.points[i]
        if self.head_angles is not None:
            y, p = self.head_angles(y, p)
        return eye_direction(y, p, EYES[eye], self.ipd_m, self.dist_m)

    def fit(self):
        """(EyeCalibration, summary) from what was collected: per eye the dots with at least MIN_SAMPLES frames. (None,
        reason) when an eye had no usable dot; the previous calibration then stays."""
        cal = EyeCalibration()
        parts = []
        with self._lock:
            for e, name in enumerate(EYES):
                pred, truth, opens = [], [], []
                for i in range(len(self.points)):
                    vs = self.dots[i][e]
                    if len(vs) < self.MIN_SAMPLES:
                        continue
                    pred.append((float(np.median([v["yaw"] for v in vs])), float(np.median([v["pitch"] for v in vs]))))
                    truth.append(self.truth(i, e))
                    opens += [v["open"] for v in vs]
                if not pred:
                    return None, (f"No steady gaze from the {name} eye during the dots, so the calibration is unchanged. "
                                  "Is the headset on, and are both eye images arriving?")
                d = cal.eyes[e]
                d.A = EyeCalibration.fit(pred, truth)
                d.open_ref, d.closed_ref = EyeCalibration.lid_refs(opens, self.closed[e])
                err = 0.0
                for (py, pp), (ty, tp) in zip(pred, truth):
                    y, p = cal.gaze(e, py, pp)
                    err += math.hypot(y - ty, p - tp)
                parts.append(f"{name} {len(pred)} dots, {err / len(pred):.1f}° left over")
        return cal, "Quick calibration saved (" + "; ".join(parts) + ")."


class _Cues:
    """Voice prompts and beeps for the quick calibration."""

    def __init__(self, voice):
        self.voice = voice

    def say(self, text):
        if self.voice is not None:
            self.voice.say(text)

    def beep(self, hz, ms):
        from .overlay import beep
        beep(hz, ms)


# --------------------------------------------------------------------------- tracker
class LiveTracker:
    def __init__(self, cfg, readers, log=print):
        self.cfg = cfg
        self.lc = cfg["live"]
        self.readers = dict(zip(EYES, readers))
        self.log = log
        models = resolve_path(cfg["model"]["models_dir"])
        self.models_dir = models
        self.calibration_path = models / "calibration.json"
        self.predictor = Predictor(models, log)
        self._cal = EyeCalibration.load(self.calibration_path)
        self.post = PostProcessor(self.lc)
        from .pupil import PupilMeter
        self.pupils = {e: PupilMeter() for e in EYES}
        self.osc = OscSender(self.lc["osc_host"], self.lc["osc_port"])
        self.extra = OscSender(self.lc["osc_host"], self.lc["osc_extra_port"]) if self.lc.get("osc_extra_port") else None
        self.module = OscSender("127.0.0.1", self.lc.get("module_port", 8890))  # plain UDP to our VRCFT module
        self.state = {}
        self.raw = {}
        self.fps = 0.0
        self._stop = threading.Event()
        self._thread = None
        self._lock = threading.Lock()
        self._listeners = []
        self._reset_gaze = False
        self.paused_output = False
        self._last_snap = 0.0
        self.snap_dir = models
        from .autocal import AutoAlign, AutoLids
        self.autolids = AutoLids(self._cal)
        self.align = AutoAlign(self.lc.get("align_max_deg", _LIVE["align_max_deg"]), self._cal.centre_yaw,
                               self._cal.centre_pitch, bool(self.lc.get("auto_align", True)))
        self._align_cal = self._cal
        self._aligned_at = self._aligned_time(self._cal)
        # headset slip: one follower per eye (tracker thread only); the model's trained reference is taken on its load
        self.slip = {e: SlipFollower() for e in EYES}
        self._slip_on = False           # following now (live slip_follow, and a model with an eye crop)
        self._slip_loads = None         # the Predictor load the followers' references belong to
        self._slip_auto = {e: None for e in EYES}    # when following started: a live reference is taken 2 s later
        self._slip_seen = {e: None for e in EYES}    # the reference the failure clock below belongs to
        self._slip_fail = {e: None for e in EYES}    # since when the measures fail while the eye is open
        self._slip_capture = False      # a gaze calibration finished: take live references (capture_slip_reference)

    # ------------------------------------------------------------------ API
    @property
    def calibration(self):
        """The EyeCalibration in use."""
        with self._lock:
            return self._cal

    def set_calibration(self, cal):
        """Swaps the calibration (thread-safe) and restarts the gaze filters. A calibration whose gaze or recentre section
        is newer than the current one's counts as aligned by hand: the auto-align learns the gaze centre again."""
        with self._lock:
            self._cal = cal if cal is not None else EyeCalibration()
            self.autolids.calibration = self._cal
            self._reset_gaze = True

    def capture_slip_reference(self):
        """A gaze calibration just finished, so where the headset sits now is right: each eye without a trained slip
        reference takes a new live one from its next open frames (and starts again from offset 0)."""
        with self._lock:
            self._slip_capture = True

    def add_listener(self, fn):
        """fn(raw, t) is called on the tracker thread after each prediction (raw: Predictor.predict's dict, t:
        time.perf_counter())."""
        with self._lock:
            self._listeners = self._listeners + [fn]

    def remove_listener(self, fn):
        with self._lock:
            self._listeners = [f for f in self._listeners if f is not fn]

    @staticmethod
    def _aligned_time(cal):
        """When the gaze was last aligned by hand (Recentre or quick calibration) in cal, as a timestamp; 0 if never."""
        ts = [d.timestamp() for d in (cal.done(SECTION_RECENTRE), cal.done(SECTION_GAZE)) if d is not None]
        return max(ts, default=0.0)

    def _snapshot(self, grays, raw, out):
        """Writes live_snapshot.jpg + live_values.json once a second (for checking remotely)."""
        try:
            import cv2
            tiles = []
            for e in EYES:
                g = grays.get(e)
                img = cv2.cvtColor(g if g is not None else np.zeros((200, 200), np.uint8), cv2.COLOR_GRAY2BGR)
                img = cv2.resize(img, (300, 300))
                r = raw.get(e, {})
                s = "l" if e == "left" else "r"
                lines = [e, f"open {out.get('open_' + s, 0):.2f} (model {r.get('open', 0):.2f})",
                         f"squint {out.get('squint_' + s, 0):.2f} wide {out.get('wide_' + s, 0):.2f}",
                         f"gaze {r.get('yaw', 0):.0f},{r.get('pitch', 0):.0f}  pupil {out.get('pupil_' + s, 0):.2f}"]
                for i, line in enumerate(lines):
                    cv2.putText(img, line, (5, 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                tiles.append(img)
            tmp = self.snap_dir / "live_snapshot.tmp.jpg"
            cv2.imwrite(str(tmp), np.hstack(tiles))
            os.replace(tmp, self.snap_dir / "live_snapshot.jpg")
            vals = {"time": time.time(), "out": out, "raw": raw, "sent": to_etvr(out, self.lc)}
            tmpj = self.snap_dir / "live_values.tmp.json"
            tmpj.write_text(json.dumps(vals, indent=1), encoding="utf-8")
            os.replace(tmpj, self.snap_dir / "live_values.json")
        except Exception:
            pass

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        self.osc.close()
        self.module.close()
        if self.extra:
            self.extra.close()

    def snapshot(self):
        with self._lock:
            return dict(self.state), {k: dict(v) for k, v in self.raw.items()}, self.fps

    # ------------------------------------------------------------------ loop
    def _frames(self, last):
        """The newest frame of each eye when at least one is new: a new frame of one eye waits up to pair_wait_ms for the
        other's. A frame older than STALE_FRAME_S counts as that eye missing. None when nothing is new."""
        latest = {e: r.get_latest() for e, r in self.readers.items()}
        new = [e for e, (seq, _, jpeg) in latest.items() if jpeg is not None and seq != last.get(e)]
        if not new:
            return None
        wait_s = float(self.lc.get("pair_wait_ms", _LIVE["pair_wait_ms"])) / 1000.0
        if len(new) == 1 and wait_s > 0:
            other = "right" if new[0] == "left" else "left"
            r = self.readers.get(other)
            if r is not None and latest[other][2] is not None:
                deadline = time.perf_counter() + wait_s
                while time.perf_counter() < deadline and not self._stop.is_set():
                    got = r.get_latest()
                    if got[0] != last.get(other):
                        latest[other] = got
                        break
                    time.sleep(0.0005)
        now = time.perf_counter()
        jpegs = {}
        for e, (seq, t_arr, jpeg) in latest.items():
            last[e] = seq
            if jpeg is not None and now - t_arr <= STALE_FRAME_S:
                jpegs[e] = jpeg
        return jpegs

    def _run(self):
        last = {}
        times = []
        while not self._stop.is_set():
            if not self.predictor.ready:
                self.predictor.reload()
                time.sleep(0.2)
                continue
            jpegs = self._frames(last)
            if jpegs is None:
                time.sleep(0.001)
                continue
            grays = {}
            for e, j in jpegs.items():
                g = decode_gray(j)
                if g is not None:
                    grays[e] = g
            if not grays:
                continue
            try:
                offsets = self._slip_prepare(time.perf_counter())
                raw = self.predictor.predict(grays, offsets)
            except Exception as exc:
                self.log(f"Model error: {exc}")
                time.sleep(0.5)
                continue
            t = time.perf_counter()
            with self._lock:
                cal = self._cal
                reset, self._reset_gaze = self._reset_gaze, False
                listeners = self._listeners
            if reset:
                self.post.reset_gaze()
            cp = {e: cal.apply(e, v) for e, v in raw.items()}
            out = self.post(cp, t, cal)
            if self.lc.get("auto_eyelids", True):
                self.autolids.feed(raw["left"]["open"] if "left" in raw else None,
                                   raw["right"]["open"] if "right" in raw else None, t)
            self._align_frame(cal, out, t)
            self._slip_feed(grays, raw, offsets, out, t)
            if self.lc.get("pupils", True):
                self._pupils(grays, raw, out)
            if not self.paused_output:
                self._send(out)
            times.append(t)
            times = [x for x in times if t - x < 1.0]
            with self._lock:
                self.state, self.raw, self.fps = out, raw, float(len(times))
            for fn in listeners:
                try:
                    fn(raw, t)
                except Exception as exc:
                    self.log(f"Live tracking listener error: {exc}")
            if t - self._last_snap > 1.0:
                self._last_snap = t
                self._snapshot(grays, raw, out)

    def _pupils(self, grays, raw, out):
        """Pupil size per eye: near the model's pupil point while it sees the pupil (models with the pupil output),
        else from the image alone while the eye reads open."""
        for e, s in (("left", "l"), ("right", "r")):
            g = grays.get(e)
            pu = (raw.get(e) or {}).get("pupil")
            if pu is not None and g is not None:
                c = self.predictor.input_to_camera(e, pu[0], pu[1], g.shape[1], g.shape[0], out["slip_" + s])
                out["pupil_" + s] = self.pupils[e].update(g, out["open_" + s], centre=c, visible=pu[2])
            else:
                out["pupil_" + s] = self.pupils[e].update(g, out["open_" + s])

    # ------------------------------------------------------------------ headset slip
    def _slip_prepare(self, t):
        """Before a frame's prediction: a newly loaded model's trained references, following turned on or off, a
        calibration's capture request. The crop offsets for this frame ({eye: (dx, dy)}), or None when not following."""
        if self.predictor.loads != self._slip_loads:
            self._slip_loads = self.predictor.loads
            self._slip_model(t)
        on = bool(self.lc.get("slip_follow", True)) and self.predictor.spec.facet_model
        if on and not self._slip_on:
            for e in EYES:
                self.slip[e].reset()
                self._slip_auto[e] = t
                self._slip_fail[e] = None
        self._slip_on = on
        with self._lock:
            capture, self._slip_capture = self._slip_capture, False
        if capture and on:
            for e in EYES:
                self.slip[e].capture()      # a trained reference is kept
                self._slip_auto[e] = None
        return {e: self.slip[e].offset for e in EYES} if on else None

    def _slip_model(self, t):
        """The running model changed: an eye with a trained reference (model_meta.json slip_reference) follows from it;
        an eye whose follower had the old model's reference takes a live one 2 s from now; a live reference is kept."""
        refs = self.predictor.meta.get("slip_reference")
        refs = refs if isinstance(refs, dict) else {}
        for e in EYES:
            j = refs.get(e)
            ref = SlipReference.from_json(j) if isinstance(j, dict) else None
            if ref is not None:
                self.slip[e] = SlipFollower(ref)
            elif self.slip[e].trained:
                self.slip[e] = SlipFollower()
                self._slip_auto[e] = t

    def _slip_feed(self, grays, raw, offsets, out, t):
        """After a frame's prediction: each eye's follower gets its camera frame and the model's raw openness. Output:
        slip_l / slip_r (the offset this frame's crop used, camera px), slip_px (the longer one), slip_state and
        headset_moved (a follower at its limit, or its measures failing for 5 s while the eye is open)."""
        moved = False
        states = set()
        for e, s in (("left", "l"), ("right", "r")):
            out["slip_" + s] = offsets[e] if offsets else (0, 0)
            if not self._slip_on:
                continue
            f, g = self.slip[e], grays.get(e)
            if g is not None and f.trained and g.shape != f.reference.shape:
                self.log(f"The model's slip reference for the {e} eye doesn't fit this camera picture. Taking one live.")
                f = self.slip[e] = SlipFollower()
                self._slip_auto[e] = t
            if f.reference is None and f.state != "capturing" and self._slip_auto[e] is not None \
                    and t - self._slip_auto[e] >= SLIP_AUTO_CAPTURE_S:
                f.capture()
                self._slip_auto[e] = None
            if f.reference is not self._slip_seen[e]:
                self._slip_seen[e] = f.reference
                f.peak = NAN            # no measure against this reference yet
                self._slip_fail[e] = None
            op = (raw.get(e) or {}).get("open")
            f.feed(g, op, t)
            states.add(f.state)
            if f.state != "following":
                continue
            lim = f.max_px if f.max_px is not None else f.reference.b
            if f.target is not None and max(abs(f.target[0]), abs(f.target[1])) >= lim:
                moved = True
            if op is not None and op >= SLIP_OPEN_MIN:
                if f.peak < SLIP_PEAK_MIN:
                    if self._slip_fail[e] is None:
                        self._slip_fail[e] = t
                    elif t - self._slip_fail[e] >= SLIP_LOST_S:
                        moved = True
                else:
                    self._slip_fail[e] = None
        out["slip_px"] = max(math.hypot(*out["slip_l"]), math.hypot(*out["slip_r"]))
        out["headset_moved"] = moved
        out["slip_state"] = ("off" if not self._slip_on else "capturing" if "capturing" in states
                             else "no reference" if "no reference" in states else "following")

    def _align_frame(self, cal, out, t):
        """Keep gaze aligned for one frame: a calibration aligned by hand since the last one starts the auto-align
        learning again (else its saved centre is taken), the gaze before the shift is fed (without the offset sliders,
        so moving a slider isn't corrected away), and the shift is added to the gaze sent while it is on."""
        a = self.align
        if cal is not self._align_cal:
            at = self._aligned_time(cal)
            if at > self._aligned_at:
                self._aligned_at = at
                a.aligned(t)
            else:
                a.reference(cal.centre_yaw, cal.centre_pitch)
            self._align_cal = cal
        a.enabled = bool(self.lc.get("auto_align", True))
        before = a.state
        open_ = min(out["open_l"] if out["present_l"] else 1.0, out["open_r"] if out["present_r"] else 1.0)
        yaw = out["combined_yaw"] - self.lc.get("yaw_offset_deg", 0.0)
        pitch = out["combined_pitch"] - self.lc.get("pitch_offset_deg", 0.0)
        if a.feed((out["present_l"] or out["present_r"]) and out["gaze_valid"], yaw, pitch, open_ > a.OPEN_ABOVE, t):
            self._save_centre(cal, a.ref_yaw, a.ref_pitch)
        if before == a.REALIGN and a.state == a.STEADY:
            self.log(f"Gaze aligned again by itself after the headset was put on (shift {a.offset_yaw:+.1f}° across, "
                     f"{a.offset_pitch:+.1f}° up).")
        dy, dp = (a.offset_yaw, a.offset_pitch) if a.enabled else (0.0, 0.0)
        out["align_yaw"], out["align_pitch"], out["align_phase"] = dy, dp, a.state
        if dy or dp:
            for k in ("left_yaw", "right_yaw", "combined_yaw"):
                out[k] += dy
            for k in ("left_pitch", "right_pitch", "combined_pitch"):
                out[k] += dp

    def _save_centre(self, cal, yaw, pitch):
        """The auto-align learned where your gaze sits while aligned: saved in calibration.json (gaze_centre)."""
        cal.centre_yaw, cal.centre_pitch = yaw, pitch
        try:
            c = EyeCalibration.load(self.calibration_path)
            c.centre_yaw, c.centre_pitch = yaw, pitch
            c.save(self.calibration_path)
            self.log(f"Learned where your gaze sits while aligned ({yaw:+.1f}° across, {pitch:+.1f}° up). "
                     "After the headset is put back on, the gaze is brought back to it.")
        except OSError as exc:
            self.log(f"Couldn't save the learned gaze centre: {exc}")

    def _send(self, out):
        try:
            self.module.sock.sendto(to_dreamair_packet(out, self.lc), self.module.addr)
        except OSError:
            pass
        if not self.lc.get("send_etvr", True):
            return
        vals = to_etvr(out, self.lc)
        for k, v in vals.items():
            self.osc.send(f"/avatar/parameters/v2/{k}", v)
        if self.extra:
            for k, v in vals.items():
                self.extra.send(f"/avatar/parameters/v2/{k}", v)
            self.extra.send("/dreamair/EyeWideLeft", out["wide_l"])
            self.extra.send("/dreamair/EyeWideRight", out["wide_r"])

    # ------------------------------------------------------------------ quick calibration
    def quick_calibrate(self, display, renderer, points=None, log=None, stop_event=None):
        """Shows five dots and one 'close your eyes', fits each eye's gaze and eyelid range and saves it into
        calibration.json (the other sections' values stay), then takes live slip references. About 13 s."""
        from .overlay import Voice
        log = log or self.log
        stop_event = stop_event or threading.Event()
        if not self.predictor.ready:
            log("No trained model yet. Record a session and train first.")
            return False
        voice = Voice() if self.cfg["recorder"].get("voice", True) else None
        rc = self.cfg["recorder"]
        geo = getattr(renderer, "geo", None)
        qc = QuickCalibration(rc["grid_yaw_deg"], rc["grid_pitch_deg"], self.cfg["model"]["ipd_mm"],
                              rc["overlay_distance_m"], cues=_Cues(voice), points=points,
                              head_angles=geo.head_angles if geo is not None else None)
        self.paused_output = False
        self.add_listener(qc.feed)
        try:
            qc.begin(time.perf_counter())
            while True:
                if stop_event.is_set() or not display.poll():
                    log("Calibration cancelled. The calibration is unchanged.")
                    return False
                p = qc.advance(time.perf_counter())
                if p["done"]:
                    break
                display.show(renderer.render(p["text"], p["target"], p["dot_scale"]))
                time.sleep(1 / 20)
        finally:
            self.remove_listener(qc.feed)
            if voice:
                time.sleep(0.8)
                voice.close()
        fit, summary = qc.fit()
        if fit is None:
            log(summary)
            return False
        cal = EyeCalibration.load(self.calibration_path)
        cal.take_quick(fit)
        cal.mark_done(SECTION_GAZE, datetime.now())
        try:
            cal.save(self.calibration_path)
        except OSError as exc:
            summary = f"The calibration could not be saved: {exc}"
        self.set_calibration(cal)
        self.capture_slip_reference()
        log(summary)
        return True
