"""Live eye tracking: camera frames -> your model -> clean-up -> VRCFT (EyeTrackVR module).

Clean-up steps, in order:
  1. per-eye calibration (recenter / 5-dot fit, done in a few seconds each time you put the headset on)
  2. confidence: each eye's model also says how sure it is; a closing or badly-seen eye counts less
  3. both eyes combined into one steady gaze direction + a small, smoothed vergence
     (fixes the "one eye looks away from its camera" problem: the other eye carries it)
  4. blink-safe: while eyes are closed the gaze is held instead of flying around
  5. One Euro filters: very smooth when still, fast when you actually move your eyes
  6. eyelids pulled together unless it's a real wink; squint and wide never both at once
"""
import json
import math
import os
import threading
import time
from pathlib import Path

import numpy as np

from .config import resolve_path
from .dataset import prep_u8, to_input
from .mjpeg import decode_gray
from .osc import OscSender

EYES = ("left", "right")


# --------------------------------------------------------------------------- filters
class OneEuro:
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
        self.x, self.t = None, None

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


class LidFilter:
    """Eyelid smoothing that never slows down a blink.

    Closing follows the model instantly; opening is smoothed. A quick drop counts as a blink
    and is shown fully closed for at least `min_closed_s`, so even very fast blinks reach the
    avatar (VRChat only samples the value now and then).
    """

    def __init__(self, min_cutoff, beta, drop=0.3, window_s=0.12, min_closed_s=0.09, close_below=0.35):
        self.open_f = OneEuro(min_cutoff, beta)
        self.drop, self.window_s, self.min_closed_s, self.close_below = drop, window_s, min_closed_s, close_below
        self.hist = []
        self.value = None
        self.blink_until = 0.0
        self.in_blink = False

    def __call__(self, x, t):
        self.hist = [(tt, v) for tt, v in self.hist if t - tt <= self.window_s] + [(t, x)]
        recent_max = max(v for _, v in self.hist)
        if (recent_max - x >= self.drop and x < 0.6) or x < self.close_below:
            if not self.in_blink:
                self.blink_until = t + self.min_closed_s
            self.in_blink = True
        elif self.in_blink and x > 0.5 and t >= self.blink_until:
            self.in_blink = False
        if self.in_blink or t < self.blink_until:
            self.value = 0.0
            self.open_f.x, self.open_f.t = 0.0, t
            return 0.0
        if self.value is not None and x < self.value:
            self.value = x                     # closing: no lag
            self.open_f.x, self.open_f.t = x, t
            return x
        self.value = self.open_f(x, t)
        return self.value


# --------------------------------------------------------------------------- model
class Predictor:
    """Runs model.onnx; reloads it automatically when the trainer writes a new one."""

    def __init__(self, models_dir, log=print):
        self.dir = Path(models_dir)
        self.log = log
        self.sess = None
        self.size = 112
        self.scale = 20.0
        self.mtime = None
        self.meta = {}
        self._last_check = 0.0
        self.reload(force=True)

    @property
    def ready(self):
        return self.sess is not None

    def reload(self, force=False):
        now = time.perf_counter()
        if not force and now - self._last_check < 2.0:
            return False
        self._last_check = now
        p = self.dir / "model.onnx"
        if not p.exists():
            return False
        m = p.stat().st_mtime
        if m == self.mtime:
            return False
        try:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
            meta_p = self.dir / "model_meta.json"
            meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
        except Exception as exc:  # file may be mid-write; try again shortly
            self.log(f"Couldn't load the model yet ({exc}).")
            return False
        new_err = (meta.get("metrics") or {}).get("gaze_err_deg")
        old_err = (self.meta.get("metrics") or {}).get("gaze_err_deg") if self.sess is not None else None
        if old_err and new_err and new_err > 3.0 and new_err > 1.5 * old_err:
            # safety net: never switch to a model that is clearly worse than the one running
            self.mtime = m
            self.log(f"Ignored a new model that is worse (gaze error {new_err:.1f}° vs {old_err:.1f}°).")
            return False
        self.sess, self.meta, self.mtime = sess, meta, m
        self.size = int(meta.get("input_size", 112))
        self.scale = float(meta.get("gaze_scale_deg", 20.0))
        err = (meta.get("metrics") or {}).get("gaze_err_deg")
        self.log("Loaded eye model" + (f" (gaze error {err:.2f}°)" if err else "") + ".")
        return True

    def predict(self, grays):
        """grays: {'left': img or None, 'right': img or None} -> {eye: dict}"""
        eyes = [e for e in EYES if grays.get(e) is not None]
        if not eyes or self.sess is None:
            return {}
        u8 = np.stack([prep_u8(grays[e], e, self.size) for e in eyes])
        x = to_input(u8, [0.0 if e == "left" else 1.0 for e in eyes])
        res = self.sess.run(None, {"input": x})
        gaze, logvar, op, sq, wd = res[:5]
        bu = res[5] if len(res) > 5 else np.zeros_like(op)
        bd = res[6] if len(res) > 6 else np.zeros_like(op)
        out = {}
        for i, e in enumerate(eyes):
            yaw, pitch = float(gaze[i, 0]) * self.scale, float(gaze[i, 1]) * self.scale
            if not (np.isfinite(yaw) and np.isfinite(pitch)) or abs(yaw) > 70 or abs(pitch) > 70:
                continue   # nonsense output (e.g. no eye in view): treat this eye as not seen
            if e == "right":
                yaw = -yaw
            out[e] = {"yaw": yaw, "pitch": pitch, "logvar": float(np.mean(logvar[i])),
                      "open": float(op[i, 0]), "squint": float(sq[i, 0]), "wide": float(wd[i, 0]),
                      "brow_up": float(bu[i, 0]), "brow_down": float(bd[i, 0])}
        return out


# --------------------------------------------------------------------------- calibration
class Calibration:
    """Per-eye affine gaze correction + eyelid range, refreshed by the quick calibration."""

    def __init__(self, path):
        self.path = Path(path)
        self.data = {e: {"A": [[1, 0, 0], [0, 1, 0]], "open_ref": 1.0, "closed_ref": 0.0} for e in EYES}
        if self.path.exists():
            try:
                self.data.update(json.loads(self.path.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")

    def gaze(self, eye, yaw, pitch):
        A = self.data[eye]["A"]
        return (A[0][0] * yaw + A[0][1] * pitch + A[0][2], A[1][0] * yaw + A[1][1] * pitch + A[1][2])

    def openness(self, eye, o):
        d = self.data[eye]
        lo, hi = d.get("closed_ref", 0.0), d.get("open_ref", 1.0)
        if hi - lo < 0.2:
            return o
        return (o - lo) / (hi - lo)

    @staticmethod
    def fit(pred, true):
        """pred/true: [(yaw,pitch)] -> 2x3 affine. 1 point = offset only, 2 = offset+scale, 3+ = full."""
        P, T = np.asarray(pred, float), np.asarray(true, float)
        if len(P) == 0:
            return [[1, 0, 0], [0, 1, 0]]
        if len(P) < 3:
            off = (T - P).mean(0)
            return [[1, 0, float(off[0])], [0, 1, float(off[1])]]
        X = np.hstack([P, np.ones((len(P), 1))])
        A, *_ = np.linalg.lstsq(X, T, rcond=None)
        A = A.T
        # keep it sane: no flips / huge stretches from a bad calibration
        for r in range(2):
            A[r, r] = float(np.clip(A[r, r], 0.6, 1.6))
            A[r, 1 - r] = float(np.clip(A[r, 1 - r], -0.3, 0.3))
        return A.tolist()


# --------------------------------------------------------------------------- post-processing
class PostProcessor:
    def __init__(self, lc):
        self.lc = lc
        self.f = {k: OneEuro(lc["gaze_min_cutoff"], lc["gaze_beta"])
                  for k in ("yaw", "pitch", "l_yaw", "l_pitch", "r_yaw", "r_pitch")}
        self.fv = OneEuro(0.5, 0.0)
        self.fl = {k: OneEuro(lc["lid_min_cutoff"], lc["lid_beta"])
                   for k in ("squint_l", "squint_r", "wide_l", "wide_r",
                             "brow_up_l", "brow_up_r", "brow_down_l", "brow_down_r")}
        for k in ("open_l", "open_r"):
            self.fl[k] = LidFilter(lc["lid_min_cutoff"], lc["lid_beta"], close_below=lc["blink_close_below"])
        self.held = (0.0, 0.0)
        self.vergence = 0.0
        self.wink_frames = {"left": 0, "right": 0}

    def __call__(self, p, t):
        """p: {eye: calibrated prediction} -> output dict (degrees and 0..1 values)."""
        lc = self.lc
        closed_below = lc["blink_close_below"]
        o = {e: float(np.clip(p[e]["open"], 0, 1.2)) if e in p else None for e in EYES}
        # eyelids: pull both together unless one is clearly shut and the other clearly open (wink)
        if o["left"] is not None and o["right"] is not None:
            diff = abs(o["left"] - o["right"])
            wink = lc["wink_enabled"] and diff > 0.45 and min(o.values()) < closed_below
            for e in EYES:
                self.wink_frames[e] = self.wink_frames[e] + 1 if wink else 0
            if not (wink and self.wink_frames["left"] > 6):  # ~50 ms of agreement before trusting a wink
                # weight each eye by how sure the model is about it: when you look to the side, one
                # eye turns away from its camera and its eyelid reading gets worse, so it should
                # follow the eye the camera sees well
                c = {e: math.exp(-0.5 * max(-6.0, min(6.0, p[e]["logvar"]))) for e in EYES}
                m = (c["left"] * o["left"] + c["right"] * o["right"]) / max(c["left"] + c["right"], 1e-6)
                side = min(1.0, abs(0.5 * (p["left"]["yaw"] + p["right"]["yaw"])) / 25.0)
                k = lc["lid_link"] + (1.0 - lc["lid_link"]) * lc.get("side_link_boost", 0.8) * side
                o = {e: o[e] + k * (m - o[e]) for e in EYES}
        for e in EYES:
            if o[e] is None:
                o[e] = 1.0

        # gaze confidence per eye
        w = {}
        for e in EYES:
            if e not in p:
                w[e] = 0.0
                continue
            conf = math.exp(-0.5 * max(-6.0, min(6.0, p[e]["logvar"])))
            lid = float(np.clip((o[e] - closed_below) / 0.3, 0, 1))
            w[e] = conf * lid
        tot = w["left"] + w["right"]
        if tot > 1e-6:
            if lc["fuse_eyes"]:
                yaw = (w["left"] * p.get("left", {}).get("yaw", 0) + w["right"] * p.get("right", {}).get("yaw", 0)) / tot
                pitch = (w["left"] * p.get("left", {}).get("pitch", 0) + w["right"] * p.get("right", {}).get("pitch", 0)) / tot
                if w["left"] > 0.2 * tot and w["right"] > 0.2 * tot:
                    # left eye turns right (+) and right eye turns left when converging
                    v = float(np.clip(p["left"]["yaw"] - p["right"]["yaw"], -1.0, 8.0))
                    self.vergence = self.fv(v, t)
            else:
                best = max(EYES, key=lambda e: w[e])
                yaw, pitch = p[best]["yaw"], p[best]["pitch"]
            self.held = (yaw, pitch)
        else:
            yaw, pitch = self.held  # both eyes closed: hold where you were looking
        yaw_f, pitch_f = self.f["yaw"](yaw, t), self.f["pitch"](pitch, t)
        # personal offsets (Live tab sliders): e.g. avatar eyes look a little too high
        yaw_f += lc.get("yaw_offset_deg", 0.0)
        pitch_f += lc.get("pitch_offset_deg", 0.0)
        if lc["fuse_eyes"]:
            gl = (yaw_f + self.vergence / 2, pitch_f)
            gr = (yaw_f - self.vergence / 2, pitch_f)
        else:
            gl = gr = (yaw_f, pitch_f)

        out = {"left_yaw": gl[0], "left_pitch": gl[1], "right_yaw": gr[0], "right_pitch": gr[1],
               "vergence": self.vergence, "conf_l": w["left"], "conf_r": w["right"]}
        # squint / wide are almost always done with both eyes: blend each eye toward the
        # confidence-weighted average, so an eye the camera sees badly (looking far to the
        # side) follows the good one instead of doing its own thing
        conf = {e: (w[e] + 0.05) for e in EYES}
        avg = {}
        for k in ("squint", "wide", "brow_up", "brow_down"):
            num = sum(conf[e] * p[e].get(k, 0.0) for e in EYES if e in p)
            den = sum(conf[e] for e in EYES if e in p)
            avg[k] = num / den if den > 0 else 0.0
        link = lc.get("expression_link", 0.75)
        if "left" in p and "right" in p:
            side = min(1.0, abs(0.5 * (p["left"]["yaw"] + p["right"]["yaw"])) / 25.0)
            link = link + (1.0 - link) * lc.get("side_link_boost", 0.8) * side
        for e, s in (("left", "l"), ("right", "r")):
            sq_raw = p.get(e, {}).get("squint", 0)
            wd_raw = p.get(e, {}).get("wide", 0)
            sq_raw += link * (avg["squint"] - sq_raw)
            wd_raw += link * (avg["wide"] - wd_raw)
            sq = float(np.clip(sq_raw * lc["squint_gain"], 0, 1))
            wd = float(np.clip(wd_raw * lc["wide_gain"], 0, 1))
            if sq > wd:
                wd = 0.0
            else:
                sq = 0.0
            if o[e] < 0.7:
                wd = 0.0
            out[f"open_{s}"] = float(np.clip(self.fl[f"open_{s}"](o[e], t), 0, 1))
            if e == "right":
                # blinks are almost always both eyes: if one eye snapped shut and the other is also
                # dropping, close both (stops one eye "blinking more" than the other)
                fl_l, fl_r = self.fl["open_l"], self.fl["open_r"]
                for a_, b_, sa, sb in ((fl_l, fl_r, "l", "r"), (fl_r, fl_l, "r", "l")):
                    if a_.in_blink and not b_.in_blink and b_.hist:
                        drop = max(v for _, v in b_.hist) - b_.hist[-1][1]
                        if drop >= 0.12 or b_.hist[-1][1] < 0.7:
                            out[f"open_{sb}"] = 0.0
            out[f"squint_{s}"] = float(np.clip(self.fl[f"squint_{s}"](sq, t), 0, 1))
            out[f"wide_{s}"] = float(np.clip(self.fl[f"wide_{s}"](wd, t), 0, 1))
            blink = lc.get("brow_link", 0.6)
            bu = p.get(e, {}).get("brow_up", 0.0)
            bd = p.get(e, {}).get("brow_down", 0.0)
            bu = float(np.clip((bu + blink * (avg["brow_up"] - bu)) * lc.get("brow_gain", 1.0), 0, 1))
            bd = float(np.clip((bd + blink * (avg["brow_down"] - bd)) * lc.get("brow_gain", 1.0), 0, 1))
            if bu > bd:
                bd = 0.0
            else:
                bu = 0.0
            out[f"brow_up_{s}"] = float(np.clip(self.fl[f"brow_up_{s}"](bu, t), 0, 1))
            out[f"brow_down_{s}"] = float(np.clip(self.fl[f"brow_down_{s}"](bd, t), 0, 1))
        return out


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


# --------------------------------------------------------------------------- tracker
class LiveTracker:
    def __init__(self, cfg, readers, log=print):
        self.cfg = cfg
        self.lc = cfg["live"]
        self.readers = dict(zip(EYES, readers))
        self.log = log
        models = resolve_path(cfg["model"]["models_dir"])
        self.predictor = Predictor(models, log)
        self.calib = Calibration(models / "calibration.json")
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
        self.paused_output = False
        self._last_snap = 0.0
        self.snap_dir = models
        from .autocal import AutoLids, DriftCorrector, PlaySaver, SlipDetector
        self.autolids = AutoLids(self.calib)
        self.drift = DriftCorrector(max_deg=self.lc.get("drift_max_deg", 3.0))
        self.slip = SlipDetector(warn_px=self.lc.get("slip_warn_px", 7.0))
        self.saver = None
        if self.lc.get("save_play_frames", True):
            try:
                self.saver = PlaySaver(resolve_path(self.lc.get("play_dir", "data/play")),
                                       keep_frames=self.lc.get("play_keep_frames", 60000), log=log)
            except Exception as exc:
                log(f"Not saving play frames: {exc}")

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
        if self.saver is not None:
            self.saver.close()
        if self.extra:
            self.extra.close()

    def snapshot(self):
        with self._lock:
            return dict(self.state), {k: dict(v) for k, v in self.raw.items()}, self.fps

    def _frames(self, last):
        grays, newest = {}, False
        for e, r in self.readers.items():
            seq, _, jpeg = r.get_latest()
            if jpeg is None:
                continue
            if seq != last.get(e):
                newest = True
                last[e] = seq
            grays[e] = jpeg
        return grays, newest

    def _run(self):
        last = {}
        times = []
        while not self._stop.is_set():
            self.predictor.reload()
            if not self.predictor.ready:
                time.sleep(0.5)
                continue
            jpegs, new = self._frames(last)
            if not new:
                time.sleep(0.001)
                continue
            grays = {e: decode_gray(j) for e, j in jpegs.items()}
            try:
                raw = self.predictor.predict(grays)
            except Exception as exc:
                self.log(f"Model error: {exc}")
                time.sleep(0.5)
                continue
            t = time.perf_counter()
            cal = {}
            for e, v in raw.items():
                y, p = self.calib.gaze(e, v["yaw"], v["pitch"])
                cal[e] = dict(v, yaw=y, pitch=p, open=self.calib.openness(e, v["open"]))
            out = self.post(cal, t)
            # self-correction while playing
            opens = {"left": out["open_l"], "right": out["open_r"]}
            if self.lc.get("auto_eyelids", True):
                self.autolids.feed(raw, t)
            if self.lc.get("auto_drift", True):
                # (without the slider offsets, so moving a slider isn't "corrected" away)
                fy = 0.5 * (out["left_yaw"] + out["right_yaw"]) - self.lc.get("yaw_offset_deg", 0.0)
                fp = 0.5 * (out["left_pitch"] + out["right_pitch"]) - self.lc.get("pitch_offset_deg", 0.0)
                off = self.drift.feed(fy, fp, min(opens.values()) > 0.6, t)
                for side in ("left", "right"):
                    out[f"{side}_yaw"] += float(off[0])
                    out[f"{side}_pitch"] += float(off[1])
                out["drift_yaw"], out["drift_pitch"] = float(off[0]), float(off[1])
            out["slip_px"] = self.slip.feed(grays, opens, t)
            out["headset_moved"] = self.slip.moved
            if self.saver is not None:
                self.saver.offer(jpegs, raw, t)
            if self.lc.get("pupils", True):
                for e, side in (("left", "l"), ("right", "r")):
                    out[f"pupil_{side}"] = self.pupils[e].update(grays.get(e), out[f"open_{side}"])
            if not self.paused_output:
                self._send(out)
            times.append(t)
            times = [x for x in times if t - x < 1.0]
            with self._lock:
                self.state, self.raw, self.fps = out, raw, float(len(times))
            if t - self._last_snap > 1.0:
                self._last_snap = t
                self._snapshot(grays, raw, out)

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
        """Shows a few dots (and one 'close your eyes'), fits the per-eye correction. ~15 s."""
        from .overlay import Voice, beep
        log = log or self.log
        voice = Voice() if self.cfg["recorder"].get("voice", True) else None

        def say(t):
            if voice:
                voice.say(t)
        stop_event = stop_event or threading.Event()
        if not self.predictor.ready:
            log("No trained model yet - record a session and train first.")
            return False
        rc = self.cfg["recorder"]
        gy, gp = rc["grid_yaw_deg"] * 0.7, rc["grid_pitch_deg"] * 0.7
        points = points or [(0, 0), (-gy, 0), (gy, 0), (0, gp), (0, -gp)]
        samples = {e: {"pred": [], "true": [], "open": [], "closed": []} for e in EYES}
        self.paused_output = False
        old_calib = json.loads(json.dumps(self.calib.data))
        slip_refs = []
        # measure with the identity calibration
        self.calib.data = {e: {"A": [[1, 0, 0], [0, 1, 0]], "open_ref": 1.0, "closed_ref": 0.0} for e in EYES}

        def collect(seconds, settle, text, target, kind):
            t0 = time.perf_counter()
            buf = {e: [] for e in EYES}
            while time.perf_counter() - t0 < seconds:
                if stop_event.is_set() or not display.poll():
                    raise KeyboardInterrupt
                t = time.perf_counter() - t0
                scale = 1 + 2 * max(0, 1 - t / settle) if kind == "dot" else 1
                display.show(renderer.render(text, target, scale))
                if t > settle:
                    _, raw, _ = self.snapshot()
                    for e, v in raw.items():
                        buf[e].append(v)
                time.sleep(1 / 20)
            return buf

        try:
            say("Quick calibration. Look at each dot.")
            for tgt in points:
                buf = collect(1.8, 0.8, "Look at the dot.", tgt, "dot")
                slip_refs.append({e: decode_gray(r.get_latest()[2]) if r.get_latest()[2] is not None else None
                                  for e, r in self.readers.items()})
                for e in EYES:
                    vs = buf[e]
                    if len(vs) >= 5:
                        yaw = float(np.median([v["yaw"] for v in vs]))
                        pitch = float(np.median([v["pitch"] for v in vs]))
                        samples[e]["pred"].append((yaw, pitch))
                        samples[e]["true"].append(self._eye_target(e, tgt))
                        samples[e]["open"] += [v["open"] for v in vs]
            say("Close both eyes until the beep.")
            time.sleep(1.5)
            beep(520, 120)
            buf = collect(2.5, 1.0, "Close both eyes until the beep.", (0, 0), "text")
            beep(990, 180)
            say("Done.")
            for e in EYES:
                samples[e]["closed"] += [v["open"] for v in buf[e]]
        except KeyboardInterrupt:
            self.calib.data = old_calib
            log("Calibration cancelled.")
            return False
        finally:
            if voice:
                time.sleep(0.8)
                voice.close()

        new = {}
        for e in EYES:
            s = samples[e]
            A = Calibration.fit(s["pred"], s["true"])
            open_ref = float(np.median(s["open"])) if s["open"] else 1.0
            closed_ref = float(np.median(s["closed"])) if s["closed"] else 0.0
            if closed_ref > 0.35:  # eye didn't read as closed (late / not fully closed): keep the model's own scale
                closed_ref = 0.0
            if open_ref - closed_ref < 0.3:  # model didn't see a clear difference: don't rescale
                open_ref, closed_ref = 1.0, 0.0
            new[e] = {"A": A, "open_ref": open_ref, "closed_ref": closed_ref}
            res = [np.hypot(*(np.array(Calibration_apply(A, p)) - np.array(t)))
                   for p, t in zip(s["pred"], s["true"])]
            if res:
                log(f"{e} eye: {len(s['pred'])} dots, remaining error {np.mean(res):.1f}°")
        self.calib.data = new
        self.autolids.calib = self.calib
        self.calib.save()
        self.drift.reset(time.perf_counter())
        if slip_refs:
            self.slip.clear()
            for g in slip_refs:
                self.slip.add_reference(g)
        for f in self.post.f.values():
            f.reset()
        log("Calibration saved.")
        return True

    def _eye_target(self, eye, tgt):
        from .dataset import eye_gaze
        rc = self.cfg["recorder"]
        return eye_gaze(tgt[0], tgt[1], eye, self.cfg["model"]["ipd_mm"] / 1000.0, rc["overlay_distance_m"])


def Calibration_apply(A, p):
    return (A[0][0] * p[0] + A[0][1] * p[1] + A[0][2], A[1][0] * p[0] + A[1][1] * p[1] + A[1][2])
