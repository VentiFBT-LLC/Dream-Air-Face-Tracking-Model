"""Live tracking: calibration.json (Facet's sections and an old build-30 file), the post-processing (each eye on its own,
the outlier gate, borrowing, blinks, winks and the wink guard, the close-below cap, fused mode), keep gaze aligned, the
quick calibration's fit, the model loader (facet-eye v3 crop and pupil output, older models, the worse-model guard),
a LiveTracker against the fake eye stream with a tiny model exported here, and the headset slip follower through a
LiveTracker on a still eye picture moved about.

Ported from Facet's tests (tests/AppTests EyeSectionsTests.cs, EyeIndependentTests.cs, EyeOutputTests.cs,
EyeProtocolTests.cs, EyeFacetModelTests.cs).

    python tests/test_live.py
"""
import copy
import json
import math
import os
import random
import shutil
import socket
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyetrack.autocal import AutoAlign  # noqa: E402
from eyetrack.calibration import WINK_OPEN_ABOVE_DEFAULT, EyeCal, EyeCalibration, SQUINT_FLOOR_MIN  # noqa: E402
from eyetrack.config import DEFAULTS  # noqa: E402
from eyetrack.live import (CLOSE_BELOW_MAX, InputSpec, LidFilter, LiveTracker, PostProcessor, Predictor,  # noqa: E402
                           QuickCalibration, certainty, slip_text, to_etvr)

NAN = float("nan")
TMP = Path(tempfile.mkdtemp(prefix="test_live_"))
PASSED = []


def check(ok, what):
    assert ok, what
    PASSED.append(what)


def lc(**over):
    d = copy.deepcopy(DEFAULTS["live"])
    d.update(over)
    return d


def EP(yaw, pitch=0.0, open=1.0, logvar=-5.0, squint=0.0, wide=0.0):
    return {"yaw": yaw, "pitch": pitch, "logvar": logvar, "open": open, "squint": squint, "wide": wide,
            "brow_up": 0.0, "brow_down": 0.0}


def SR(open, squint=0.0, wide=0.0, yaw=0.0, pitch=0.0):
    return {"yaw": yaw, "pitch": pitch, "logvar": -5.0, "open": open, "squint": squint, "wide": wide, "pupil": None}


class Stream:
    """A 60 Hz stream through one PostProcessor."""

    def __init__(self, config=None):
        self.post = PostProcessor(config or lc())
        self.t = 100.0

    def step(self, left, right, cal=None):
        self.t += 1 / 60.0
        return self.post({"left": left, "right": right}, self.t, cal)

    def run(self, frames, left, right, cal=None):
        return [self.step(left(i), right(i), cal) for i in range(frames)]


def find(outs, pred, start=0):
    for i in range(start, len(outs)):
        if pred(outs[i]):
            return i
    return -1


# ----------------------------------------------------------------------------------------------- calibration.json
def test_calibration_file():
    path = TMP / "cal" / "calibration.json"
    path.parent.mkdir(parents=True)
    path.write_text('{"left": {"A": [[1, 0, 2], [0, 1, -1]], "open_ref": 0.9, "closed_ref": 0.1, "custom_eye": [1, 2]}, '
                    '"right": {"open_ref": 1.0}, "from_python": {"k": "v"}}', encoding="utf-8")
    c = EyeCalibration.load(path)
    check(c.eyes[0].A[2] == 2 and c.eyes[0].open_ref == 0.9 and math.isnan(c.eyes[0].half_ref) and c.eyes[0].wink_dip is None
          and math.isnan(c.blink_pair_ms) and c.wink_open_above == WINK_OPEN_ABOVE_DEFAULT and c.done("lids") is None,
          "an older calibration.json reads as before; nothing measured yet")
    l, r = c.eyes
    l.half_ref, l.offset_yaw, l.offset_pitch, l.wink_dip = 0.3, 1.25, -0.5, [0.02, 0.05, 0.1, 0.4, 0.62]
    l.blink_close_below, l.blink_drop, l.squint_max, l.wide_max, l.squint_open = 0.42, 0.24, 0.9, 0.8, 0.2
    l.squint_neutral, l.wide_neutral = 0.05, 0.12
    r.wink_dip = [0.0, 0.0, 0.05, 0.3, 0.5]
    c.blink_pair_ms, c.blink_other_open, c.wink_other_open = 240.0, 0.47, 0.75
    c.mark_done("lids", datetime(2026, 12, 12, 9, 30, 5))
    c.save(path)
    b = EyeCalibration.load(path)
    bl = b.eyes[0]
    check(bl.half_ref == 0.3 and bl.offset_yaw == 1.25 and bl.offset_pitch == -0.5 and bl.wink_dip == l.wink_dip
          and b.eyes[1].wink_dip == r.wink_dip and bl.blink_close_below == 0.42 and bl.blink_drop == 0.24
          and bl.squint_max == 0.9 and bl.wide_max == 0.8 and bl.squint_open == 0.2 and bl.squint_neutral == 0.05
          and bl.wide_neutral == 0.12 and b.blink_pair_ms == 240 and b.blink_other_open == 0.47 and b.wink_other_open == 0.75
          and b.done("lids") == datetime(2026, 12, 12, 9, 30, 5),
          "every section's key saves and reads back exactly, with when the section was done")
    root = json.loads(path.read_text(encoding="utf-8"))
    check("from_python" in root and "custom_eye" in root["left"] and "half_ref" not in root["right"]
          and not path.with_name("calibration.json.tmp").exists(),
          "unknown keys are kept (top level and per eye); unmeasured keys are not written; saved atomically")
    check(abs(EyeCalibration.load(path).wink_open_above - (0.52 + 0.72) / 2) < 1e-9,
          "the wink guard's start level sits between the blinks' trailing eye and the winks' open eye")
    c.blink_other_open, c.wink_other_open = 0.8, 0.6
    check(abs(c.wink_open_above - 0.85) < 1e-9, "when blinks and winks overlap, blinks win")

    # the openness curve
    check(abs(l.map(0.1)) < 1e-12 and abs(l.map(0.3) - 0.5) < 1e-12 and abs(l.map(0.9) - 1) < 1e-12
          and abs(l.map(0.2) - 0.25) < 1e-12 and abs(l.map(0.6) - 0.75) < 1e-12,
          "three points: closed 0, half-closed 0.5, open 1, straight between")
    straight = EyeCal()
    straight.open_ref, straight.closed_ref, straight.half_ref = 0.9, 0.1, 0.88
    check(abs(straight.map(0.5) - 0.5) < 1e-12, "a half point not between closed and open is ignored")
    five = EyeCal()
    five.closed_ref, five.quarter_ref, five.half_ref, five.three_quarter_ref, five.open_ref = 0.05, 0.15, 0.4, 0.85, 0.97
    check(abs(five.map(0.05)) < 1e-12 and abs(five.map(0.15) - 0.25) < 1e-12 and abs(five.map(0.4) - 0.5) < 1e-12
          and abs(five.map(0.85) - 0.75) < 1e-12 and abs(five.map(0.97) - 1) < 1e-12 and abs(five.map(0.625) - 0.625) < 1e-12
          and abs(five.map(1.03) - 1.125) < 1e-12 and five.map(0.0) < 0,
          "five points: closed, a quarter, half, three-quarters, open, straight between and past the ends")
    unordered = EyeCal()
    unordered.closed_ref, unordered.quarter_ref, unordered.half_ref, unordered.three_quarter_ref, unordered.open_ref = \
        0.05, 0.5, 0.4, 0.95, 0.97
    check(abs(unordered.map(0.5) - 0.25) < 1e-12 and abs(unordered.map(0.97) - 1) < 1e-12
          and abs(unordered.map(0.735) - 0.625) < 1e-12,
          "a point under the one below it or within 0.05 of open is skipped; the curve still rises")
    l.quarter_ref, l.three_quarter_ref = 0.18, 0.6
    c.save(path)
    q = EyeCalibration.load(path)
    check(q.eyes[0].quarter_ref == 0.18 and q.eyes[0].three_quarter_ref == 0.6 and math.isnan(q.eyes[1].quarter_ref),
          "the in-between points save and read back; unmeasured stays unmeasured")
    l.quarter_ref = l.three_quarter_ref = NAN

    # squint and wide scaling
    S = EyeCal.scale
    check(S(0.12, 0.12, 0.8) == 0 and abs(S(0.8, 0.12, 0.8) - 1) < 1e-12 and abs(S(0.46, 0.12, 0.8) - 0.5) < 1e-12
          and S(0.05, 0.12, 0.8) == 0 and abs(S(0.56, 0.12, NAN) - 0.5) < 1e-12 and abs(S(0.3, 0, NAN) - 0.3) < 1e-12,
          "sent = max(0, (raw - neutral) / (most - neutral)), the most 1 when not measured")

    # the squint floor
    sc = EyeCalibration()
    sc.eyes[0].squint_open, sc.eyes[0].squint_max = 0.2, 1.0
    squinting, tight = sc.apply(0, SR(0.15, squint=1)), sc.apply(0, SR(0.02, squint=1))
    light, none = sc.apply(0, SR(0.15, squint=0.2)), EyeCalibration().apply(0, SR(0.15, squint=1))
    check(squinting["open"] >= SQUINT_FLOOR_MIN and abs(tight["open"] - 0.02) < 1e-6 and abs(light["open"] - 0.15) < 1e-6
          and abs(none["open"] - 0.15) < 1e-6,
          "a strong squint reading 0.15 open is floored; a tight close stays shut; a light squint and an unmeasured eye unchanged")
    post, post_no, nc = PostProcessor(lc()), PostProcessor(lc()), EyeCalibration()
    t, min_sq, min_no = 100.0, 1.0, 1.0
    for i in range(120):
        t += 1 / 60.0
        o = 1.0 if i < 20 else max(0.15, 1.0 - (i - 20) * 0.05)
        s = 0.0 if i < 20 else min(1.0, (i - 20) * 0.06)
        min_sq = min(min_sq, post({"left": sc.apply(0, SR(o, s)), "right": sc.apply(1, SR(1.0))}, t, sc)["open_l"])
        min_no = min(min_no, post_no({"left": nc.apply(0, SR(o, s)), "right": nc.apply(1, SR(1.0))}, t, nc)["open_l"])
    check(min_sq >= 0.5 and min_no == 0, f"squinting: the avatar's eye stays {min_sq:.2f} open; without the squint section it shut")

    # the gaze offset
    gp = b.apply(0, SR(1.0, yaw=3, pitch=1))
    check(abs(gp["yaw"] - (3 + 2 + 1.25)) < 1e-9 and abs(gp["pitch"] - (1 - 1 - 0.5)) < 1e-9, "Recentre's offset adds after the affine")

    # a quick calibration afterwards
    fit = EyeCalibration()
    fit.eyes[0].A, fit.eyes[0].open_ref, fit.eyes[0].closed_ref = [1.1, 0, 3, 0, 0.9, -2], 0.95, 0.05
    merged = b.clone()
    merged.take_quick(fit)
    fresh = EyeCalibration()
    fresh.take_quick(fit)
    check(merged.eyes[0].A == fit.eyes[0].A and merged.eyes[0].offset_yaw == 0 and merged.eyes[0].open_ref == 0.9
          and merged.eyes[0].half_ref == 0.3 and merged.eyes[0].wink_dip is not None and merged.blink_pair_ms == 240
          and fresh.eyes[0].open_ref == 0.95 and fresh.eyes[0].closed_ref == 0.05 and b.eyes[0].A[0] == 1,
          "a quick calibration takes the new gaze fit (offset back to 0), keeps the eyelid section, winks and blinks")

    # the auto-align's centre
    cc = EyeCalibration()
    cc.centre_yaw, cc.centre_pitch = 1.25, -2.5
    cc.save(path)
    back = EyeCalibration.load(path)
    check(back.centre_yaw == 1.25 and back.centre_pitch == -2.5 and math.isnan(EyeCalibration().centre_yaw)
          and back.clone().centre_pitch == -2.5, "the learned centre saved in calibration.json (gaze_centre) and read back")


def test_build30_calibration():
    old = {"left": {"A": [[1.02, 0.01, -1.5], [0.0, 0.97, 2.25]], "open_ref": 0.93, "closed_ref": 0.08},
           "right": {"A": [[1, 0, 0.5], [0, 1, -0.5]], "open_ref": 1.0, "closed_ref": 0.0}}
    path = TMP / "b30" / "calibration.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(old, indent=2), encoding="utf-8")
    c = EyeCalibration.load(path)
    y, p = c.gaze("left", 10, 5)
    check(abs(y - (1.02 * 10 + 0.01 * 5 - 1.5)) < 1e-12 and abs(p - (0.97 * 5 + 2.25)) < 1e-12
          and abs(c.openness("left", 0.93) - 1) < 1e-12 and abs(c.openness("left", 0.08)) < 1e-12
          and c.gaze("right", 0, 0) == (0.5, -0.5) and not c.sections and math.isnan(c.centre_yaw),
          "a build-30 calibration.json loads: gaze through A, the eyelid line from closed_ref to open_ref")
    c.save(path)
    check(json.loads(path.read_text(encoding="utf-8")) == old, "saved again it is the same file content (nothing added)")


# ----------------------------------------------------------------------------------------------- post-processing
def test_independent_gaze():
    check(PostProcessor(lc()).independent and not PostProcessor(lc(eye_mode="fused")).independent
          and not PostProcessor(lc(eye_mode="FUSED")).independent,
          "eye_mode: independent by default, \"fused\" (any case) selects the fused post-processing")
    for name, ly, ry in (("crossing", 25.0, -27.0), ("converging", 8.0, -8.0), ("both right", 20.0, 20.0)):
        s = Stream()
        s.run(60, lambda i: EP(0, -4), lambda i: EP(0, -4))
        o = s.run(60, lambda i: EP(ly, -4), lambda i: EP(ry, -4))[-1]
        check(abs(o["left_yaw"] - ly) < 0.5 and abs(o["right_yaw"] - ry) < 0.5 and abs(o["left_pitch"] + 4) < 0.3
              and abs(o["right_pitch"] + 4) < 0.3 and not o["borrow_l"] and not o["borrow_r"]
              and s.post.counters.disagreement == 0 and o["gaze_valid"] and abs(o["vergence"] - (ly - ry)) < 1
              and abs(o["combined_yaw"] - (ly + ry) / 2) < 0.5,
              f"{name}: each eye follows itself, no eye rejected")

    # one eye lost at extreme yaw: the right eye's model gets unsure while both look far right
    s = Stream()
    s.run(90, lambda i: EP(28, 2), lambda i: EP(31, 2))
    lost = s.run(30, lambda i: EP(28 + i * 0.1, 2), lambda i: EP(-5, 10, logvar=-1))
    during = lost[3:]
    worst = max(abs(o["right_yaw"] - o["left_yaw"]) - 0.01 for o in during)
    check(all(o["borrow_r"] and not o["borrow_l"] for o in during) and max(o["right_yaw"] for o in during) < 33
          and min(o["right_yaw"] for o in during) > 27 and worst <= 3
          and all(o["gaze_valid"] and o["conf_r"] == 0 and o["conf_l"] > 0.5 for o in during),
          "right eye lost at far right: it borrows the left eye's gaze plus their last offset, its confidence 0")
    back = s.run(30, lambda i: EP(31, 2), lambda i: EP(38, 2))

    def max_step(prev, outs):
        m = 0.0
        for o in outs:
            m, prev = max(m, abs(o["right_yaw"] - prev)), o["right_yaw"]
        return m
    step = max_step(lost[-1]["right_yaw"], back[:12])
    nb = Stream(lc(borrow_blend_ms=0))
    nb.run(90, lambda i: EP(28, 2), lambda i: EP(31, 2))
    nb_lost = nb.run(30, lambda i: EP(28 + i * 0.1, 2), lambda i: EP(-5, 10, logvar=-1))
    step_nb = max_step(nb_lost[-1]["right_yaw"], nb.run(12, lambda i: EP(31, 2), lambda i: EP(38, 2)))
    check(not back[0]["borrow_r"] and not back[1]["borrow_r"] and abs(back[-1]["right_yaw"] - 38) < 1
          and step < step_nb and step < 2.5,
          f"it comes back blended over 100 ms: largest step {step:.2f} deg a frame ({step_nb:.2f} without the blend)")
    a = Stream(lc(outlier_gate=False))
    a.run(60, lambda i: EP(10), lambda i: EP(6))
    ab = a.run(20, lambda i: EP(12), lambda i: None)[-1]
    check(ab["borrow_r"] and not ab["present_r"] and abs(ab["right_yaw"] - (12 - 4 * math.exp(-20 / 60.0))) < 0.6,
          "an absent eye borrows too, the offset between the eyes decaying")
    both = Stream()
    both.run(60, lambda i: EP(10), lambda i: EP(-6))
    closed = both.run(6, lambda i: EP(10, open=0.05), lambda i: EP(-6, open=0.05))[-1]
    check(not closed["borrow_l"] and not closed["borrow_r"] and abs(closed["left_yaw"] - 10) < 0.5
          and abs(closed["right_yaw"] + 6) < 0.5 and closed["gaze_valid"],
          "both eyes closed (a blink): each holds its own gaze, nothing borrowed")

    # gate rule 2
    s = Stream()
    s.run(60, lambda i: EP(-10), lambda i: EP(10))
    same = s.post.counters.disagreement
    o = s.run(30, lambda i: EP(-10), lambda i: EP(10, logvar=-3.2))[-1]
    check(same == 0 and s.post.counters.disagreement > 20 and o["borrow_r"] and not o["borrow_l"] and abs(o["left_yaw"] + 10) < 0.5,
          "eyes 20 deg apart (diverging): kept while equally sure; the clearly less sure eye dropped and borrowing")
    cross = Stream()
    outs = cross.run(60, lambda i: EP(25), lambda i: EP(-27, logvar=-3.2))
    check(cross.post.counters.disagreement == 0 and not outs[-1]["borrow_r"] and abs(outs[-1]["right_yaw"] + 27) < 0.5,
          "crossed eyes, one less sure: crossing is real, nothing dropped")

    # confidence 0..1
    check(certainty(-6, -2.5) == 1 and certainty(-2.5, -2.5) == 0 and abs(certainty(-5.62, -2.5) - 0.891) < 0.001
          and certainty(-8, -2.5) == 1 and certainty(3, -2.5) == 0,
          "gaze confidence 0..1 from the log-variance: 1 at -6, 0 at gate_logvar_abs")
    o = Stream().run(30, lambda i: EP(0, logvar=-5.625), lambda i: EP(0, logvar=-4, open=0.5))[-1]
    check(abs(o["conf_l"] - 0.891) < 0.01 and abs(o["weight_l"] - 16.65) < 0.05 and 0 < o["conf_r"] < certainty(-4, -2.5),
          "the outputs carry the 0..1 confidence and the fusion weight apart")


def test_independent_lids():
    for left_winks in (True, False):
        def wink(i, winking):
            return EP(0, open=(0.6 - 0.25 * i if i < 3 else 0.02) if winking else (0.95 if i < 30 else 0.97))
        s = Stream()
        s.run(60, lambda i: EP(0), lambda i: EP(0))
        w = s.run(30, lambda i: wink(i, left_winks), lambda i: wink(i, not left_winks))
        after = s.run(30, lambda i: EP(0), lambda i: EP(0))
        other_min = min(o["open_r" if left_winks else "open_l"] for o in w + after)
        closed_max = max(o["open_l" if left_winks else "open_r"] for o in w[4:])
        check(other_min >= 0.94 and closed_max == 0, f"{'left' if left_winks else 'right'} wink: that eye shut, the other stays open")

    s = Stream()
    s.run(60, lambda i: EP(0), lambda i: EP(0))
    b = s.run(30, lambda i: EP(0, open=0.05 if i < 8 else 0.97), lambda i: EP(0, open=0.05 if i < 8 else 0.97))
    cl, cr = find(b, lambda o: o["open_l"] == 0), find(b, lambda o: o["open_r"] == 0)
    ol, or_ = find(b, lambda o: o["open_l"] > 0, cl), find(b, lambda o: o["open_r"] > 0, cr)
    check(cl == 0 and cr == 0 and ol == or_ and ol >= 8, "blink of both eyes: closed together at once, reopen on the same frame")
    g = Stream()
    g.run(60, lambda i: EP(0), lambda i: EP(0))
    st = g.run(30, lambda i: EP(0, open=0.05 if i < 8 else 0.97), lambda i: EP(0, open=0.05 if 3 <= i < 11 else 0.97))
    scl, scr = find(st, lambda o: o["open_l"] == 0), find(st, lambda o: o["open_r"] == 0)
    sol, sor = find(st, lambda o: o["open_l"] > 0, scl), find(st, lambda o: o["open_r"] > 0, scr)
    check(scl == 1 and scr == 3 and sol == 8 and sor == 11 and all(o["open_l"] == 0 and o["open_r"] == 0 for o in st[3:8]),
          "blink with the right eye 50 ms behind: a pair, each reopens with its own reading")
    h = Stream()
    h.run(60, lambda i: EP(0), lambda i: EP(0))
    half = h.run(30, lambda i: EP(0, open=0.55 if i < 15 else 0.95), lambda i: EP(0, open=0.1 if i < 15 else 0.95))
    check(half[0]["open_l"] == 0 and half[0]["open_r"] == 0 and find(half, lambda o: o["open_l"] > 0) == 15
          and find(half, lambda o: o["open_r"] > 0) == 15,
          "a blink with one eye read half shut: both shut at once and reopen together")
    d = Stream()
    d.run(60, lambda i: EP(0), lambda i: EP(0))
    dip = d.run(10, lambda i: EP(0, open=0.1 if i == 2 else 1.0), lambda i: EP(0))
    check(all(o["open_r"] > 0.99 and o["open_l"] > 0 for o in dip) and d.post.counters.lid_dip == 1,
          "a one-frame dip of one eye: no blink, the other eye untouched, counted as a lid dip")

    o = Stream().run(60, lambda i: EP(0, open=0.8, squint=0.8), lambda i: EP(0, open=1.0, wide=0.7))[-1]
    of = Stream(lc(eye_mode="fused")).run(60, lambda i: EP(0, open=0.8, squint=0.8), lambda i: EP(0, open=1.0, wide=0.7))[-1]
    check(abs(o["squint_l"] - 0.8) < 0.02 and o["squint_r"] == 0 and abs(o["wide_r"] - 0.7) < 0.02 and o["wide_l"] == 0
          and of["squint_l"] < 0.7 and of["wide_r"] < 0.6, "squint left, wide right: each eye its own (fused mode links them)")
    e = to_etvr(dict(o, open_l=1.0, open_r=1.0, wide_l=0.0), lc())
    check(e["EyeLidLeft"] == 1 and abs(e["EyeLidRight"] - (1 + 0.3 * o["wide_r"])) < 1e-9 and "PupilDilation" not in e,
          "wide_lid_boost per eye: only the wide eye's lid goes above 1; no pupil value without pupils")


def test_wink_guard():
    cal = EyeCalibration()
    cal.eyes[0].wink_dip = [0.05, 0.05, 0.1, 0.5, 0.8]
    cal.eyes[1].wink_dip = [0.05, 0.05, 0.1, 0.5, 0.8]
    dip = [0.4, 0.25, 0.3, 0.37, 0.44, 0.5, 0.6, 0.7, 0.75, 0.83, 0.88, 0.9]

    def left_at(i):
        return dip[i - 34] if 34 <= i < 34 + len(dip) else 0.97

    def right_at(i):
        return 1.0 if i < 30 else 0.6 if i == 30 else 0.0 if i < 210 else 1.0

    def wink(k):
        return Stream().run(260, lambda i: EP(0, open=left_at(i)), lambda i: EP(0, open=right_at(i)), k)
    before, after = wink(None), wink(cal)
    min_before, min_after = min(o["open_l"] for o in before), min(o["open_l"] for o in after)
    check(min_before == 0 and min_after >= 0.9 and all(o["open_r"] == 0 for o in after[40:190]),
          f"a right wink whose left eye dips to 0.25: without the wink calibration the left eye shut, with it it stays {min_after:.2f}")
    blink = Stream().run(80, lambda i: EP(0, open=0.97 if i < 30 else 0.7 if i == 30 else 0.4 if i < 33 else 0.02 if i < 40 else 1.0),
                         lambda i: EP(0, open=1.0 if i < 30 else 0.5 if i == 30 else 0.02 if i < 40 else 1.0), cal)
    sl, sr = find(blink, lambda o: o["open_l"] == 0), find(blink, lambda o: o["open_r"] == 0)
    check(sl > 0 and sr > 0 and abs(sl - sr) <= 3, "a blink (the left eye 3 frames behind): both eyes shut")
    in_wink = Stream().run(160, lambda i: EP(0, open=0.02 if 100 <= i < 110 else 0.97),
                           lambda i: EP(0, open=1.0 if i < 30 else 0.03), cal)
    check(all(o["open_l"] == 0 for o in in_wink[102:108]) and all(o["open_l"] > 0.9 for o in in_wink[40:95]),
          "a blink of the open eye during a held wink (beyond its wink dip) shuts it")
    slow = Stream().run(260, lambda i: EP(0, open=max(0.0, 1 - max(0, i - 20) / 120.0)),
                        lambda i: EP(0, open=max(0.0, 1 - max(0, i - 20) / 120.0)), cal)
    l0, r0 = find(slow, lambda o: o["open_l"] == 0), find(slow, lambda o: o["open_r"] == 0)
    check(l0 > 0 and r0 > 0 and abs(l0 - r0) <= 2, "a slow blink of both eyes: both shut together")


def test_close_below_cap():
    f = LidFilter(6.0, 1.0, close_below=0.5)
    t = 0.0
    for _ in range(60):
        t += 1 / 60.0
        v = f(0.45, t)
    check(CLOSE_BELOW_MAX == 0.35 and not f.in_blink and v > 0.4 and f.shut_below == 0.35,
          "the lid filter's close-below never sits above 0.35, whatever the calibration says")
    for level, close_below, shut in ((0.45, 0.5, False), (0.25, 0.3, True)):
        cal = EyeCalibration()
        for e in cal.eyes:
            e.blink_close_below = close_below
        outs = Stream().run(240, lambda i: EP(0, open=max(level, 1.0 - i * (1.0 - level) / 120.0)),
                            lambda i: EP(0, open=max(level, 1.0 - i * (1.0 - level) / 120.0)), cal)
        held = outs[150:]
        check(all((o["open_l"] == 0) == shut and (o["open_r"] == 0) == shut for o in held),
              f"eyelids lowered slowly to {level} with the user's close-below {close_below}: "
              + ("shut" if shut else "shown as they are, not snapped shut"))


def test_fused_and_selftest():
    cfg = lc()
    fake = {e: dict(yaw=5.0, pitch=2.0, logvar=-2.0, open=1.0, squint=0.0, wide=0.0) for e in ("left", "right")}
    out = PostProcessor(cfg)(fake, 1.0)
    check(abs(to_etvr(out, cfg)["EyeLidLeft"] - 1.0) < 1e-3, "the app's self-test call works (PostProcessor(cfg)(fake, 1.0), to_etvr)")
    out = PostProcessor(lc(eye_mode="fused"))(fake, 1.0)
    check(abs(to_etvr(out, cfg)["EyeLidLeft"] - 1.0) < 1e-3 and out["present_l"], "and in fused mode")
    s = Stream(lc(eye_mode="fused", outlier_gate=False))
    s.run(60, lambda i: EP(0), lambda i: EP(0))
    o = s.run(60, lambda i: EP(4), lambda i: EP(0))[-1]
    check(abs(o["combined_yaw"] - 2) < 0.3 and abs(o["vergence"] - 4) < 0.5 and abs(o["left_yaw"] - o["right_yaw"] - o["vergence"]) < 1e-9,
          "fused: one gaze between the eyes plus a smoothed vergence")
    w = Stream(lc(eye_mode="fused"))
    w.run(60, lambda i: EP(0), lambda i: EP(0))
    ws = w.run(30, lambda i: EP(0, open=0.02), lambda i: EP(0, open=0.97))
    check(min(o["open_r"] for o in ws) < 0.9, "fused: a wink pulls the open eye (independent mode does not)")


# ----------------------------------------------------------------------------------------------- keep gaze aligned
def test_auto_align():
    rnd = random.Random(7)
    st = {"t": 1000.0, "fy": 0.0, "fp": 0.0, "fix_end": 0.0, "learned": 0}

    def feed(a, secs, sy=0.0, sp=0.0, present=True, open_=True):
        end = st["t"] + secs
        while st["t"] < end:
            t = st["t"]
            if t >= st["fix_end"]:
                st["fy"], st["fp"], st["fix_end"] = 1 + (rnd.random() * 2 - 1) * 4, -2 + (rnd.random() * 2 - 1) * 4, t + 0.3
            if a.feed(present, st["fy"] + sy, st["fp"] + sp, open_, t):
                st["learned"] += 1
            st["t"] += 1 / 60.0

    def near(x, y, tol):
        return abs(x - y) < tol
    slow = AutoAlign.SLOW_DEG_S
    a = AutoAlign(5)
    a.aligned(st["t"])
    feed(a, 130)
    check(st["learned"] == 1 and near(a.ref_yaw, 1, 0.5) and near(a.ref_pitch, -2, 0.5) and abs(a.offset_yaw) <= 10 * slow + 1e-9
          and a.state == AutoAlign.STEADY, "after a Recentre: two minutes later it knows where the gaze sits on average")
    feed(a, 10, present=False)
    feed(a, 20, 3, -1.5)
    waited = abs(a.offset_yaw) < 0.31 and a.state == AutoAlign.REALIGN
    feed(a, 20, 3, -1.5)
    soon = near(a.offset_yaw, -3, 1.0) and near(a.offset_pitch, 1.5, 1.0)
    feed(a, 90, 3, -1.5)
    check(waited and soon and near(a.offset_yaw, -3, 0.6) and near(a.offset_pitch, 1.5, 0.6) and a.state == AutoAlign.STEADY,
          "taken off for 10 s, put back on 3 deg right and 1.5 deg low: nothing for 20 s, by 40 s brought back, firm at 2 minutes")
    before = a.offset_yaw
    feed(a, 3, present=False)
    feed(a, 5, 6, 0)
    check(abs(a.offset_yaw - before) <= 5 * slow + 1e-9, "looking away for 3 s is not a put-on: the shift moves only slowly")
    st["t"] += 12
    feed(a, 45, 9, 0)
    check(a.offset_yaw == -5, "no frames at all for 12 s also counts; a 9 deg shift is corrected only up to 5 deg")
    st["t"] += 12
    feed(a, 60, 0, 0, open_=False)
    check(a.offset_yaw == -5, "eyes closed after the put-on: nothing counted, the shift stays")
    b = AutoAlign(5)
    st["learned"] = 0
    feed(b, 130, 2, 0)
    check(st["learned"] == 0 and near(b.ref_yaw, 3, 0.5) and abs(b.offset_yaw) <= 10 * slow + 1e-9,
          "never aligned: this run's first two minutes are its reference, not saved")
    c = AutoAlign(5, 1, -2)
    feed(c, 130, 2, 0)
    check(c.state == AutoAlign.STEADY and near(c.offset_yaw, -2, 0.6) and near(c.offset_pitch, 0, 0.6),
          "starting with a saved reference counts as a put-on: the headset sitting 2 deg right is corrected")


# ----------------------------------------------------------------------------------------------- quick calibration
def test_quick_calibration():
    rc = DEFAULTS["recorder"]
    qc = QuickCalibration(rc["grid_yaw_deg"], rc["grid_pitch_deg"], 63.0, rc["overlay_distance_m"])
    check(qc.points == [(0.0, 0.0), (-17.5, 0.0), (17.5, 0.0), (0.0, 14.0), (0.0, -14.0)], "five dots: 0.7 of the recording grid")
    M = ([1.2, 0.1, -3.0, -0.05, 0.9, 2.0], [0.95, -0.08, 4.0, 0.12, 1.1, -1.5])   # truth = M . [raw, 1]

    def raw_of(eye, truth):
        m = M[eye]
        a, b, c, d = m[0], m[1], m[3], m[4]
        det, ty, tp = a * d - b * c, truth[0] - m[2], truth[1] - m[5]
        return (d * ty - b * tp) / det, (-c * ty + a * tp) / det
    rnd = random.Random(9)
    t0 = t = 100.0
    qc.feed({"left": SR(0.1, yaw=40, pitch=-30), "right": SR(0.1, yaw=40, pitch=-30)}, t0 - 1)   # before the start: ignored
    qc.begin(t0)
    next_tick, done = t0, False
    while not done:
        if t >= next_tick:
            done = qc.advance(t)["done"]
            next_tick += 0.05
            if done:
                break
        rel = t - t0
        raw = {}
        for e, name in enumerate(("left", "right")):
            if rel < 5 * qc.DOT_S:
                i = int(rel / qc.DOT_S)
                settling = rel - i * qc.DOT_S <= qc.DOT_SETTLE_S
                y, p = raw_of(e, qc.truth(i, e))
                raw[name] = SR(0.1 if settling else 0.92, yaw=40 if settling else y + (rnd.random() - 0.5) * 0.2,
                               pitch=-30 if settling else p + (rnd.random() - 0.5) * 0.2)
            else:
                raw[name] = SR(0.04 + rnd.random() * 0.02)
        qc.feed(raw, t)
        t += 1 / 90.0
    check(abs((t - t0) - qc.total_s) < 0.06 and abs(qc.total_s - 13.0) < 1e-9, "about 13 s: five 1.8 s dots, 1.5 s to close, 2.5 s closed")
    cal, text = qc.fit()
    check(cal is not None and all(abs(cal.eyes[e].A[k] - M[e][k]) < 0.05 for e in range(2) for k in range(6)),
          "each eye's affine recovered from its five dots (settle frames ignored)")
    check(abs(cal.eyes[0].open_ref - 0.92) < 1e-6 and 0.04 < cal.eyes[0].closed_ref < 0.06 and text.startswith("Quick calibration saved"),
          "eyelid references: open from the dots, closed from the eyes shut")
    path = TMP / "quick" / "calibration.json"
    cal.save(path)
    back = EyeCalibration.load(path)
    check(back.eyes[1].A == cal.eyes[1].A and back.eyes[1].closed_ref == cal.eyes[1].closed_ref, "saved and read back exactly")
    qc2 = QuickCalibration(25, 20, 63.0, 1.0)
    qc2.begin(200.0)
    u = 0.0
    while u < 13.2:
        qc2.feed({"left": SR(0.9, yaw=1, pitch=1)}, 200 + u)
        u += 1 / 90.0
    cal2, text2 = qc2.fit()
    check(cal2 is None and "right eye" in text2 and "unchanged" in text2, "no steady gaze from one eye: no calibration")
    check(EyeCalibration.fit([(1, 2)], [(3, 3)]) == [1, 0, 2, 0, 1, 1]
          and EyeCalibration.fit([(0, 0), (1, 1), (2, 2)], [(1, -1), (2, 0), (3, 1)]) == [1, 0, 1, 0, 1, -1]
          and EyeCalibration.lid_refs([0.9], [0.5]) == (0.9, 0.0) and EyeCalibration.lid_refs([0.5], [0.3]) == (1.0, 0.0),
          "fit: one point is an offset, points on one line keep the offset; eyelid references reset when unclear")


# ----------------------------------------------------------------------------------------------- the model
def export_model(out_dir, pupil, size=48):
    import torch
    from facet_eye.data import DEFAULT_CROP
    from facet_eye.export import export
    from facet_eye.model import EyeNet
    torch.manual_seed(1 if pupil else 2)
    net = EyeNet(size=size, width=8, depth=1, pupil=pupil)
    cfg = {"size": size, "width": 8, "depth": 1, "pupil": pupil}
    return export(net, out_dir, cfg, DEFAULT_CROP, (400, 400), {"gaze_err_deg": 2.0}, {})


def set_meta(d, meta, stamp):
    (d / "model_meta.json").write_text(json.dumps(meta), encoding="utf-8")
    ns = int(stamp * 1e9)
    os.utime(d / "model.onnx", ns=(ns, ns))


def test_predictor():
    from eyetrack.fake_stream import render_eye
    from facet_eye.data import prep_eye, to_input
    from facet_eye.export import meta_for
    import onnxruntime as ort

    W = Predictor.worse
    check(W(2.3, True, 2.0, True) and not W(2.15, True, 2.0, True) and W(4.0, False, 2.15, True) and not W(3.0, False, 2.15, True)
          and W(9.0, True, 3.0, False) and not W(4.0, True, 3.0, False) and not W(NAN, True, 2.0, True) and not W(5.0, True, NAN, True),
          "the worse-model guard: held-out errors compared directly (over 1.1x is worse), else above 3 deg and 1.5x")

    from facet_eye.data import DEFAULT_CROP
    v3 = meta_for({"size": 112}, DEFAULT_CROP, (200, 200), {"gaze_err_deg": 2.0}, {})

    def refusal(meta):
        return InputSpec.from_meta(meta)[1]
    s0, r0 = InputSpec.from_meta({})
    bad_crop = copy.deepcopy(v3)
    bad_crop["crop"]["left"] = [0.5, 0.0, 0.4, 0.68]
    check(s0 is not None and not s0.facet_model and s0.size == 112 and r0 is None and InputSpec.from_meta(v3)[0].facet_model
          and refusal(dict(v3, version=4)) == "This eye model needs a newer version of this app."
          and "preprocessing" in refusal(dict(v3, resize="linear")) and refusal(dict(v3, format="other")) is not None
          and refusal(bad_crop) is not None and refusal(dict(v3, input={"channels": ["image", "depth"]})) is not None,
          "model_meta: no format is an older model (whole frame); a newer version, other preprocessing, format, crop or channels refused")

    with_pupil, without = TMP / "model_pupil", TMP / "model_plain"
    export_model(with_pupil, True)
    export_model(without, False)
    logs = []
    p = Predictor(with_pupil, log=logs.append)
    frame_l, frame_r = render_eye(0.4), render_eye(0.4, mirror=True)
    raw = p.predict({"left": frame_l, "right": frame_r})
    sess = ort.InferenceSession(str(with_pupil / "model.onnx"), providers=["CPUExecutionProvider"])
    crop = p.meta["crop"]
    x = to_input(__import__("numpy").stack([prep_eye(frame_l, "left", 48, rect=crop["left"]),
                                            prep_eye(frame_r, "right", 48, rect=crop["right"])]), [0.0, 1.0])
    ref = sess.run(None, {"input": x})
    names = [o.name for o in sess.get_outputs()]
    pu = ref[names.index("pupil")]
    check(p.ready and p.spec.facet_model and p.held_out and p.gaze_err == 2.0 and p.size == 48 and p.has_pupil_output
          and abs(raw["left"]["yaw"] - ref[0][0, 0] * 20) < 1e-4 and abs(raw["right"]["yaw"] + ref[0][1, 0] * 20) < 1e-4
          and abs(raw["left"]["open"] - ref[2][0, 0]) < 1e-5,
          "a facet-eye v3 model loads and runs each eye's crop (the right eye's yaw negated back)")
    check(raw["left"]["pupil"] is not None and abs(raw["left"]["pupil"][0] - pu[0, 0]) < 1e-5
          and abs(raw["right"]["pupil"][0] - (1 - pu[1, 0])) < 1e-5 and abs(raw["right"]["pupil"][1] - pu[1, 1]) < 1e-5
          and abs(raw["left"]["pupil"][2] - 1 / (1 + math.exp(-pu[0, 2]))) < 1e-5,
          "the pupil output: u, v as displayed (the right eye's u unmirrored) and the visibility as a probability")
    check(p.input_to_camera("left", 0.5, 0.5, 400, 400) == (136.0, 136.0)
          and p.input_to_camera("right", 0.0, 1.0, 400, 400) == (128.0, 272.0)
          and p.predict({"left": None, "right": frame_r}).keys() == {"right"},
          "input_to_camera maps the model's input to camera pixels through the eye's crop; an eye without a frame is absent")

    t0 = time.time() - 1000
    set_meta(with_pupil, dict(p.meta, metrics={"gaze_err_deg": 2.3}), t0 + 10)
    check(not p.reload(force=True) and p.gaze_err == 2.0 and "worse (held-out gaze error 2.3° vs 2.0°)" in (p.last_error or ""),
          "a held-out error over 1.1x the running one's is ignored")
    set_meta(with_pupil, dict(p.meta, metrics={"gaze_err_deg": 2.15}), t0 + 20)
    check(p.reload(force=True) and p.gaze_err == 2.15, "within 1.1x it replaces the running model (hot reload)")
    shutil.copy(without / "model.onnx", with_pupil / "model.onnx")
    old_meta = {"version": 2, "input_size": 48, "gaze_scale_deg": 20.0}
    set_meta(with_pupil, dict(old_meta, metrics={"gaze_err_deg": 4.0}), t0 + 30)
    check(not p.reload(force=True) and p.spec.facet_model, "an older model after a v3 one: 4.0 deg is above 3 and 1.5x 2.15, ignored")
    set_meta(with_pupil, dict(old_meta, metrics={"gaze_err_deg": 3.0}), t0 + 40)
    reloaded = p.reload(force=True)
    r2 = p.predict({"left": frame_l})
    sess2 = ort.InferenceSession(str(without / "model.onnx"), providers=["CPUExecutionProvider"])
    ref2 = sess2.run(None, {"input": to_input(prep_eye(frame_l, "left", 48)[None], [0.0])})
    check(reloaded and p.ready and not p.spec.facet_model and not p.has_pupil_output and r2["left"]["pupil"] is None
          and abs(r2["left"]["yaw"] - ref2[0][0, 0] * 20) < 1e-4 and p.input_to_camera("left", 0.5, 0.5, 400, 400) == (200.0, 200.0),
          "an older model (no format, no crop, no pupil output) loads and runs on the whole frame")
    loads = p.loads
    set_meta(with_pupil, dict(v3, version=4, input_size=48), t0 + 50)
    check(not p.reload(force=True) and p.ready and p.loads == loads and p.last_error == "This eye model needs a newer version of this app."
          and not p.reload(force=True), "a newer model format is not loaded, the running one stays, the file is not retried")


# ----------------------------------------------------------------------------------------------- the tracker
def free_port(kind=socket.SOCK_STREAM):
    s = socket.socket(socket.AF_INET, kind)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_tracker():
    from eyetrack.fake_stream import FakeStreamServer
    from eyetrack.mjpeg import LatestFrameReader
    models = TMP / "tracker_models"
    export_model(models, True)
    saved = EyeCalibration()
    saved.centre_yaw, saved.centre_pitch = 1.0, -2.0
    saved.save(models / "calibration.json")
    rx_osc = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx_mod = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for s in (rx_osc, rx_mod):
        s.bind(("127.0.0.1", 0))
        s.settimeout(2.0)
    cfg = copy.deepcopy(DEFAULTS)
    cfg["model"]["models_dir"] = str(models)
    cfg["live"].update(osc_port=rx_osc.getsockname()[1], module_port=rx_mod.getsockname()[1], osc_extra_port=0)
    port = free_port()
    server = FakeStreamServer(port, fps=60).start()
    readers = [LatestFrameReader(f"http://127.0.0.1:{port}/{e}.mjpg", e, 5.0, 0.5).start() for e in ("left", "right")]
    logs, calls = [], []

    def listener(raw, t):
        calls.append((set(raw), t))
    tr = LiveTracker(cfg, readers, log=logs.append)
    tr.add_listener(listener)
    tr.start()
    try:
        end = time.time() + 20
        while time.time() < end and len(calls) < 30:
            time.sleep(0.05)
        state, raw, fps = tr.snapshot()
        keys = {"left_yaw", "left_pitch", "right_yaw", "right_pitch", "vergence", "open_l", "open_r", "squint_l", "squint_r",
                "wide_l", "wide_r", "brow_up_l", "brow_up_r", "brow_down_l", "brow_down_r", "pupil_l", "pupil_r", "conf_l",
                "conf_r", "align_yaw", "align_pitch", "slip_px", "slip_l", "slip_r", "slip_state", "headset_moved"}
        check(len(calls) >= 30 and all(t2 > t1 for (_, t1), (_, t2) in zip(calls, calls[1:])) and keys <= set(state)
              and fps > 0 and state["align_phase"] == AutoAlign.REALIGN,
              f"the tracker runs on the fake stream with a tiny model: {len(calls)} predictions, listener called, the output keys "
              "there; a saved gaze centre starts the auto-align realigning")
        data, _ = rx_mod.recvfrom(256)
        osc, _ = rx_osc.recvfrom(256)
        check(data[:4] == b"DAET" and len(data) == 72 and osc.startswith(b"/avatar/parameters/v2/"),
              "it sends our module's packet and the EyeTrackVR OSC values (to this test's own sockets)")
        cal = EyeCalibration.load(models / "calibration.json")
        cal.mark_done("gaze", datetime.now())
        n = len(calls)
        tr.set_calibration(cal)
        end = time.time() + 10
        while time.time() < end and len(calls) < n + 10:
            time.sleep(0.05)
        check(tr.calibration is cal and tr.snapshot()[0]["align_phase"] == AutoAlign.LEARNING,
              "a calibration aligned by hand since (gaze section newer) makes the auto-align learn the centre again")
        tr.remove_listener(listener)
        time.sleep(0.2)
        n = len(calls)
        time.sleep(0.3)
        check(len(calls) == n, "a removed listener is not called again")
    finally:
        tr.stop()
        for r in readers:
            r.stop()
        server.stop()
        rx_osc.close()
        rx_mod.close()


class StillReader:
    """A stand-in for one eye's LatestFrameReader: a new frame 60 times a second, always the JPEG in .jpeg."""

    def __init__(self, jpeg):
        self.jpeg = jpeg
        self.t0 = time.perf_counter()

    def get_latest(self):
        seq = int((time.perf_counter() - self.t0) * 60) + 1
        return seq, self.t0 + seq / 60, self.jpeg


def test_slip_follow():
    import cv2
    import numpy as np
    from eyetrack.fake_stream import render_eye
    from facet_eye import slip
    from facet_eye.data import prep_eye, to_input
    base = render_eye(0.4)                      # one still eye picture, 400 x 400

    def jpeg(dx, dy):
        return cv2.imencode(".jpg", slip.shift(base, dx, dy), [cv2.IMWRITE_JPEG_QUALITY, 98])[1].tobytes()
    models = TMP / "slip_models"
    export_model(models, False)
    cfg = copy.deepcopy(DEFAULTS)
    cfg["model"]["models_dir"] = str(models)
    cfg["live"].update(osc_port=free_port(socket.SOCK_DGRAM), module_port=free_port(socket.SOCK_DGRAM), osc_extra_port=0)
    readers = [StillReader(jpeg(0, 0)), StillReader(jpeg(0, 0))]
    tr = LiveTracker(cfg, readers, log=lambda s: None)

    class Spy:                                  # the running model session, keeping each input it is given
        def __init__(self, sess):
            self.sess, self.last = sess, None

        def run(self, names, feeds):
            self.last = feeds["input"]
            return self.sess.run(names, feeds)
    spy = tr.predictor.sess = Spy(tr.predictor.sess)
    seen = []
    predict = tr.predictor.predict

    def opened(grays, offsets=None):            # the tiny model's openness means nothing: the eyes read open
        raw = predict(grays, offsets)
        seen.append((grays, offsets, spy.last))
        for v in raw.values():
            v["open"] = 1.0
        return raw
    tr.predictor.predict = opened

    def wait_for(pred, timeout):
        end = time.time() + timeout
        while time.time() < end:
            st = tr.snapshot()[0]
            if st and pred(st):
                return st
            time.sleep(0.03)
        return tr.snapshot()[0]

    def near(off, want):
        return math.hypot(off[0] - want[0], off[1] - want[1]) <= slip.DEADBAND_PX + 0.5
    t_start = time.perf_counter()
    tr.start()
    try:
        st = wait_for(lambda s: s.get("slip_state") == "capturing", 10)
        took = time.perf_counter() - t_start
        check(st.get("slip_state") == "capturing" and 1.8 <= took <= 4.0 and st["slip_l"] == (0, 0)
              and slip_text(st) == "headset slip: no reference yet",
              f"no trained reference: a live one is taken by itself {took:.1f} s after start")
        st = wait_for(lambda s: s.get("slip_state") == "following", 10)
        check(st.get("slip_state") == "following" and tr.slip["left"].reference is not None
              and not tr.slip["left"].trained and st["slip_px"] == 0 and not st["headset_moved"],
              "the live reference is taken from the open frames, following starts at offset 0")
        shift = (10, -6)
        for r in readers:
            r.jpeg = jpeg(*shift)
        st = wait_for(lambda s: near(s["slip_l"], shift) and near(s["slip_r"], shift), 10)
        check(near(st["slip_l"], shift) and near(st["slip_r"], shift) and not st["headset_moved"]
              and abs(st["slip_px"] - max(math.hypot(*st["slip_l"]), math.hypot(*st["slip_r"]))) < 1e-9,
              f"the eye picture moved by {shift} px: the crop follows to {st['slip_l']} / {st['slip_r']}")
        grays, offsets, x = seen[-1]
        crop = tr.predictor.meta["crop"]

        def model_input(offs):
            return to_input(np.stack([prep_eye(grays[e], e, 48, rect=crop[e], offset=offs.get(e)) for e in ("left", "right")]),
                            [0.0, 1.0])
        check(offsets is not None and offsets["left"] != (0, 0) and np.array_equal(x, model_input(offsets))
              and not np.array_equal(x, model_input({})),
              f"the model's input is each eye's crop moved by its offset {offsets['left']} / {offsets['right']} "
              "(prep_eye with offset)")
        check(slip_text({"slip_l": (12, 3), "slip_r": (0, -4)})
              == "following a headset slip: left 12 px right, 3 px down; right 4 px up"
              and slip_text({"slip_l": (0, 0), "slip_r": (0, 0), "slip_state": "following"}) == "",
              "the status line: each eye's offset in px, nothing at (0, 0)")
        cfg["live"]["slip_follow"] = False
        st = wait_for(lambda s: s.get("slip_state") == "off", 5)
        n = len(seen)
        time.sleep(1.0)
        st = tr.snapshot()[0]
        check(st["slip_state"] == "off" and st["slip_l"] == (0, 0) and st["slip_px"] == 0 and not st["headset_moved"]
              and all(o is None for _, o, _ in seen[n:]) and len(seen) > n + 10,
              "slip_follow off: the crop stays where the model has it (offset 0) while the picture stays moved")
        cfg["live"]["slip_follow"] = True
        # a new model with a trained reference: the face sat at (-8, 5) in training, so the crop moves (18, -11)
        trained = {e: slip.Reference(slip.shift(base, -8, 5)).to_json() for e in ("left", "right")}
        meta2 = dict(tr.predictor.meta, slip_reference=trained)
        loads = tr.predictor.loads
        set_meta(models, meta2, time.time() + 5)
        st = wait_for(lambda s: tr.predictor.loads > loads and near(s["slip_l"], (18, -11)), 15)
        check(tr.predictor.loads > loads and tr.slip["left"].trained and tr.slip["right"].trained
              and near(st["slip_l"], (18, -11)) and near(st["slip_r"], (18, -11)) and st["slip_state"] == "following",
              f"a model reload swaps in its trained reference (model_meta.json slip_reference): the crop moves to "
              f"{st['slip_l']}")
        tr.capture_slip_reference()
        time.sleep(1.0)
        check(tr.slip["left"].trained and tr.snapshot()[0]["slip_state"] == "following",
              "a calibration doesn't replace a trained reference")
    finally:
        tr.stop()

    # started with a trained reference in the model: used at once, nothing captured
    readers2 = [StillReader(jpeg(4, 7)), StillReader(jpeg(4, 7))]
    tr2 = LiveTracker(cfg, readers2, log=lambda s: None)
    predict2 = tr2.predictor.predict

    def opened2(grays, offsets=None):
        raw = predict2(grays, offsets)
        for v in raw.values():
            v["open"] = 1.0
        return raw
    tr2.predictor.predict = opened2
    states = set()
    tr2.start()
    try:
        end = time.time() + 10
        st = {}
        while time.time() < end:
            st = tr2.snapshot()[0]
            if st:
                states.add(st.get("slip_state"))
                if near(st["slip_l"], (12, 2)):
                    break
            time.sleep(0.03)
        check(states == {"following"} and tr2.slip["left"].trained and near(st["slip_l"], (12, 2)),
              f"a model with slip_reference in its meta is followed from the start without a capture ({st.get('slip_l')})")
    finally:
        tr2.stop()


def main():
    try:
        for test in (test_calibration_file, test_build30_calibration, test_independent_gaze, test_independent_lids,
                     test_wink_guard, test_close_below_cap, test_fused_and_selftest, test_auto_align, test_quick_calibration,
                     test_predictor, test_tracker, test_slip_follow):
            test()
            print(f"ok  {test.__name__}")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"{len(PASSED)} checks passed")


if __name__ == "__main__":
    main()
