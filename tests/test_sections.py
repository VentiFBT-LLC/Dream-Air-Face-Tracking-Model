"""Calibration sections: each section's steps, the measures on synthetic sections, Recentre and Set wide neutral, a
section run through the recorder with a running LiveTracker (kept and measured when it reaches the end, nothing when
stopped), and the calibration redone after training from the saved section recordings.

Ported from Facet's tests (tests/AppTests/EyeSectionsTests.cs: EyeSectionsMeasure, EyeSectionsLidLevels,
EyeSectionsRedo, EyeSectionsScript, EyeSectionsQuickMeasures).

    python tests/test_sections.py
"""
import copy
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from facet_eye.data import eye_direction  # noqa: E402
from eyetrack import overlay, protocol as P, recalibrate as R, recorder, recordings, sections as S  # noqa: E402
from eyetrack.autocal import AutoAlign  # noqa: E402
from eyetrack.calibration import EyeCalibration  # noqa: E402
from eyetrack.config import DEFAULTS  # noqa: E402
from eyetrack.live import CLOSE_BELOW_MAX, LiveTracker, PostProcessor  # noqa: E402

NAN = float("nan")
TMP = Path(tempfile.mkdtemp(prefix="test_sections_"))
PASSED = []
RC = DEFAULTS["recorder"]


def check(ok, what):
    assert ok, what
    PASSED.append(what)
    print("  ok  " + what)


def near(a, b, tol=1e-6):
    return abs(a - b) < tol


def SR(open, squint=0.0, wide=0.0, yaw=0.0, pitch=0.0):
    return {"yaw": yaw, "pitch": pitch, "logvar": -5.0, "open": open, "squint": squint, "wide": wide,
            "brow_up": 0.0, "brow_down": 0.0, "pupil": None}


def synth(steps, at, t0=100.0):
    """A section's samples at 60 Hz from per-step functions (step index, time into the step -> left, right); the intro
    left out, as the section leaves it out."""
    out, t = [], t0
    for k, st in enumerate(steps):
        if st.phase == "intro":
            continue
        u = 0.0
        while u < st.duration:
            left, right = at(k, u)
            out.append(S.Sample(t + u, k, st.phase, u < st.settle, left, right))
            u += 1 / 60.0
        t += st.duration
    return out


# ----------------------------------------------------------------------------------------------- the steps
def test_steps():
    lids = S.section_steps(S.LIDS, RC)
    check(lids[0].phase == "intro" and not lids[0].record and lids[0].duration == S.INTRO_S
          and [s.phase for s in lids[1:4]] == ["open_relaxed", "closed", "half_closed"] and lids[-1].phase == "done"
          and lids[2].openness_l == 0 and lids[3].openness_r == 0.5 and lids[3].lid_guide,
          "Eyes open and closed: a timed intro (no button to press), then relaxed, gently closed and half-closed holds "
          "labelled as the recording's (1, 0, 0.5), the half-closed one with the eyelid picture")
    winks = S.section_steps(S.WINKS, RC)
    wl = [s for s in winks if s.phase == "wink_left"]
    check(len(wl) == 2 and sum(s.phase == "wink_right" for s in winks) == 2
          and all(s.openness_l == 0 and s.openness_r == 1 and s.duration == 6 for s in wl),
          "Winks: left, right, left, right, each 3 s held, labelled as the recording's")
    blink = S.section_steps(S.BLINK, RC)
    check(blink[1].phase == "blink_natural" and blink[1].duration >= 11 and sum(s.phase == "slow_blink" for s in blink) == 2,
          "Blinks: about 8 s of normal blinking and two slow blinks")
    lv = S.section_steps(S.LID_LEVELS, RC)
    holds = [s for s in lv if s.kind == "eyelid"]
    h75 = next(s for s in holds if s.phase == "lid_75")
    h25 = next(s for s in holds if s.phase == "lid_25")
    check([s.id for s in S.SECTIONS][:2] == [S.LIDS, S.LID_LEVELS] and S.SECTIONS[1].name == "In-between eyelids"
          and [s.openness_l for s in holds] == [1, 0.75, 0.5, 0.25, 0, 0.25, 0.5, 0.75]
          and all(s.openness_r == s.openness_l for s in holds)
          and all(s.lid_guide for s in holds if 0 < s.openness_l < 1)
          and sum(s.phase == "slow_blink" and s.lid_guide for s in lv) == 1,
          f"In-between eyelids, second in the list: open, three-quarters, half, a quarter, closed and back up, each "
          f"in-between hold with the eyelid picture, then a guided slow blink ({P.total_seconds(lv):.0f} s)")
    check(h75.labels_at(4)["gaze_valid_l"] == 1 and h25.labels_at(4)["gaze_valid_l"] == 0 and h25.guide_level(0) == 0.25
          and h75.guide_level(5) == 0.75 and holds[0].guide_level(4) is None and "three-quarters open" in h75.text,
          "a three-quarters hold keeps its gaze, a quarter hold has none; the picture shows the hold's level from the start")
    sq = S.section_steps(S.SQUINT_WIDE, RC)
    targets = [(s.phase, s.target) for s in sq if s.phase in ("squint", "wide")]
    sw = P.squint_wide_targets(RC)
    check(len(targets) == 10 and all((ph, t) in targets for ph in ("squint", "wide") for t in sw)
          and (25.0, 0.0) in sw and (0.0, 20.0) in sw
          and all(s.openness_l == 0.6 and s.openness_r == 0.6 and s.gaze_valid_l == 0 and s.gaze_valid_r == 0
                  and s.squint == 1 for s in sq if s.phase == "squint"),
          "Squint and wide: once at the centre and at each edge of the grid (25 deg across, 20 deg up and down); a squint "
          "is 0.6 open with no gaze")
    check([s.id for s in S.SECTIONS] == ["lids", "lid_levels", "winks", "blink", "squint_wide", "gaze"]
          and [s.id for s in S.QUICK_MEASURES] == ["recentre", "neutral"]
          and S.SECTIONS[0].seconds == round(P.total_seconds(lids)) and S.QUICK_MEASURES[0].seconds == 2,
          "SECTIONS lists the five recorded sections and the quick calibration, QUICK_MEASURES Recentre and neutral, "
          "with how long each takes")


# ----------------------------------------------------------------------------------------------- measuring
def test_measure():
    lid_steps = S.section_steps(S.LIDS, RC)

    def lv(ph, e):
        return {"open_relaxed": (0.93, 0.97), "closed": (0.06, 0.02), "half_closed": (0.41, 0.55)}.get(ph, (0.9, 0.9))[e]
    lids = synth(lid_steps, lambda k, u: (SR(lv(lid_steps[k].phase, 0)), SR(lv(lid_steps[k].phase, 1))))
    cal = EyeCalibration()
    ok, text = S.measure_lids(lids, cal)
    check(ok and near(cal.eyes[0].open_ref, 0.93) and near(cal.eyes[0].closed_ref, 0.06) and near(cal.eyes[0].half_ref, 0.41)
          and near(cal.eyes[1].half_ref, 0.55) and near(cal.eyes[1].map(0.55), 0.5),
          "per eye the relaxed, closed and half-closed readings: " + text)
    flat = synth(lid_steps, lambda k, u: (SR(0.6), SR(lv(lid_steps[k].phase, 1))))
    untouched = EyeCalibration()
    ok, text = S.measure_lids(flat, untouched)
    check(not ok and untouched.eyes[1].open_ref == 1.0 and "left eye read nearly the same" in text,
          f"an eye that reads the same open and closed: nothing changes ({text})")
    ok, text = S.measure_lids(lids[:30], EyeCalibration())
    check(not ok and text.startswith("Not enough"), "too few frames: nothing changes")

    # winks: the user's pattern (the open eye dips to 0.35 just after the other shuts)
    wsteps = S.section_steps(S.WINKS, RC)

    def wink_at(k, u):
        ph = wsteps[k].phase
        if ph not in ("wink_left", "wink_right"):
            return SR(0.98), SR(0.98)
        shut = 0.98 if u < 1.0 else 0.5 if u < 1.017 else 0.02
        d = u - 1.07
        op = 0.98 if d < 0 else 0.35 if d < 0.13 else 0.35 + (0.95 - 0.35) * (d - 0.13) / 0.3 if d < 0.43 else 0.97
        return (SR(shut), SR(op)) if ph == "wink_left" else (SR(op), SR(shut))
    ok, text = S.measure_winks(synth(wsteps, wink_at), cal)
    dip_r, dip_l = cal.eyes[1].wink_dip, cal.eyes[0].wink_dip
    floor_r, floor_l = cal.wink_floor(1, 1.0), cal.wink_floor(0, 1.0)
    check(ok and near(dip_r[4], 0.97 - 0.35 + S.WINK_DIP_MARGIN) and dip_l[4] > 0.6
          and all(b >= a for a, b in zip(dip_r, dip_r[1:])) and floor_r < cal.eyes[1].map(0.35)
          and near(cal.wink_other_open, min(cal.eyes[0].map(0.98), cal.eyes[1].map(0.98))),
          f"each eye's dip while the other winks (never falling with closure), so 0.35 counts as open (floor "
          f"{floor_r:.2f} right, {floor_l:.2f} left): {text}")
    both = synth(wsteps, lambda k, u: (SR(0.02), SR(0.02)) if wsteps[k].phase.startswith("wink") and u > 1
                 else (SR(0.98), SR(0.98)))
    ok, text = S.measure_winks(both, EyeCalibration())
    check(not ok and "read closed too" in text, f"both eyes shut during the winks: nothing changes ({text})")

    # blinks: five natural blinks with the left eye 200 ms behind the right (the user's), then two slow blinks
    bsteps = S.section_steps(S.BLINK, RC)
    ramp = P.setting(RC, "ramp_seconds")

    def blink_at(k, u):
        ph = bsteps[k].phase
        if ph == "slow_blink":
            f = max(0.0, min(1.0, (u - 3) / ramp))
            o = 1 - 2 * f if f < 0.5 else 2 * f - 1
            return SR(max(0.04, o)), SR(max(0.04, o))
        if ph != "blink_natural" or u < 3.2:
            return SR(0.98), SR(0.98)
        # the right eye blinks every 1.5 s from 3.5 s; the left has sunk slowly to 0.45 over the 0.3 s before and shuts
        # 0.2 s after the right
        p = (u - 3.5 + 1.5) % 1.5
        if p > 1.2:
            p -= 1.5
        r = 0.98 if p < 0 else 0.6 if p < 0.017 else 0.25 if p < 0.034 else 0.05 if p < 0.25 else 0.98
        left = 0.98 - 0.53 * (p + 0.3) / 0.3 if p < 0 else 0.45 if p < 0.2 else 0.08 if p < 0.26 else 0.98
        return SR(left), SR(r)
    blinks = synth(bsteps, blink_at)
    ok, text = S.measure_blinks(blinks, cal)
    check(ok and 180 < cal.blink_pair_ms < 260 and S.CLOSE_BELOW_MIN <= cal.eyes[0].blink_close_below <= CLOSE_BELOW_MAX
          and abs(cal.blink_other_open - cal.eyes[0].map(0.45)) < 0.01,
          f"the pairing window from the gap between the eyes ({round(cal.blink_pair_ms)} ms), the thresholds per eye, the "
          f"trailing eye's level ({cal.blink_other_open:.2f}): {text}")

    def starts(outs, key):
        return sum(1 for a, b in zip(outs, outs[1:]) if b[key] == 0 and a[key] != 0)

    def play(c):
        post, t, outs = PostProcessor(copy.deepcopy(DEFAULTS["live"])), 100.0, []
        for x in blinks:
            if x.phase == "blink_natural":
                t += 1 / 60.0
                outs.append(post({"left": c.apply(0, x.left), "right": c.apply(1, x.right)}, t, c))
        return outs
    measured, default = play(cal), play(EyeCalibration())
    check(starts(measured, "open_l") == 5 and starts(measured, "open_r") == 5
          and starts(measured, "open_l") == starts(default, "open_l"),
          "with the user's blink timing every blink still shuts both eyes in the live clean-up (5 and 5)")
    first = next(x.t for x in blinks if x.phase == "blink_natural")
    ok, text = S.measure_blinks([x for x in blinks if x.t < first + 5], EyeCalibration())
    check(not ok and text.startswith("Only "), f"fewer than three blinks: nothing changes ({text})")

    # squint and wide
    ssteps = S.section_steps(S.SQUINT_WIDE, RC)

    def sq_at(k, u):
        ph = ssteps[k].phase
        if ph == "squint":
            return SR(0.2, squint=0.85), SR(0.25, squint=0.9)
        if ph == "wide":
            return SR(1, wide=0.7), SR(1, wide=0.75)
        return SR(0.98), SR(0.98)
    ok, text = S.measure_squint_wide(synth(ssteps, sq_at), cal)
    check(ok and near(cal.eyes[0].squint_max, 0.85) and near(cal.eyes[1].squint_open, 0.25) and near(cal.eyes[1].wide_max, 0.75),
          "squint and wide at their most and the openness while squinting, per eye: " + text)
    ok, text = S.measure_squint_wide(synth(ssteps, lambda k, u: (SR(0.98), SR(0.98))), EyeCalibration())
    check(not ok and "barely moved" in text, f"no squint seen: nothing changes ({text})")
    ok, text = S.measure(S.GAZE, [], EyeCalibration())
    check(not ok and text == "No section gaze.", "the quick calibration has no measure of its own here")


def test_lid_levels():
    steps = S.section_steps(S.LID_LEVELS, RC)

    def raw(ph, e):
        return {"open_relaxed": 0.97, "lid_75": 0.88 if e == 0 else 0.96, "half_closed": 0.55, "lid_25": 0.22,
                "closed": 0.03}.get(ph, 0.9)
    smp = synth(steps, lambda k, u: (SR(raw(steps[k].phase, 0)), SR(raw(steps[k].phase, 1))))
    cal = EyeCalibration()
    ok, text = S.measure_lid_levels(smp, cal)
    L, Rt = cal.eyes
    check(ok and near(L.open_ref, 0.97) and near(L.closed_ref, 0.03) and near(L.quarter_ref, 0.22) and near(L.half_ref, 0.55)
          and near(L.three_quarter_ref, 0.88) and math.isnan(Rt.three_quarter_ref) and near(Rt.half_ref, 0.55)
          and near(L.map(0.88), 0.75) and near(L.map(0.22), 0.25) and "right three-quarters open" in text,
          "per eye open, three-quarters, half, a quarter and closed; the right eye's three-quarters (0.96, within 0.05 "
          "of open) is left out and named: " + text)
    flat = synth(steps, lambda k, u: (SR(0.6), SR(raw(steps[k].phase, 1))))
    before = EyeCalibration()
    ok, text = S.measure_lid_levels(flat, before)
    check(not ok and "nearly the same" in text and before.eyes[0].open_ref == 1.0,
          f"open and closed reading the same: nothing changes ({text})")
    lids = S.section_steps(S.LIDS, RC)
    ok, text = S.measure_lids(synth(lids, lambda k, u: (SR(raw(lids[k].phase, 0)), SR(raw(lids[k].phase, 1)))), cal)
    check(ok and math.isnan(cal.eyes[0].quarter_ref) and math.isnan(cal.eyes[0].three_quarter_ref),
          "Eyes open and closed after it: a new open and closed, so the quarter points are cleared")


# ----------------------------------------------------------------------------------------------- quick measures
def test_quick_measures():
    ipd = 63.0
    cal = EyeCalibration()
    cal.eyes[0].A[2] = 1.0
    qm = S.QuickMeasure(S.RECENTRE, cal, ipd, -2.5, 2.0)
    qm.begin(10.0)
    pr = qm.advance(10.0)
    u = 0.0
    while u <= 1.5:
        qm.feed({"left": SR(0.95, yaw=3, pitch=-2), "right": SR(0.95, yaw=-1, pitch=0.5)}, 10 + u)
        u += 1 / 60.0
    target = cal.clone()
    ok, text = qm.apply_to(target)
    tl, tr = eye_direction(0, 0, "left", ipd / 1000, 2.0), eye_direction(0, 0, "right", ipd / 1000, 2.0)
    ly, lp = target.gaze(0, 3, -2)
    ry, rp = target.gaze(1, -1, 0.5)
    check(pr["target"] == (0.0, 0.0) and ok and near(ly, tl[0], 1e-9) and near(lp, tl[1], 1e-9) and near(ry, tr[0], 1e-9)
          and near(rp, tr[1], 1e-9) and tl[0] > 0.8 and tr[0] < -0.8 and target.eyes[0].A[2] == 1.0
          and text.startswith("Recentred: left \u22123.1\u00b0 +2.0\u00b0, right +0.1\u00b0 \u22120.5\u00b0"),
          f"Recentre: the centre dot; each eye's calibrated gaze moved onto the dot's direction from that eye "
          f"({tl[0]:.1f} and {tr[0]:.1f} deg at {ipd} mm, 2 m), on top of the affine: {text}")
    few = S.QuickMeasure(S.RECENTRE, EyeCalibration(), ipd, -2.5, 2.0)
    few.begin(10.0)
    u = 0.0
    while u <= 1.5:
        few.feed({"left": SR(0.95, yaw=3), "right": SR(0.95) if u < 0.8 else SR(0.1)}, 10 + u)
        u += 1 / 60.0
    untouched = EyeCalibration()
    ok, text = few.apply_to(untouched)
    check(not ok and untouched.eyes[1].offset_yaw == 0 and "right eye" in text and "20 needed" in text,
          f"too few usable frames: refused, nothing changed ({text})")
    nq = S.QuickMeasure(S.NEUTRAL, EyeCalibration(), ipd, -2.5, 2.0)
    nq.begin(20.0)
    np_ = nq.advance(20.0)
    u = 0.0
    while u <= 1.5:
        nq.feed({"left": SR(0.97, squint=0.03, wide=0.12), "right": SR(0.96, squint=0.02, wide=0.09)}, 20 + u)
        u += 1 / 60.0
    nc = EyeCalibration()
    nc.eyes[0].wide_max = 0.82
    ok, text = nq.apply_to(nc)
    check(np_["target"] is None and np_["text"].startswith("Relax your eyes") and ok and near(nc.eyes[0].wide_neutral, 0.12)
          and near(nc.eyes[1].squint_neutral, 0.02) and nc.apply(0, SR(0.97, wide=0.12))["wide"] == 0
          and near(nc.apply(0, SR(0.97, wide=0.47))["wide"], 0.5) and near(nc.apply(1, SR(0.97, wide=0.545))["wide"], 0.5)
          and text == "Neutral set: wide L 0.12 R 0.09, squint L 0.03 R 0.02 (open L 0.97 R 0.96).",
          "Set wide neutral: text only; resting wide sends 0, and (raw - neutral) / (most - neutral) above it: " + text)
    wide = S.QuickMeasure(S.NEUTRAL, EyeCalibration(), ipd, -2.5, 2.0)
    wide.begin(0.0)
    for i in range(61):
        wide.feed({"left": SR(1.0, wide=0.8), "right": SR(1.0, wide=0.1)}, 0.5 + i / 60.0)
    ok, text = wide.apply_to(nc)
    check(not ok and "nearly as wide" in text and near(nc.eyes[0].wide_neutral, 0.12),
          f"eyes reading nearly as wide as their most: refused ({text})")


# ----------------------------------------------------------------------------------------------- after training
def grey_jpeg(level):
    return cv2.imencode(".jpg", np.full((8, 8), int(round(level * 255)), np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 100])[1].tobytes()


def write_section_recording(folder, section_id, aborted, steps, open_of):
    """A section's saved recording as the recorder keeps it: labels.csv, left.bin, right.bin, meta.json; each eye's image
    grey at its openness."""
    folder.mkdir(parents=True)
    cache, lines, fid, t = {}, ["frame_id,eye,byte_offset,byte_len,t_session,step_index,kind,phase,settle"], 0, 0.0
    with open(folder / "left.bin", "wb") as lf, open(folder / "right.bin", "wb") as rf:
        for k, st in enumerate(steps):
            if not st.record:
                continue
            u = 0.0
            while u < st.duration:
                for e, f in ((0, lf), (1, rf)):
                    v = round(open_of(st.phase, e), 2)
                    jpg = cache.setdefault(v, grey_jpeg(v))
                    lines.append(f"{fid},{('left', 'right')[e]},{f.tell()},{len(jpg)},{t + u + e * 0.005:.4f},{k},"
                                 f"{st.kind},{st.phase},{1 if u < st.settle else 0}")
                    f.write(jpg)
                    fid += 1
                u += 1 / 60.0
            t += st.duration
    (folder / "labels.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (folder / "meta.json").write_text(json.dumps({"section": section_id, "aborted": aborted, "topup": True,
                                                  "started": "2026-12-13T10:00:00", "ended": "2026-12-13T10:01:10"}),
                                      encoding="utf-8")


class GreyModel:
    """The stand-in model: openness is the image's brightness; wide and squint a constant."""

    def __init__(self, models_dir, log=print, threads=1):
        self.ready, self.last_error = True, None

    def predict(self, grays):
        return {e: SR(float(g.mean()) / 255, squint=0.12, wide=0.08) for e, g in grays.items() if g is not None}


def test_recalibrate():
    sessions, models = TMP / "redo" / "sessions", TMP / "redo" / "models"
    steps = S.section_steps(S.LID_LEVELS, RC)

    def new(ph, e):   # what the new model reads: left and right a little apart
        return {"open_relaxed": 0.97, "lid_75": 0.8, "half_closed": 0.55, "lid_25": 0.25, "closed": 0.03}.get(ph, 0.9) - e * 0.02
    write_section_recording(sessions / "2026-12-13_10-00-00", S.LID_LEVELS, False, steps, new)
    write_section_recording(sessions / "2026-12-13_10-05-00", S.LID_LEVELS, True, steps, lambda ph, e: 0.5)  # stopped
    cal = EyeCalibration()   # measured on the old model
    for e in cal.eyes:
        e.open_ref, e.closed_ref, e.half_ref, e.wide_neutral, e.squint_neutral = 0.6, 0.2, 0.4, 0.3, 0.3
    cal.eyes[0].offset_yaw = 1.5
    cal.mark_done(S.LID_LEVELS, datetime(2026, 12, 13, 10, 0, 0))
    cal.mark_done(S.NEUTRAL, datetime(2026, 12, 13, 9, 0, 0))
    cal.mark_done(S.WINKS, datetime(2026, 12, 13, 9, 30, 0))   # its recording is gone
    cal.save(models / "calibration.json")
    real = R.Predictor
    R.Predictor = GreyModel
    try:
        changed, text = R.recalibrate(models, sessions, log=lambda s: None)
        empty = TMP / "redo" / "empty"
        EyeCalibration().save(empty / "calibration.json")
        nothing = R.recalibrate(empty, sessions, log=lambda s: None)
    finally:
        R.Predictor = real
    back = EyeCalibration.load(models / "calibration.json")
    L, Rt = back.eyes

    def n3(a, b):
        return abs(a - b) < 0.006
    check(changed and n3(L.open_ref, 0.97) and n3(L.three_quarter_ref, 0.8) and n3(L.half_ref, 0.55)
          and n3(L.quarter_ref, 0.25) and n3(L.closed_ref, 0.03) and n3(Rt.open_ref, 0.95) and n3(Rt.closed_ref, 0.01)
          and n3(L.wide_neutral, 0.08) and n3(Rt.squint_neutral, 0.12) and L.offset_yaw == 1.5
          and back.sections == cal.sections
          and text.startswith("Calibration redone for the new model from your saved sections: Set wide neutral, "
                              "In-between eyelids.") and "Winks (its frames weren't kept)" in text,
          "after training, In-between eyelids is measured again on the new model from its newest complete recording "
          "(the newer stopped one is left out), the neutral from its relaxed hold, the gaze left as it was; a section "
          "with no saved frames is named: " + text)
    check(nothing == (False, ""), "no section ever done: nothing to redo, nothing said")


# ----------------------------------------------------------------------------------------------- a section in the headset
def export_model(out_dir):
    import torch
    from facet_eye.data import DEFAULT_CROP
    from facet_eye.export import export
    from facet_eye.model import EyeNet
    torch.manual_seed(1)
    net = EyeNet(size=48, width=8, depth=1, pupil=True)
    return export(net, out_dir, {"size": 48, "width": 8, "depth": 1, "pupil": True}, DEFAULT_CROP, (400, 400),
                  {"gaze_err_deg": 2.0}, {})


class PhaseModel:
    """A stand-in for the tracker's model: reads what the step being recorded asks for (eyes open, closed, half-closed);
    the real one stays for everything else."""
    OPEN = {"open_relaxed": (0.93, 0.97), "closed": (0.06, 0.02), "half_closed": (0.41, 0.55)}

    def __init__(self, real):
        self.real = real
        self.phase = None

    def __getattr__(self, name):
        return getattr(self.real, name)

    def predict(self, grays, offsets=None):
        o = self.OPEN.get(self.phase, (0.95, 0.95))
        g = {"left": (6.0, -3.0), "right": (2.0, -3.0)}
        return {e: SR(o[i], squint=0.1, wide=0.05, yaw=g[e][0], pitch=g[e][1])
                for i, e in enumerate(("left", "right")) if grays.get(e) is not None}


def free_port(kind=socket.SOCK_STREAM):
    s = socket.socket(socket.AF_INET, kind)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def wait_calls(calls, n, timeout=10.0):
    end = time.time() + timeout
    while time.time() < end and len(calls) < n:
        time.sleep(0.05)


def test_in_headset():
    import threading
    from eyetrack.fake_stream import FakeStreamServer
    from eyetrack.mjpeg import open_eye_readers
    models, sessions = TMP / "live" / "models", TMP / "live" / "sessions"
    export_model(models)
    saved = EyeCalibration()
    saved.centre_yaw, saved.centre_pitch = 1.0, -2.0
    saved.save(models / "calibration.json")
    rx = [socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(2)]
    for s in rx:
        s.bind(("127.0.0.1", 0))
    port = free_port()
    cfg = copy.deepcopy(DEFAULTS)
    cfg["stream"]["left_url"] = f"http://127.0.0.1:{port}/left.mjpg"
    cfg["stream"]["right_url"] = f"http://127.0.0.1:{port}/right.mjpg"
    cfg["recorder"].update(data_dir=str(sessions), voice=False)
    cfg["model"]["models_dir"] = str(models)
    cfg["live"].update(osc_port=rx[0].getsockname()[1], module_port=rx[1].getsockname()[1], osc_extra_port=0)
    recorder.beep = lambda *a, **k: None
    recordings.REMOVE_FOLDER = shutil.rmtree
    # shorter holds and intro, so the test is quick (the hold still gives each eye well over MIN_HELD frames)
    S.INTRO_S, S.SETTLE_S, S.HOLD_S = 0.5, 1.0, 1.5
    stop = threading.Event()
    stop_at = [None]
    real_run = recorder.run_session

    def run_session(*a, on_step=None, **kw):   # the stand-in model follows the step being recorded
        def both(i, step, t, settle):
            model.phase = step.phase
            if i == stop_at[0]:
                stop.set()
            on_step(i, step, t, settle)
        return real_run(*a, on_step=both, **kw)
    recorder.run_session = run_session
    server = FakeStreamServer(port, fps=120).start()
    readers = open_eye_readers(cfg)
    calls = []
    tr = LiveTracker(cfg, readers, log=lambda s: None)
    model = PhaseModel(tr.predictor)
    tr.predictor = model
    tr.add_listener(lambda raw, t: calls.append(t))
    tr.start()
    logs = []

    def factory(geo):
        return overlay.NullDisplay()
    try:
        wait_calls(calls, 20)
        aligned_before = tr.snapshot()[0].get("align_phase")
        ok, text = S.run_section(S.LIDS, cfg, tr, readers, factory, models, stop_event=stop, log=logs.append)
        back = EyeCalibration.load(models / "calibration.json")
        kept = [p for p in sessions.iterdir() if p.is_dir()]
        meta = json.loads((kept[0] / "meta.json").read_text(encoding="utf-8")) if len(kept) == 1 else {}
        info = recordings.list_recordings(sessions)
        check(ok and near(back.eyes[0].open_ref, 0.93) and near(back.eyes[1].closed_ref, 0.02)
              and near(back.eyes[1].half_ref, 0.55) and back.done(S.LIDS) is not None and back.centre_yaw == 1.0
              and near(tr.calibration.eyes[0].open_ref, 0.93) and tr.calibration.done(S.LIDS) is not None
              and text.startswith("Eyes open and closed saved (") and "Kept for training:" in text and logs[-1] == text,
              "a section that reaches its end: measured from the tracker's raw output per step, saved to "
              "calibration.json (marked done, the rest kept) and applied to the tracker: " + text)
        check(len(kept) == 1 and meta.get("section") == S.LIDS and meta.get("topup") is True and recordings.complete(kept[0])
              and info[0].what == "Eyes open and closed" and meta.get("note") == "calibration section: Eyes open and closed",
              f"its frames are kept as a complete recording for training, meta.json section 'lids' ({info[0].details})")

        before = (models / "calibration.json").read_bytes()
        cal_before = tr.calibration
        stop_at[0] = 2
        ok, text = S.run_section(S.WINKS, cfg, tr, readers, factory, models, stop_event=stop, log=logs.append)
        stop_at[0] = None
        stop.clear()
        check(not ok and text == "Winks stopped, so the calibration is unchanged." and (models / "calibration.json").read_bytes() == before
              and tr.calibration is cal_before and [p for p in sessions.iterdir() if p.is_dir()] == kept,
              "a section stopped part way: the calibration is unchanged and its frames are not kept")

        # after training: the newest model measured over the kept section (the tiny model here reads every frame alike)
        changed, summary = R.recalibrate(models, sessions, log=lambda s: None)
        check(not changed and summary.startswith("Not redone, run again to update: Eyes open and closed (")
              and (models / "calibration.json").read_bytes() == before,
              "a section that no longer measures on the new model keeps its values and is named: " + summary)

        # Recentre and Set wide neutral, applied live
        model.phase = None
        n = len(calls)
        ok_r, text_r = S.run_quick_measure(S.RECENTRE, cfg, tr, readers, factory, models, log=logs.append)
        wait_calls(calls, len(calls) + 10)
        aligned_after = tr.snapshot()[0].get("align_phase")
        ok_n, text_n = S.run_quick_measure(S.NEUTRAL, cfg, tr, readers, factory, models, log=logs.append)
        c = tr.calibration
        ipd = cfg["model"]["ipd_mm"] / 1000
        tl = eye_direction(0, 0, "left", ipd, cfg["recorder"]["overlay_distance_m"])
        tr_ = eye_direction(0, 0, "right", ipd, cfg["recorder"]["overlay_distance_m"])
        gl, gr = c.gaze(0, 6.0, -3.0), c.gaze(1, 2.0, -3.0)
        back = EyeCalibration.load(models / "calibration.json")
        check(ok_r and ok_n and len(calls) > n + 60 and near(gl[0], tl[0], 1e-6) and near(gr[0], tr_[0], 1e-6)
              and near(gl[1], tl[1], 1e-6) and near(c.eyes[0].wide_neutral, 0.05) and near(c.eyes[1].squint_neutral, 0.1)
              and back.done(S.RECENTRE) is not None and back.done(S.NEUTRAL) is not None
              and near(back.eyes[0].open_ref, 0.93) and near(back.eyes[0].offset_yaw, c.eyes[0].offset_yaw),
              f"Recentre and Set wide neutral through the running tracker: its gaze moves onto the dot ({gl[0]:.2f} / "
              f"{gr[0]:.2f} deg), the resting wide and squint send 0; saved, the section's values kept ({text_r} {text_n})")
        check(aligned_before == AutoAlign.REALIGN and aligned_after == AutoAlign.LEARNING,
              "a Recentre counts as aligned by hand: keep gaze aligned learns the centre again")
        stop.set()
        ok, text = S.run_quick_measure(S.NEUTRAL, cfg, tr, readers, factory, models, stop_event=stop, log=logs.append)
        stop.clear()
        check(not ok and text == "Set wide neutral stopped. Nothing changed.", "a quick measure stopped: nothing changes")
    finally:
        recorder.run_session = real_run
        tr.stop()
        for r in readers:
            r.stop()
        server.stop()
        for s in rx:
            s.close()


def test_no_torch():
    code = ("import sys; sys.path.insert(0, r'%s'); import eyetrack.sections, eyetrack.recalibrate; "
            "sys.exit(1 if 'torch' in sys.modules else 0)" % ROOT)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="-1"))
    check(r.returncode == 0, "the sections and the recalibration import no torch (the app's .exe has none) "
          + r.stderr.strip()[-300:])


def main():
    try:
        for test in (test_steps, test_measure, test_lid_levels, test_quick_measures, test_recalibrate, test_no_torch,
                     test_in_headset):
            test()
            print(f"ok  {test.__name__}")
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"{len(PASSED)} checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
