"""Calibration sections: short focused steps in the headset that each measure one thing from the model's raw output and
save it to calibration.json (eyes open and closed, the eyelids in between, winks, blinks, squint and wide), and the two
one-shot measures (recentre the gaze, set the wide and squint neutral).

Ported from Facet's eye tracking (app/Eye/EyeSections.cs: EyeSections, EyeSection, EyeQuickMeasure; and
app/Backend/EyeTrainer.cs StartSection, QuickMeasure).

A section runs as a recording that is always kept (meta.json "section" and "topup"), so the next training learns from
what the user practised, and its frames can be measured again on a new model (eyetrack/recalibrate.py). While it runs,
the live tracker's raw output is collected per step and measured at the end; only a section that reaches its end
changes the calibration (a stopped one is removed by the recorder, and nothing changes).

Facet opens each section on a pause that waits for a controller button (A or volume up). The standalone has no button,
so a section starts after a timed intro (INTRO_S, the recorder's intro), long enough to put the headset on. The quick
measures have no pause in Facet either.

Every value is measured into calibration.json as saved (not the tracker's calibration in memory, which the auto
eyelids keep adjusting), then saved and given to the tracker.
"""
import json
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from facet_eye.data import eye_direction

from . import protocol as P
from . import recorder
from .calibration import (EyeCalibration, SECTION_BLINK, SECTION_GAZE, SECTION_LID_LEVELS, SECTION_LIDS,
                          SECTION_NEUTRAL, SECTION_RECENTRE, SECTION_SQUINT_WIDE, SECTION_WINKS, WINK_DIP_AT, median)
from .config import DEFAULTS
from .live import CLOSE_BELOW_MAX, QuickCalibration
from .overlay import Renderer, Voice

NAN = float("nan")
EYE_NAME = ("left", "right")

LIDS, LID_LEVELS, WINKS, BLINK, SQUINT_WIDE = SECTION_LIDS, SECTION_LID_LEVELS, SECTION_WINKS, SECTION_BLINK, SECTION_SQUINT_WIDE
GAZE, RECENTRE, NEUTRAL = SECTION_GAZE, SECTION_RECENTRE, SECTION_NEUTRAL
# the sections that run as a recording, in the order they are best done (the eyelid curve first: the others measure
# through it)
RECORDED = (LIDS, LID_LEVELS, WINKS, BLINK, SQUINT_WIDE)

NAMES = {LIDS: "Eyes open and closed", LID_LEVELS: "In-between eyelids", WINKS: "Winks", BLINK: "Blinks",
         SQUINT_WIDE: "Squint and wide", GAZE: "Looking around", RECENTRE: "Recentre gaze", NEUTRAL: "Set wide neutral"}
WHAT = {
    LIDS: "Eyes relaxed, gently closed and half-closed: how open each eye reads.",
    LID_LEVELS: "Lower your eyelids to three-quarters, half and a quarter open with a picture to match, then a guided "
                "slow blink, so lids in between show as they are.",
    WINKS: "Each eye winks twice, so a wink no longer closes the other eye.",
    BLINK: "Normal and slow blinks, so blinks are timed to you.",
    SQUINT_WIDE: "Squint, then widen, looking at the centre and each edge, so a squint stops closing the eyes and wide "
                 "works looking far out.",
    GAZE: "Five dots and a close: the quick calibration.",
    RECENTRE: "Look at one dot for a moment; straight ahead is reset.",
    NEUTRAL: "Relax your eyes for a moment; that reads as no wide and no squint.",
}

# the steps' timing: the intro (Facet's pause, timed here), each hold's time to get ready and its recorded time
INTRO_S = P.INTRO_S
SETTLE_S = 3.0
HOLD_S = 3.0

NO_MODEL = "No trained model yet. Record a session and train first."


@dataclass(frozen=True)
class SectionInfo:
    id: str
    name: str
    what: str        # what it does, one or two sentences
    seconds: float   # about how long it takes


def section_steps(section_id, rc):
    """A section's steps: an intro, the holds, a short "done". rc is the config's recorder section."""
    s, d = SETTLE_S, HOLD_S
    name = NAMES.get(section_id, section_id)
    steps = []

    def intro(text, say):
        steps.append(P.pause("intro", text, say, seconds=INTRO_S))

    def open_relaxed():
        return P.eyelid_hold(s, d, "open_relaxed", "Eyes relaxed and open. Look at the dot.", 1.0, 1.0, beep=False)

    def closed():
        return P.eyelid_hold(s, d, "closed", "Gently CLOSE BOTH eyes. Open them at the beep.", 0.0, 0.0)

    if section_id == LIDS:
        intro(name + ".\nLook at the dot. When your eyes are closed, listen for the beeps.",
              "Eyes open and closed. Look at the dot, and listen for the beeps.")
        steps += [open_relaxed(), closed(), P.lid_hold(s, d, 0.5)]
    elif section_id == LID_LEVELS:
        intro(name + ".\nMatch your eyelids to the picture beside the text and keep looking at the dot. Hold until the beep.",
              "In-between eyelids. Match your eyelids to the picture, keep looking at the dot, and hold until the beep.")
        steps.append(open_relaxed())
        steps += [P.lid_hold(s, d, lv) for lv in (0.75, 0.5, 0.25)]
        steps.append(closed())
        steps += [P.lid_hold(s, d, lv) for lv in (0.25, 0.5, 0.75)]
        steps.append(P.slow_blink(s, P.setting(rc, "ramp_seconds")))
    elif section_id == WINKS:
        intro(name + ".\nClose one eye at a time and keep the other relaxed and open. Listen for the beeps.",
              "Winks. Close one eye at a time, keep the other relaxed. Listen for the beeps.")
        for _ in range(2):
            steps.append(P.eyelid_hold(s, d, "wink_left", "Close your LEFT eye only. Open it at the beep.", 0.0, 1.0))
            steps.append(P.eyelid_hold(s, d, "wink_right", "Close your RIGHT eye only. Open it at the beep.", 1.0, 0.0))
    elif section_id == BLINK:
        intro(name + ".\nFirst blink normally, then two slow blinks.", "Blinks. First blink normally, then two slow blinks.")
        steps.append(P.blink_natural(s, 8.0))
        steps += [P.slow_blink(s, P.setting(rc, "ramp_seconds")) for _ in range(2)]
    elif section_id == SQUINT_WIDE:
        intro(name + ".\nAt each dot, squint as hard as you can, then widen your eyes as far as you can. Keep looking at "
              "the dot. Listen for the beeps.",
              "Squint and wide. At each dot, squint as hard as you can, then widen your eyes as far as you can.")
        for tgt in P.squint_wide_targets(rc):
            steps.append(P.squint_hold(s, d, tgt))
            steps.append(P.wide_hold(s, d, tgt))
    else:
        raise ValueError("No section " + str(section_id))
    steps.append(P.message("done", 2.0, "Done.", "Done."))
    return steps


def _info(section_id):
    rc = DEFAULTS["recorder"]
    if section_id in RECORDED:
        seconds = P.total_seconds(section_steps(section_id, rc))
    elif section_id == GAZE:
        seconds = QuickCalibration(rc["grid_yaw_deg"], rc["grid_pitch_deg"], 64.0, rc["overlay_distance_m"]).total_s
    else:
        seconds = QuickMeasure.TOTAL_S
    return SectionInfo(section_id, NAMES[section_id], WHAT[section_id], round(seconds))


# ------------------------------------------------------------------------------------------------ measuring
@dataclass
class Sample:
    """One prediction's raw model output during a section, with the step it fell in. left/right: Predictor.predict's
    per-eye dict, None when that eye was not seen."""
    t: float
    step: int
    phase: str
    settle: bool
    left: Optional[dict]
    right: Optional[dict]

    def eye(self, e):
        return self.left if e == 0 else self.right


def _clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def _f2(v):
    return f"{v:.2f}"


def percentile(values, q):
    """numpy.percentile (linear) of the values; NaN when there are none."""
    a = list(values)
    return float(np.percentile(a, q)) if a else NAN


def _held(s, phase, e, key):
    return [x.eye(e)[key] for x in s if x.phase == phase and not x.settle and x.eye(e) is not None]


# Frames an eye needs in each hold (about a second at 60 Hz).
MIN_HELD = 40


def measure(section_id, samples, cal):
    """Measures a section from its samples into cal (changed only when it succeeds): (ok, summary)."""
    fn = {LIDS: measure_lids, LID_LEVELS: measure_lid_levels, WINKS: measure_winks, BLINK: measure_blinks,
          SQUINT_WIDE: measure_squint_wide}.get(section_id)
    if fn is None:
        return False, f"No section {section_id}."
    return fn(samples, cal)


def _open_closed(s, e):
    """(open, closed medians, None) or (None, None, why)."""
    o, c = _held(s, "open_relaxed", e, "open"), _held(s, "closed", e, "open")
    if len(o) < MIN_HELD or len(c) < MIN_HELD:
        return None, None, (f"Not enough of the {EYE_NAME[e]} eye was seen with the eyes "
                            f"{'open' if len(o) < MIN_HELD else 'closed'}, so nothing changed. "
                            "Are both eye images arriving?")
    mo, mc = median(o), median(c)
    if mo - mc < 0.3:
        return None, None, (f"The {EYE_NAME[e]} eye read nearly the same open ({_f2(mo)}) and closed ({_f2(mc)}), so "
                            "nothing changed. Try again, closing the eyes fully.")
    return mo, mc, None


def measure_lids(s, cal):
    """Eyes open and closed: per eye the median raw openness relaxed open, gently closed and half-closed. Open and closed
    have to be at least 0.3 apart; half-closed counts only between them (else the curve stays a straight line)."""
    refs, parts = [], []
    for e in range(2):
        mo, mc, why = _open_closed(s, e)
        if why:
            return False, why
        h = _held(s, "half_closed", e, "open")
        mh = median(h) if len(h) >= MIN_HELD else NAN
        if not (mc + 0.05 < mh < mo - 0.05):
            mh = NAN
        refs.append((mo, mc, mh))
        parts.append(f"{EYE_NAME[e]} open {_f2(mo)}" + ("" if math.isnan(mh) else f", half {_f2(mh)}") + f", closed {_f2(mc)}")
    # a new open and closed: the in-between points measured against the old ones no longer fit (In-between eyelids sets
    # them again)
    for d, (mo, mc, mh) in zip(cal.eyes, refs):
        d.open_ref, d.closed_ref, d.half_ref = mo, mc, mh
        d.quarter_ref = d.three_quarter_ref = NAN
    text = "Eyes open and closed saved (" + "; ".join(parts) + ")."
    if any(math.isnan(r[2]) for r in refs):
        text += " Half-closed did not read between open and closed for every eye, so that eye uses a straight line."
    return True, text


def measure_lid_levels(s, cal):
    """In-between eyelids: per eye the median raw openness relaxed open, three-quarters, half and a quarter open, and
    gently closed. Open and closed have to be 0.3 apart; each in-between level is used only where it reads in order, as
    EyeCal.map uses it (more than 0.05 above the level under it and 0.05 under open). Sets open, closed and the three
    in-between points of each eye's curve."""
    res, parts, skipped = [], [], []
    for e in range(2):
        mo, mc, why = _open_closed(s, e)
        if why:
            return False, why
        pts, last = [NAN, NAN, NAN], mc
        for i in range(3):          # a quarter, half, three-quarters: from closed upwards
            _, phase, words = P.LID_LEVELS[2 - i]
            v = _held(s, phase, e, "open")
            m = median(v) if len(v) >= MIN_HELD else NAN
            if last + 0.05 < m < mo - 0.05:
                pts[i] = last = m
            else:
                skipped.append(f"{EYE_NAME[e]} {words}")

        def p(v):
            return "-" if math.isnan(v) else _f2(v)
        parts.append(f"{EYE_NAME[e]} open {_f2(mo)}, three-quarters {p(pts[2])}, half {p(pts[1])}, a quarter {p(pts[0])}, "
                     f"closed {_f2(mc)}")
        res.append((mo, mc, pts))
    for d, (mo, mc, pts) in zip(cal.eyes, res):
        d.open_ref, d.closed_ref = mo, mc
        d.quarter_ref, d.half_ref, d.three_quarter_ref = pts
    text = "In-between eyelids saved (" + "; ".join(parts) + ")."
    if skipped:
        text += (" Not read in order, so the curve goes straight past: " + ", ".join(skipped)
                 + ". Training on these frames teaches the model the difference.")
    return True, text


# margin added to a measured wink dip; the most a dip may be, as a share of the eye's open-to-closed span
WINK_DIP_MARGIN, WINK_DIP_MAX_SHARE = 0.05, 0.85
# the winking eye counts as shut from this calibrated openness down; a wink needs it shut this long
WINK_SHUT_BELOW, WINK_SHUT_S = 0.3, 0.5


def longest_shut(mapped, below=WINK_SHUT_BELOW, gap=2):
    """The longest run of calibrated openness under below (a held wink), gaps of up to gap frames bridged: (first index,
    index after the last); (-1, -1) when the eye never reads shut."""
    best_a = best_b = -1
    i, n = 0, len(mapped)
    while i < n:
        if mapped[i] >= below:
            i += 1
            continue
        j, last = i + 1, i
        while j < n and j - last <= gap + 1:
            if mapped[j] < below:
                last = j
            j += 1
        if last + 1 - i > best_b - best_a:
            best_a, best_b = i, last + 1
        i = last + 1
    return best_a, best_b


def measure_winks(s, cal):
    """Winks: for each direction, the open eye's raw openness drop under its open reference while the other eye winks, as
    the winking eye's closure grows (the most per closure band, never falling with closure, plus WINK_DIP_MARGIN, capped
    at WINK_DIP_MAX_SHARE of the eye's span so a real blink still closes it), counted over each wink: the winking eye's
    longest shut run in its step, from 0.15 s before it to 0.5 s after it reopens (a blink of both eyes before the wink is
    left out). Also how open the open eye still read when the wink shut the other."""
    frames_all = sorted(s, key=lambda x: x.t)
    dips = [None, None]
    other_open_min = math.inf
    parts = []
    nb = len(WINK_DIP_AT)
    for phase, w in (("wink_left", 0), ("wink_right", 1)):
        o = 1 - w
        cw, co = cal.eyes[w], cal.eyes[o]
        mx, has = [0.0] * nb, [False] * nb
        lowest = math.inf
        events = both_shut = 0
        for step in dict.fromkeys(x.step for x in frames_all if x.phase == phase):
            end = max(x.t for x in frames_all if x.step == step)
            frames = [x for x in frames_all if (x.step == step or end < x.t <= end + 0.5)
                      and x.left is not None and x.right is not None]
            a, b = longest_shut([cw.map(f.eye(w)["open"]) for f in frames])
            if a < 0 or frames[b - 1].t - frames[a].t < WINK_SHUT_S:
                continue
            if median([co.map(f.eye(o)["open"]) for f in frames[a:b]]) < 0.5:
                both_shut += 1
                continue
            events += 1
            other_open_min = min(other_open_min, co.map(frames[a].eye(o)["open"]))
            # the wink: from just before the eye shut to half a second after it opened again (not a blink before it)
            lo, hi = frames[a].t - 0.15, frames[b - 1].t + 0.5
            for f in frames:
                if not lo <= f.t <= hi:
                    continue
                c = _clip(1 - cw.map(f.eye(w)["open"]), 0.0, 1.0)
                if c < 0.1:
                    continue
                k = min(nb - 1, max(0, int(round(c / 0.2)) - 1))
                dip = max(0.0, co.open_ref - f.eye(o)["open"])
                if not has[k] or dip > mx[k]:
                    mx[k], has[k] = dip, True
                lowest = min(lowest, f.eye(o)["open"])
        w_name, o_name = EYE_NAME[w], EYE_NAME[o]
        if events == 0:
            if both_shut:
                return False, (f"During the {w_name} winks the {o_name} eye read closed too, so nothing changed. Keep the "
                               "other eye relaxed and open.")
            return False, (f"The {w_name} eye was not seen closed during its winks, so nothing changed. Is the headset "
                           "on, and are both eye images arriving?")
        cap = WINK_DIP_MAX_SHARE * max(0.0, co.open_ref - co.closed_ref)
        dip5 = []
        for i in range(nb):
            prev = dip5[i - 1] if i > 0 else 0.0
            v = min(mx[i] + WINK_DIP_MARGIN, cap) if has[i] else prev
            dip5.append(max(v, prev))
        dips[o] = dip5
        parts.append(f"{w_name} wink: the {o_name} eye read {_f2(lowest)} at its lowest, counts as open down to "
                     f"{_f2(co.open_ref - dip5[-1])}")
    cal.eyes[0].wink_dip, cal.eyes[1].wink_dip = dips
    if not math.isinf(other_open_min):
        cal.wink_other_open = other_open_min
    return True, "Winks saved (" + "; ".join(parts) + ")."


# the blink latch's defaults (live.py's LidFilter): under 0.35, or a fall of 0.3 within 120 ms to under 0.6
CLOSE_BELOW_DEFAULT, DROP_DEFAULT, DROP_WINDOW_S = 0.35, 0.3, 0.12
# the lowest close_below the Blinks section sets (its highest is live.py's CLOSE_BELOW_MAX)
CLOSE_BELOW_MIN = 0.2
# a blink: either eye under 0.5 for at most this long
BLINK_MAX_S = 0.8
MIN_BLINKS = 3


def measure_blinks(s, cal):
    """Blinks: the natural blinks (either eye under 0.5 calibrated, at most 0.8 s), per eye how low it goes and how fast
    it falls, and when each eye's blink latch would fire. Per eye: close_below = the shallow end of its blinks (75th
    percentile of its lowest readings) + 0.15, 0.2..0.35 (never above live.py's 0.35: above it a slowly lowered or
    half-closed lid would snap shut; fast blinks latch on the drop), raised so the bottom of a slow blink (10th
    percentile) is under it; drop = 0.6 x its typical fall within 120 ms, 0.22..0.3. The pairing window: the 90th
    percentile of the gap between the eyes' latches + 40 ms, 80..300 ms. Also how open the trailing eye still reads when
    the first latches."""
    nat = sorted((x for x in s if x.phase == "blink_natural" and not x.settle and x.left is not None and x.right is not None),
                 key=lambda x: x.t)
    n = len(nat)
    m = [[cal.eyes[e].map(x.eye(e)["open"]) for x in nat] for e in range(2)]
    t = [x.t for x in nat]
    # the fall within the drop window up to each frame
    fall = [[0.0] * n for _ in range(2)]
    for e in range(2):
        for i in range(n):
            top = m[e][i]
            j = i - 1
            while j >= 0 and t[i] - t[j] <= DROP_WINDOW_S:
                top = max(top, m[e][j])
                j -= 1
            fall[e][i] = top - m[e][i]
    spans = []
    i = 0
    while i < n:
        if min(m[0][i], m[1][i]) >= 0.5:
            i += 1
            continue
        j = i
        while j < n and min(m[0][j], m[1][j]) < 0.5:
            j += 1
        if t[j - 1] - t[i] <= BLINK_MAX_S and min(m[0][i:j]) < 0.6 and min(m[1][i:j]) < 0.6:
            spans.append((max(0, i - 8), j))
        i = j
    if len(spans) < MIN_BLINKS:
        k = len(spans)
        return False, (f"Only {k} {'blink of both eyes was' if k == 1 else 'blinks of both eyes were'} seen "
                       f"({MIN_BLINKS} needed), so nothing changed. Blink normally a few times while looking at the dot.")
    close, drop = [0.0, 0.0], [0.0, 0.0]
    slow_steps = list(dict.fromkeys(x.step for x in s if x.phase == "slow_blink"))
    for e in range(2):
        minima = [min(m[e][a:b]) for a, b in spans]
        falls = [max(fall[e][a:b]) for a, b in spans]
        close[e] = _clip(percentile(minima, 75) + 0.15, CLOSE_BELOW_MIN, CLOSE_BELOW_MAX)
        drop[e] = _clip(0.6 * median(falls), 0.22, DROP_DEFAULT)
        d = cal.eyes[e]
        for step in slow_steps:
            bottom = percentile((d.map(x.eye(e)["open"]) for x in s
                                 if x.step == step and not x.settle and x.eye(e) is not None), 10)
            if bottom + 0.1 > close[e]:
                close[e] = min(CLOSE_BELOW_MAX, bottom + 0.1)
    gaps, trailing = [], []
    for a, b in spans:
        latch, at = [NAN, NAN], [-1, -1]
        for e in range(2):
            for i in range(a, b):
                if m[e][i] < close[e] or (fall[e][i] >= drop[e] and m[e][i] < 0.6):
                    latch[e], at[e] = t[i], i
                    break
        if at[0] < 0 or at[1] < 0:
            continue
        gaps.append(abs(latch[0] - latch[1]))
        lead = 0 if latch[0] <= latch[1] else 1
        trailing.append(m[1 - lead][at[lead]])
    pair_ms = _clip(percentile(gaps, 90) * 1000 + 40, 80.0, 300.0) if gaps else NAN
    for e in range(2):
        cal.eyes[e].blink_close_below, cal.eyes[e].blink_drop = close[e], drop[e]
    cal.blink_pair_ms = pair_ms
    cal.blink_other_open = percentile(trailing, 90) if trailing else NAN
    return True, (f"Blinks saved ({len(spans)} blinks" + ("" if math.isnan(pair_ms) else f", both eyes within {round(pair_ms)} ms")
                  + f"; left shuts under {_f2(close[0])}, right under {_f2(close[1])}).")


def measure_squint_wide(s, cal):
    """Squint and wide: per eye the raw squint at its most (90th percentile of the squint holds), the raw openness while
    squinting (median) and the raw wide at its most (90th percentile of the wide holds). Each has to reach 0.2 above its
    neutral."""
    res, parts = [], []
    for e in range(2):
        d = cal.eyes[e]
        sq, so, wd = _held(s, "squint", e, "squint"), _held(s, "squint", e, "open"), _held(s, "wide", e, "wide")
        if len(sq) < MIN_HELD or len(wd) < MIN_HELD:
            return False, (f"Not enough of the {EYE_NAME[e]} eye was seen while "
                           f"{'squinting' if len(sq) < MIN_HELD else 'widening'}, so nothing changed. "
                           "Are both eye images arriving?")
        msq, mwd, mso = percentile(sq, 90), percentile(wd, 90), median(so)
        if msq - d.squint_neutral < 0.2 or mwd - d.wide_neutral < 0.2:
            return False, (f"The {EYE_NAME[e]} eye's {'squint' if msq - d.squint_neutral < 0.2 else 'wide'} barely moved, "
                           "so nothing changed. Squint or widen as far as you can.")
        res.append((msq, mso, mwd))
        parts.append(f"{EYE_NAME[e]} squint {_f2(msq)} (open {_f2(mso)}), wide {_f2(mwd)}")
    for d, (msq, mso, mwd) in zip(cal.eyes, res):
        d.squint_max, d.squint_open, d.wide_max = msq, mso, mwd
    return True, "Squint and wide saved (" + "; ".join(parts) + ")."


# ------------------------------------------------------------------------------------------------ quick measures
def _deg(v):
    return ("+" if v >= 0 else "\u2212") + f"{abs(v):.1f}\u00b0"


class QuickMeasure:
    """A one-shot measure, no pause: Recentre shows the centre dot, Neutral a line of text, for TOTAL_S; the last
    COLLECT_S of each eye's frames are averaged.
    Recentre: each eye's calibrated gaze (frames the model is sure of, eye open) against the dot's direction from that
    eye (at the IPD and the panel's distance); the difference is added to the eye's offset on top of the affine.
    Neutral: each eye's raw wide, squint and openness; wide and squint become the eye's neutral.
    Fed with raw model output on the tracker thread (LiveTracker listener)."""
    TOTAL_S, COLLECT_S = 1.5, 1.0
    MIN_FRAMES = 20

    def __init__(self, kind, calibration, ipd_mm, gate_logvar_abs, dist_m):
        """calibration: the one in use (Recentre measures through it); it is not changed."""
        if kind not in (RECENTRE, NEUTRAL):
            raise ValueError("No quick measure " + str(kind))
        self.kind = kind
        self.cal = calibration if calibration is not None else EyeCalibration()
        self.ipd_m, self.dist_m, self.logvar_max = ipd_mm / 1000.0, dist_m, gate_logvar_abs
        self.start = None
        self._lock = threading.Lock()
        self.a, self.b, self.c = ([], []), ([], []), ([], [])

    @property
    def name(self):
        return NAMES[self.kind]

    def begin(self, now):
        with self._lock:
            self.start = now

    def feed(self, raw, now):
        with self._lock:
            if self.start is None:
                return
            t = now - self.start
            if t < self.TOTAL_S - self.COLLECT_S or t > self.TOTAL_S:
                return
            for e, name in enumerate(EYE_NAME):
                r = raw.get(name)
                if r is None:
                    continue
                if self.kind == RECENTRE:
                    if r["logvar"] > self.logvar_max or self.cal.eyes[e].map(r["open"]) < 0.5:
                        continue
                    y, p = self.cal.gaze(e, r["yaw"], r["pitch"])
                    self.a[e].append(y)
                    self.b[e].append(p)
                else:
                    self.a[e].append(r["wide"])
                    self.b[e].append(r["squint"])
                    self.c[e].append(r["open"])

    def advance(self, now):
        """What to show at now: {"text", "target", "done"}."""
        t = now - self.start
        if t >= self.TOTAL_S:
            return {"text": "", "target": None, "done": True}
        if self.kind == RECENTRE:
            return {"text": "Look at the dot.", "target": (0.0, 0.0), "done": False}
        return {"text": f"Relax your eyes\u2026 {math.ceil(self.TOTAL_S - t)} s", "target": None, "done": False}

    def apply_to(self, target):
        """Applies what was measured to target (the saved calibration): the recentre shift added to each eye's offset, or
        the neutral set. (False, why) with fewer than MIN_FRAMES usable frames of either eye."""
        with self._lock:
            for e in range(2):
                if len(self.a[e]) < self.MIN_FRAMES:
                    return False, (f"{self.name}: only {len(self.a[e])} usable frames of the {EYE_NAME[e]} eye "
                                   f"({self.MIN_FRAMES} needed), so nothing changed."
                                   + (" Keep your eyes open on the dot." if self.kind == RECENTRE else " Is the headset on?"))
            if self.kind == RECENTRE:
                shift, parts = [], []
                for e in range(2):
                    ty, tp = eye_direction(0.0, 0.0, EYE_NAME[e], self.ipd_m, self.dist_m)
                    sy, sp = ty - float(np.mean(self.a[e])), tp - float(np.mean(self.b[e]))
                    shift.append((sy, sp))
                    parts.append(f"{EYE_NAME[e]} {_deg(sy)} {_deg(sp)}")
                for d, (sy, sp) in zip(target.eyes, shift):
                    d.offset_yaw += sy
                    d.offset_pitch += sp
                return True, "Recentred: " + ", ".join(parts) + "."
            wd = [float(np.mean(self.a[e])) for e in range(2)]
            sq = [float(np.mean(self.b[e])) for e in range(2)]
            op = [float(np.mean(self.c[e])) for e in range(2)]
            for e in range(2):
                d = target.eyes[e]
                too_wide = not math.isnan(d.wide_max) and wd[e] > d.wide_max - 0.1
                if too_wide or (not math.isnan(d.squint_max) and sq[e] > d.squint_max - 0.1):
                    return False, (f"The {EYE_NAME[e]} eye read nearly as {'wide' if too_wide else 'squinted'} as at its "
                                   "most, so nothing changed. Relax your eyes and try again.")
            for e in range(2):
                target.eyes[e].wide_neutral, target.eyes[e].squint_neutral = wd[e], sq[e]
            return True, (f"Neutral set: wide L {_f2(wd[0])} R {_f2(wd[1])}, squint L {_f2(sq[0])} R {_f2(sq[1])} "
                          f"(open L {_f2(op[0])} R {_f2(op[1])}).")


SECTIONS = [_info(i) for i in RECORDED + (GAZE,)]
QUICK_MEASURES = [_info(i) for i in (RECENTRE, NEUTRAL)]


# ------------------------------------------------------------------------------------------------ running them
class _Collector:
    """The tracker's raw output per step. on_step runs on the recording thread, feed on the tracker thread: the step and
    its start time are handed over as one tuple, and each prediction is placed by its own time into that step."""

    def __init__(self):
        self._at = None              # (index, step, start time on perf_counter)
        self._lock = threading.Lock()
        self._samples = []
        self._closed = False

    def on_step(self, index, step, t_in_step, settle):
        at = self._at
        if at is None or at[0] != index:
            self._at = (index, step, time.perf_counter() - t_in_step)

    def feed(self, raw, t):
        at = self._at
        if at is None:
            return
        index, step, start = at
        u = t - start
        if u < 0 or u >= step.duration or step.phase == "intro":
            return
        s = Sample(t, index, step.phase, u < step.settle, raw.get("left"), raw.get("right"))
        with self._lock:
            if not self._closed:
                self._samples.append(s)

    def close(self):
        with self._lock:
            self._closed = True
            return list(self._samples)


def _cal_path(models_dir):
    return Path(models_dir) / "calibration.json"


def _save_and_apply(cal, models_dir, tracker):
    """Saves the calibration and gives it to the tracker; the error to show when it could not be saved, else None."""
    try:
        cal.save(_cal_path(models_dir))
    except OSError as exc:
        return f"The calibration could not be saved: {exc}"
    tracker.set_calibration(cal)
    return None


def _kept(folder):
    try:
        fs = json.loads((Path(folder) / "meta.json").read_text(encoding="utf-8")).get("frames_saved") or {}
        return f" Kept for training: {fs.get('left', 0)} left and {fs.get('right', 0)} right frames."
    except (OSError, ValueError, AttributeError):
        return ""


def run_section(section_id, cfg, tracker, readers, display_factory, models_dir, stop_event=None, log=print):
    """Runs one calibration section in the headset while the LiveTracker runs, and saves what it measured into
    models_dir/calibration.json, applied to the tracker at once. Blocks until it ends (call it on a worker thread).

    The recorded sections run as a recording that is always kept (meta.json "section", "topup"); one that is stopped
    changes nothing and its frames are removed. "gaze" is the quick calibration (tracker.quick_calibrate).
    Returns (ok, message); the message is also logged."""
    def done(ok, text):
        log(text)
        return ok, text

    if section_id == GAZE:
        return _quick_calibration(cfg, tracker, display_factory, stop_event, log)
    if section_id not in RECORDED:
        return done(False, f"No calibration section {section_id}.")
    if not tracker.predictor.ready:
        return done(False, NO_MODEL)
    name = NAMES[section_id]
    col = _Collector()
    tracker.add_listener(col.feed)
    try:
        folder = recorder.run_session(cfg, readers, display_factory, note="calibration section: " + name,
                                      ipd=cfg["model"].get("ipd_mm"), stop_event=stop_event, log=log,
                                      steps=section_steps(section_id, cfg["recorder"]),
                                      meta_extra={"section": section_id, "topup": True}, on_step=col.on_step)
    finally:
        tracker.remove_listener(col.feed)
        samples = col.close()
    if folder is None:
        return done(False, f"{name} stopped, so the calibration is unchanged.")
    cal = EyeCalibration.load(_cal_path(models_dir))
    ok, text = measure(section_id, samples, cal)
    if ok:
        cal.mark_done(section_id)
        err = _save_and_apply(cal, models_dir, tracker)
        if err:
            ok, text = False, err
    return done(ok, text + _kept(folder))


def run_quick_measure(kind, cfg, tracker, readers, display_factory, models_dir, stop_event=None, log=print):
    """Recentre gaze ("recentre": about 1.5 s on the centre dot; each eye's straight ahead is moved onto the dot) or Set
    wide neutral ("neutral": about 1.5 s with the eyes relaxed; that wide and squint then send 0), while the LiveTracker
    runs. Saved into models_dir/calibration.json and applied at once; a Recentre counts as aligned by hand for keep gaze
    aligned and takes live slip references. readers is unused (the same shape as run_section). Returns (ok, message);
    the message is also logged."""
    def done(ok, text):
        log(text)
        return ok, text

    if kind not in (RECENTRE, NEUTRAL):
        return done(False, f"No quick measure {kind}.")
    if not tracker.predictor.ready:
        return done(False, NO_MODEL)
    stop_event = stop_event or threading.Event()
    rc = cfg["recorder"]
    geo = recorder.make_geometry(rc)
    try:
        display = display_factory(geo)
    except Exception as exc:
        return done(False, f"Couldn't open the VR panel: {exc}")
    renderer = Renderer(geo)
    voice = Voice() if rc.get("voice", True) else None
    qm = QuickMeasure(kind, tracker.calibration.clone(), float(cfg["model"]["ipd_mm"]),
                      float(cfg["live"]["gate_logvar_abs"]), float(rc["overlay_distance_m"]))
    tracker.add_listener(qm.feed)
    try:
        qm.begin(time.perf_counter())
        if voice:
            voice.say("Look at the dot." if kind == RECENTRE else "Relax your eyes.")
        shown = None
        while True:
            if stop_event.is_set() or not display.poll():
                return done(False, f"{qm.name} stopped. Nothing changed.")
            p = qm.advance(time.perf_counter())
            if p["done"]:
                break
            state = (p["text"], p["target"])
            if state != shown:
                display.show(renderer.render(p["text"], p["target"]))
                shown = state
            time.sleep(1 / 60)
    finally:
        tracker.remove_listener(qm.feed)
        try:
            display.close()
        except Exception:
            pass
        if voice:
            voice.close()
    cal = EyeCalibration.load(_cal_path(models_dir))
    ok, text = qm.apply_to(cal)
    if ok:
        cal.mark_done(kind)
        err = _save_and_apply(cal, models_dir, tracker)
        if err:
            ok, text = False, err
        elif kind == RECENTRE:
            tracker.capture_slip_reference()
    return done(ok, text)


def _quick_calibration(cfg, tracker, display_factory, stop_event, log):
    """The "gaze" row: the tracker's quick calibration (it saves into its own calibration.json and logs its result)."""
    lines = []

    def say(text):
        lines.append(text)
        log(text)

    geo = recorder.make_geometry(cfg["recorder"])
    try:
        display = display_factory(geo)
    except Exception as exc:
        say(f"Couldn't open the VR panel: {exc}")
        return False, lines[-1]
    try:
        ok = tracker.quick_calibrate(display, Renderer(geo), log=say, stop_event=stop_event)
    finally:
        try:
            display.close()
        except Exception:
            pass
    return bool(ok), lines[-1] if lines else ""
