"""After training: the calibration measured on the old model is redone on the new one from the sections' saved
recordings, so the sections don't have to be run again.

Ported from Facet's eye tracking (app/Eye/EyeRecalibration.cs).

Each calibration section that was done and has a saved recording has its newest complete recording (meta.json
"section") run through the new model and measured as the section measures (eyetrack.sections.measure). The eyelid
sections go first (oldest done first, so the newest one's curve stays), as the others measure through the curve; Set
wide neutral is taken from the newest eyelid recording's relaxed open hold. The gaze (quick calibration, Recentre) is
left as it is: that is about how the headset sits, not about the model. A section that can't be measured again keeps
its values. Needs no SteamVR and no torch (the model runs with onnxruntime, eyetrack.live.Predictor).
"""
import json
import math
from pathlib import Path

from facet_eye.data import Session

from .calibration import EyeCalibration, median
from .live import Predictor
from .sections import (BLINK, LID_LEVELS, LIDS, NAMES, NEUTRAL, SQUINT_WIDE, WINKS, QuickMeasure, Sample,
                       measure)

AFTER = (WINKS, BLINK, SQUINT_WIDE)
PAIR_S = 0.025        # a left frame is paired with the right frame nearest in time, at most this far
DECODE_CHUNK = 128    # frame pairs decoded at a time


def latest_session(sessions_dir, section_id):
    """The newest complete recording that section_id kept (meta.json "section", "ended", not "aborted"); None if none."""
    root = Path(sessions_dir)
    if not root.is_dir():
        return None
    for d in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name, reverse=True):
        try:
            m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(m, dict) and m.get("section") == section_id and m.get("ended") and m.get("aborted") is not True \
                and (d / "labels.csv").is_file():
            return d
    return None


def samples(folder, predict):
    """A saved recording as the section saw it: each left frame with the right frame nearest in time (within PAIR_S)
    through predict({"left": gray, "right": gray}), labelled with its step, phase and settle."""
    s = Session(folder)
    rows = [r for r in s.rows if not math.isnan(r["_t"])]
    left = sorted((r for r in rows if r["eye"] == "left"), key=lambda r: r["_t"])
    right = sorted((r for r in rows if r["eye"] == "right"), key=lambda r: r["_t"])
    pairs, j = [], 0
    for lr in left:
        t = lr["_t"]
        while j + 1 < len(right) and abs(right[j + 1]["_t"] - t) <= abs(right[j]["_t"] - t):
            j += 1
        if j < len(right) and abs(right[j]["_t"] - t) <= PAIR_S:
            pairs.append((lr, right[j]))
    out = []
    for k in range(0, len(pairs), DECODE_CHUNK):
        part = pairs[k:k + DECODE_CHUNK]
        grays = s.decode([r for pr in part for r in pr])
        for i, (lr, rr) in enumerate(part):
            gl, gr = grays[2 * i], grays[2 * i + 1]
            if gl is None or gr is None:
                continue
            raw = predict({"left": gl, "right": gr})
            out.append(Sample(lr["_t"], int(lr.get("step_index") or 0), lr.get("phase", ""), lr.get("settle") == "1",
                              raw.get("left"), raw.get("right")))
    return out


def _neutral(s, cal):
    """Wide and squint neutral from the relaxed open hold (held frames, each eye's median). No check against the most
    wide or squinted: those came from the old model and are measured again right after."""
    held = [x for x in s if x.phase == "open_relaxed" and not x.settle]
    wd, sq = [0.0, 0.0], [0.0, 0.0]
    for e in range(2):
        raw = [x.eye(e) for x in held if x.eye(e) is not None]
        if len(raw) < QuickMeasure.MIN_FRAMES:
            return False
        wd[e] = median(r["wide"] for r in raw)
        sq[e] = median(r["squint"] for r in raw)
    for e in range(2):
        cal.eyes[e].wide_neutral, cal.eyes[e].squint_neutral = wd[e], sq[e]
    return True


def remeasure(cal, sessions_dir, predict):
    """Measures cal again in place with predict (the new model): (anything redone, what was redone and what could not
    be, in a sentence). (False, None) when no section was ever done."""
    lids = sorted((i for i in (LIDS, LID_LEVELS) if cal.done(i) is not None), key=cal.done)
    ids = lids + [i for i in AFTER if cal.done(i) is not None]
    neutral = cal.done(NEUTRAL) is not None
    if not ids and not neutral:
        return False, None
    redone, missed, cache = [], [], {}

    def of(section_id):
        if section_id not in cache:
            d = latest_session(sessions_dir, section_id)
            cache[section_id] = None if d is None else samples(d, predict)
        return cache[section_id]

    if neutral:
        src = of(lids[-1]) if lids else None
        if src is not None and _neutral(src, cal):
            redone.append(NAMES[NEUTRAL])
        else:
            missed.append(NAMES[NEUTRAL] + " (no saved eyelid recording with relaxed open eyes)")
    for i in ids:
        s = of(i)
        if s is None:
            missed.append(NAMES[i] + " (its frames weren't kept)")
            continue
        ok, why = measure(i, s, cal)
        if ok:
            redone.append(NAMES[i])
        else:
            missed.append(f"{NAMES[i]} ({why.rstrip('.')})")
    text = ""
    if redone:
        text = "Calibration redone for the new model from your saved sections: " + ", ".join(redone) + "."
    if missed:
        text += (" " if text else "") + "Not redone, run again to update: " + "; ".join(missed) + "."
    return bool(redone), text


def recalibrate(models_dir, sessions_dir, log=print):
    """Redoes models_dir/calibration.json for the model now in models_dir from the sections' saved recordings in
    sessions_dir: (changed, summary). ("" when no section was ever done.) What can't be measured again keeps its values.
    The summary is also logged. A running LiveTracker keeps its calibration until given the new one
    (set_calibration(EyeCalibration.load(...)))."""
    path = Path(models_dir) / "calibration.json"
    cal = EyeCalibration.load(path)
    if not any(cal.done(i) is not None for i in (LIDS, LID_LEVELS, NEUTRAL) + AFTER):
        return False, ""
    pred = Predictor(models_dir, log=lambda text: None, threads=2)
    if not pred.ready:
        text = "The calibration could not be redone for the new model: " + (pred.last_error or "it could not be loaded.")
        log(text)
        return False, text
    changed, text = remeasure(cal, sessions_dir, pred.predict)
    if changed:
        try:
            cal.save(path)
        except OSError as exc:
            changed, text = False, f"The calibration redone for the new model could not be saved: {exc}"
    log(text)
    return changed, text
