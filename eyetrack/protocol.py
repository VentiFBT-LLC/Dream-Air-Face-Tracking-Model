"""The recording session script: what to show, for how long, and what each frame is labelled.

All targets are HEAD-LOCKED: the dot moves with your head, so only your eyes
change. Target positions are on a flat plane `overlay_distance_m` in front of
the headset; yaw/pitch are the angles to the dot from the headset centre.

Openness labels: 1 = relaxed open, 0 = fully closed, NaN = unknown (e.g. during
natural blinking, where the per-frame value is worked out later).
"""
import math
import random
from dataclasses import dataclass, field
from typing import Callable, Optional, Tuple

NAN = float("nan")


@dataclass
class Step:
    kind: str                     # "message", "fixation", "pursuit", "eyelid"
    phase: str                    # short label stored with every frame
    duration: float               # seconds
    settle: float = 0.0           # first N seconds are flagged settle=1 (don't train on them)
    text: str = ""                # prompt shown in VR
    target: Optional[Tuple[float, float]] = None        # (yaw_deg, pitch_deg)
    path: Optional[Callable[[float], Tuple[float, float]]] = None  # pursuit: t -> (yaw, pitch)
    openness_l: float = NAN
    openness_r: float = NAN
    squint: float = 0.0
    wide: float = 0.0
    beep_start: bool = False
    beep_end: bool = False
    record: bool = True
    shrink_dot: bool = False      # dot shrinks during settle to pull your eyes onto it
    meta: dict = field(default_factory=dict)

    def target_at(self, t):
        if self.path is not None:
            return self.path(t)
        return self.target


def _linspace(a, b, n):
    if n == 1:
        return [0.0]
    return [a + (b - a) * i / (n - 1) for i in range(n)]


def gaze_grid(rc, rng, cols=None, rows=None, tag="grid"):
    cols = cols or rc["grid_cols"]
    rows = rows or rc["grid_rows"]
    pts = [(y, p) for y in _linspace(-rc["grid_yaw_deg"], rc["grid_yaw_deg"], cols)
           for p in _linspace(-rc["grid_pitch_deg"], rc["grid_pitch_deg"], rows)]
    rng.shuffle(pts)
    steps = []
    for yaw, pitch in pts:
        steps.append(Step(
            kind="fixation", phase=tag,
            duration=rc["fixation_settle_s"] + rc["fixation_record_s"],
            settle=rc["fixation_settle_s"],
            text="Look at the dot. Keep your head still.",
            target=(yaw, pitch), openness_l=1.0, openness_r=1.0, shrink_dot=True,
        ))
    return steps


def pursuit(rc):
    ay, ap = rc["grid_yaw_deg"] * 0.9, rc["grid_pitch_deg"] * 0.9
    dur = rc["pursuit_seconds"]

    def path(t):
        # slow Lissajous figure; ramps in over the first second
        k = min(1.0, t / 1.0)
        return (k * ay * math.sin(2 * math.pi * 0.11 * t), k * ap * math.sin(2 * math.pi * 0.17 * t + 0.5))

    return [Step(kind="pursuit", phase="pursuit", duration=dur, settle=1.5,
                 text="Follow the dot with your eyes. Keep your head still.",
                 path=path, openness_l=1.0, openness_r=1.0)]


def eyelid_block(rc, rng):
    s, d = rc["eyelid_settle_s"], rc["eyelid_step_s"]
    c = (0.0, 0.0)

    def eyelid(phase, text, ol, orr, squint=0.0, wide=0.0, target=c, beep=True, dur=d):
        return Step(kind="eyelid", phase=phase, duration=s + dur, settle=s, text=text, target=target,
                    openness_l=ol, openness_r=orr, squint=squint, wide=wide,
                    beep_start=beep, beep_end=beep)

    items = [
        eyelid("open_relaxed", "Eyes relaxed and open, look at the dot.", 1.0, 1.0, beep=False),
        eyelid("closed", "Gently CLOSE BOTH eyes. Open at the beep.", 0.0, 0.0),
        eyelid("half_closed", "Half-close both eyes, keep looking at the dot.", 0.5, 0.5),
        eyelid("squint", "SQUINT both eyes. Relax at the beep.", NAN, NAN, squint=1.0),
        eyelid("wide", "WIDEN both eyes. Relax at the beep.", 1.0, 1.0, wide=1.0),
        eyelid("wink_left", "Close your LEFT eye only. Open at the beep.", 0.0, 1.0),
        eyelid("wink_right", "Close your RIGHT eye only. Open at the beep.", 1.0, 0.0),
        eyelid("look_down_open", "Look at the LOW dot. Eyes stay open.", 1.0, 1.0,
               target=(0.0, -rc["grid_pitch_deg"]), beep=False),
        eyelid("look_up_open", "Look at the HIGH dot. Eyes stay open.", 1.0, 1.0,
               target=(0.0, rc["grid_pitch_deg"]), beep=False),
    ]
    rng.shuffle(items)
    items.append(Step(kind="eyelid", phase="blink_natural", duration=s + rc["blink_natural_s"], settle=s,
                      text="Blink normally, a few times.", target=c))
    return items


def build_protocol(rc, quick=False):
    rng = random.Random(rc.get("seed"))
    if quick:  # short version for testing the setup
        rc = dict(rc, grid_cols=3, grid_rows=3, pursuit_seconds=6.0, eyelid_step_s=1.5, blink_natural_s=3.0)

    steps = [Step(kind="message", phase="intro", duration=6.0, record=False,
                  text="Eye tracking recording. Keep your head still and move only your eyes. Starting soon...")]
    steps += gaze_grid(rc, rng)
    steps.append(Step(kind="message", phase="break", duration=3.0, record=False, text="Short break. Blink freely."))
    steps += pursuit(rc)
    steps.append(Step(kind="message", phase="break", duration=3.0, record=False,
                      text="Next: eyelid prompts. Listen for the beeps when your eyes are closed."))
    steps += eyelid_block(rc, rng)
    steps.append(Step(kind="message", phase="break", duration=3.0, record=False, text="Last part: a few more dots."))
    steps += gaze_grid(rc, rng, cols=3, rows=3, tag="grid_check")
    steps.append(Step(kind="message", phase="done", duration=3.0, record=False,
                      text="Done! You can take the headset off."))
    return steps


def total_seconds(steps):
    return sum(s.duration for s in steps)
