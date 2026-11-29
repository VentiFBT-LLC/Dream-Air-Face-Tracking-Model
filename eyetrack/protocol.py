"""The recording session script: what to show, for how long, and what each frame is labelled.

Targets are positions on a panel `overlay_distance_m` in front of you (fixed in the
room); the recorder converts them to the direction relative to your head per frame.

Labels per frame (NaN = unknown, the trainer ignores it):
    openness_l / openness_r  1 = relaxed open, 0 = fully closed
    squint, wide             0..1
    gaze_valid_l / _r        1 if that eye is open and looking at the dot
Ramps ("slowly close ...") give continuous in-between values, which is what
makes eyelids move smoothly instead of snapping open/closed.
"""
import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

NAN = float("nan")
LABELS = ("openness_l", "openness_r", "squint", "wide", "brow_up", "brow_down")


def _interp(keys, f):
    """Piecewise-linear value at fraction f from [(frac, value), ...]."""
    if f <= keys[0][0]:
        return keys[0][1]
    for (f0, v0), (f1, v1) in zip(keys, keys[1:]):
        if f <= f1:
            return v0 + (v1 - v0) * (f - f0) / max(f1 - f0, 1e-9)
    return keys[-1][1]


@dataclass
class Step:
    kind: str                     # "message", "fixation", "pursuit", "eyelid", "ramp"
    phase: str                    # short label stored with every frame
    duration: float               # seconds
    settle: float = 0.0           # first N seconds are flagged settle=1 (not used for training)
    text: str = ""                # prompt shown in VR
    target: Optional[Tuple[float, float]] = None        # (yaw_deg, pitch_deg) on the panel
    path: Optional[Callable[[float], Tuple[float, float]]] = None  # pursuit: t -> (yaw, pitch)
    openness_l: float = NAN
    openness_r: float = NAN
    squint: float = 0.0
    wide: float = 0.0
    brow_up: float = 0.0          # eyebrows raised (NaN = unknown)
    brow_down: float = 0.0        # eyebrows lowered / frown
    gaze_valid_l: float = 1.0
    gaze_valid_r: float = 1.0
    # ramps: label name -> [(fraction of the recorded part, value), ...]
    ramps: Dict[str, List[Tuple[float, float]]] = field(default_factory=dict)
    say: Optional[str] = None     # spoken version of the prompt (None = speak `text`)
    say_mid: Optional[str] = None # spoken at the middle beep of a ramp
    beeps_at: List[float] = field(default_factory=list)  # extra beeps, as fractions of the recorded part
    beep_start: bool = False
    beep_end: bool = False
    record: bool = True
    shrink_dot: bool = False      # dot shrinks during settle to pull your eyes onto it

    def target_at(self, t):
        if self.path is not None:
            return self.path(t)
        return self.target

    def labels_at(self, t):
        """Label values at time t (seconds since the step started)."""
        out = {k: getattr(self, k) for k in LABELS}
        out["gaze_valid_l"], out["gaze_valid_r"] = self.gaze_valid_l, self.gaze_valid_r
        if self.ramps:
            span = max(self.duration - self.settle, 1e-6)
            f = min(1.0, max(0.0, (t - self.settle) / span))
            for name, keys in self.ramps.items():
                v = _interp(keys, f)
                if name == "openness":
                    out["openness_l"] = out["openness_r"] = v
                else:
                    out[name] = v
        # an eye that is mostly closed isn't looking at anything
        for side in ("l", "r"):
            o = out[f"openness_{side}"]
            if not math.isnan(o) and o < 0.6:
                out[f"gaze_valid_{side}"] = 0.0
        return out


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
    return [Step(kind="fixation", phase=tag,
                 duration=rc["fixation_settle_s"] + rc["fixation_record_s"], settle=rc["fixation_settle_s"],
                 text="Look at the dot.", target=(yaw, pitch),
                 openness_l=1.0, openness_r=1.0, shrink_dot=True) for yaw, pitch in pts]


def pursuit(rc):
    ay, ap = rc["grid_yaw_deg"] * 0.9, rc["grid_pitch_deg"] * 0.9

    def path(t):
        k = min(1.0, t / 1.0)  # ease in over the first second
        return (k * ay * math.sin(2 * math.pi * 0.11 * t), k * ap * math.sin(2 * math.pi * 0.17 * t + 0.5))

    return [Step(kind="pursuit", phase="pursuit", duration=rc["pursuit_seconds"], settle=1.5,
                 text="Follow the dot with your eyes.", path=path, openness_l=1.0, openness_r=1.0)]


def eyelid_block(rc, rng):
    s, d = rc["eyelid_settle_s"], rc["eyelid_step_s"]
    gy, gp = rc["grid_yaw_deg"] * 0.6, rc["grid_pitch_deg"] * 0.6
    c = (0.0, 0.0)

    def hold(phase, text, ol, orr, squint=0.0, wide=0.0, target=c, beep=True, dur=d, gl=1.0, gr=1.0,
             brow_up=0.0, brow_down=0.0):
        return Step(kind="eyelid", phase=phase, duration=s + dur, settle=s, text=text, target=target,
                    openness_l=ol, openness_r=orr, squint=squint, wide=wide, gaze_valid_l=gl, gaze_valid_r=gr,
                    brow_up=brow_up, brow_down=brow_down, beep_start=beep, beep_end=beep)

    items = [
        hold("open_relaxed", "Eyes relaxed and open. Look at the dot.", 1.0, 1.0, beep=False),
        hold("closed", "Gently CLOSE BOTH eyes. Open them at the beep.", 0.0, 0.0),
        hold("closed_tight", "Close both eyes TIGHTLY. Open them at the beep.", 0.0, 0.0, squint=1.0,
             brow_down=NAN),
        hold("half_closed", "Half-close both eyes and keep looking at the dot.", 0.5, 0.5),
        hold("wink_left", "Close your LEFT eye only. Open it at the beep.", 0.0, 1.0),
        hold("wink_right", "Close your RIGHT eye only. Open it at the beep.", 1.0, 0.0),
        hold("look_down_open", "Look at the LOW dot. Keep your eyes open.", 1.0, 1.0,
             target=(0.0, -rc["grid_pitch_deg"]), beep=False),
        hold("look_up_open", "Look at the HIGH dot. Keep your eyes open.", 1.0, 1.0,
             target=(0.0, rc["grid_pitch_deg"]), beep=False),
    ]
    # squint and wide while looking in different directions, so they aren't confused with gaze
    for tgt in (c, (-gy, 0.0), (gy, 0.0), (0.0, -gp)):
        items.append(hold("squint", "SQUINT while looking at the dot. Relax at the beep.", NAN, NAN,
                          squint=1.0, target=tgt, brow_up=NAN, brow_down=NAN))
        items.append(hold("wide", "WIDEN your eyes while looking at the dot. Relax at the beep.", 1.0, 1.0,
                          wide=1.0, target=tgt, brow_up=NAN, brow_down=NAN))
    # eyebrows: off (the cameras barely see them; eye-wide does the job). Set rc["brow_prompts"] to bring back.
    for tgt in ((c, (0.0, -gp)) if rc.get("brow_prompts") else ()):
        items.append(hold("brow_up", "RAISE your EYEBROWS, eyes normally open. Relax at the beep.", NAN, NAN,
                          wide=NAN, target=tgt, brow_up=1.0))
        items.append(hold("brow_down", "FROWN: pull your eyebrows DOWN and together. Relax at the beep.", NAN, NAN,
                          squint=NAN, target=tgt, brow_down=1.0))
    rng.shuffle(items)

    ramp_s = rc.get("ramp_seconds", 6.0)
    ramps = [
        Step(kind="ramp", phase="slow_blink", duration=s + ramp_s, settle=s, target=c,
             text="SLOWLY close your eyes until the beep, then SLOWLY open them until the next beep.",
             say="Slowly close your eyes, starting at the beep.", say_mid="Now slowly open.",
             ramps={"openness": [(0, 1.0), (0.5, 0.0), (1, 1.0)]}, beeps_at=[0.5], beep_start=True, beep_end=True),
        Step(kind="ramp", phase="slow_squint", duration=s + ramp_s, settle=s, target=c,
             text="SLOWLY squint harder until the beep, then SLOWLY relax until the next beep.",
             say="Slowly squint harder, starting at the beep.", say_mid="Now slowly relax.",
             openness_l=NAN, openness_r=NAN, brow_up=NAN, brow_down=NAN,
             ramps={"squint": [(0, 0.0), (0.5, 1.0), (1, 0.0)]}, beeps_at=[0.5], beep_start=True, beep_end=True),
        Step(kind="ramp", phase="slow_wide", duration=s + ramp_s, settle=s, target=c,
             text="SLOWLY widen your eyes until the beep, then SLOWLY relax until the next beep.",
             say="Slowly widen your eyes, starting at the beep.", say_mid="Now slowly relax.",
             openness_l=1.0, openness_r=1.0, brow_up=NAN, brow_down=NAN,
             ramps={"wide": [(0, 0.0), (0.5, 1.0), (1, 0.0)]}, beeps_at=[0.5], beep_start=True, beep_end=True),
        Step(kind="ramp", phase="slow_brow", duration=s + ramp_s, settle=s, target=c,
             text="SLOWLY raise your eyebrows until the beep, then SLOWLY lower them until the next beep.",
             say="Slowly raise your eyebrows, starting at the beep.", say_mid="Now slowly lower them.",
             openness_l=NAN, openness_r=NAN, wide=NAN,
             ramps={"brow_up": [(0, 0.0), (0.5, 1.0), (1, 0.0)]}, beeps_at=[0.5], beep_start=True, beep_end=True),
    ]
    if not rc.get("brow_prompts"):
        ramps = [r for r in ramps if r.phase != "slow_brow"]
    items += ramps
    items.append(Step(kind="eyelid", phase="blink_natural", duration=s + rc["blink_natural_s"], settle=s,
                      text="Blink normally a few times while looking at the dot.", target=c,
                      gaze_valid_l=NAN, gaze_valid_r=NAN))
    return items


def build_protocol(rc, quick=False):
    rng = random.Random(rc.get("seed"))
    if quick:  # short version for testing the setup
        rc = dict(rc, grid_cols=3, grid_rows=3, pursuit_seconds=8.0, eyelid_step_s=3.0,
                  blink_natural_s=4.0, ramp_seconds=7.0)

    steps = [Step(kind="message", phase="intro", duration=6.0, record=False,
                  text="Eye tracking calibration. Move only your eyes. Starting soon...")]
    steps += gaze_grid(rc, rng)
    steps.append(Step(kind="message", phase="break", duration=3.0, record=False, text="Short break. Blink freely."))
    steps += pursuit(rc)
    steps.append(Step(kind="message", phase="break", duration=3.0, record=False,
                      text="Next: eyelid prompts. When your eyes are closed, listen for the beeps."))
    block = eyelid_block(rc, rng)
    if quick:
        multi = ("squint", "wide", "brow_up", "brow_down")
        keep = [next(b for b in block if b.phase == ph) for ph in multi if any(x.phase == ph for x in block)]
        block = [b for b in block if b.phase not in multi or b in keep]
    steps += block
    steps.append(Step(kind="message", phase="break", duration=3.0, record=False, text="Last part: a few more dots."))
    steps += gaze_grid(rc, rng, cols=3, rows=3, tag="grid_check")
    steps.append(Step(kind="message", phase="done", duration=3.0, record=False,
                      text="Done! You can take the headset off."))
    return steps


def total_seconds(steps):
    return sum(s.duration for s in steps)


GAZE_PHASES = {"grid", "grid_check", "pursuit", "look_down_open", "look_up_open"}
NICE = {"grid": "looking around", "grid_check": "looking around", "pursuit": "following a moving dot",
        "look_down_open": "looking down", "look_up_open": "looking up", "squint": "squint", "wide": "wide",
        "brow_up": "eyebrows up", "brow_down": "frown", "closed": "closed eyes", "closed_tight": "tight closed eyes",
        "half_closed": "half-closed eyes", "wink_left": "left wink", "wink_right": "right wink",
        "slow_blink": "slow blink", "slow_squint": "slow squint", "slow_wide": "slow widen",
        "slow_brow": "slow eyebrow raise", "open_relaxed": "relaxed eyes", "blink_natural": "normal blinking"}


def build_topup(rc, weak_phases):
    """A short session (about 2 minutes) that practises only what the model is still worst at."""
    rng = random.Random()
    brows = {"brow_up", "brow_down", "slow_brow"}
    weak = [p for p in weak_phases if p in NICE and (rc.get("brow_prompts") or p not in brows)] \
        or ["grid", "squint", "wide"]
    names = ", ".join(dict.fromkeys(NICE[p] for p in weak))
    steps = [Step(kind="message", phase="intro", duration=6.0, record=False,
                  text=f"Top-up session: {names}. Move only your eyes.", say=f"Top up session. {names}.")]
    if any(p in GAZE_PHASES for p in weak):
        steps += gaze_grid(rc, rng, cols=5, rows=4)
        steps += pursuit(dict(rc, pursuit_seconds=12.0))
    block = eyelid_block(rc, rng)
    chosen = [b for b in block if b.phase in weak]
    # always keep a couple of plain open-eye prompts so the model doesn't drift toward the weak ones
    chosen += [b for b in block if b.phase == "open_relaxed"]
    rng.shuffle(chosen)
    if chosen:
        steps.append(Step(kind="message", phase="break", duration=3.0, record=False,
                          text="Next: eyelid prompts. Listen for the beeps."))
        steps += chosen
    steps += gaze_grid(rc, rng, cols=3, rows=3, tag="grid_check")
    steps.append(Step(kind="message", phase="done", duration=3.0, record=False, text="Done!"))
    return steps
