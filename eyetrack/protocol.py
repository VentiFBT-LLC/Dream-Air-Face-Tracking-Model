"""The recording session script: what to show, for how long, and what each frame is labelled.

Ported from Facet's eye tracking (app/Eye/EyeProtocol.cs), which started from this file.

Targets are positions on a panel `overlay_distance_m` in front of you, fixed to the
headset; the recorder labels each frame with the dot's direction from your head.

Labels per frame (NaN = unknown, the trainer ignores it):
    openness_l / openness_r  1 = relaxed open, 0 = fully closed
    squint, wide             0..1
    gaze_valid_l / _r        1 if that eye is open and looking at the dot
Ramps ("slowly close ...") give continuous in-between values, which is what
makes eyelids move smoothly instead of snapping open/closed.

Label version 2 (meta.json config "label_version", facet_eye.data.LABEL_VERSION): every step states
its own labels (a squint is openness 0.6 with no gaze, a wink's open eye is 1 with its gaze), so the
trainer adds no label rules of its own. Older recordings get those rules from the trainer.

Facet's breaks wait for a controller button. The standalone has none, so its breaks are short
timed messages (BREAK_S, the start INTRO_S).
"""
import math
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

NAN = float("nan")
LABELS = ("openness_l", "openness_r", "squint", "wide", "brow_up", "brow_down")

# Facet's EyeRecorderSettings. The app's config (recorder section) wins for every key it has; these
# fill in the keys it lacks (winks, check dots).
FACET_RECORDER = {
    "save_fps_cap": 60, "grid_yaw_deg": 25.0, "grid_pitch_deg": 20.0, "grid_cols": 7, "grid_rows": 5,
    "fixation_settle_s": 0.7, "fixation_record_s": 1.5, "pursuit_seconds": 20.0,
    "eyelid_settle_s": 3.0, "eyelid_step_s": 3.5, "wink_settle_s": 2.0, "wink_step_s": 4.5,
    "blink_natural_s": 6.0, "ramp_seconds": 8.0, "check_yaw_deg": 20.0, "check_pitch_deg": 15.0,
    "voice": True, "brow_prompts": False,
}

INTRO_S = 10.0   # the start: time to settle in (Facet waits for a button)
BREAK_S = 5.0    # each break (Facet waits for a button)

GUIDE_TICK_S = 0.25          # a guided ramp ticks this often
GUIDE_TONE_SHUT_HZ = 300     # the tick's pitch with the eyes shut ...
GUIDE_TONE_OPEN_HZ = 800     # ... and open


def setting(rc, key):
    """A recorder setting: the config's value, else Facet's default."""
    v = rc.get(key)
    return FACET_RECORDER[key] if v is None else v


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
    # the panel shows an eyelid picture at the step's openness (guide_level), so a level can be matched
    # or a ramp followed; a guided ramp also ticks with a tone that falls as the lids close
    lid_guide: bool = False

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

    def guide_level(self, t):
        """The eyelid picture's openness t s into the step (its start level while getting ready); None without a guide."""
        if not self.lid_guide:
            return None
        lab = self.labels_at(max(t, self.settle))
        return min(1.0, max(0.0, (lab["openness_l"] + lab["openness_r"]) / 2))


def guide_level(step, t):
    """Facet's EyeProtocol.GuideLevel: see Step.guide_level."""
    return step.guide_level(t)


def guide_ticks(step, t, beeped, beep):
    """A guided ramp's tone: every GUIDE_TICK_S after the settle, pitched by the picture's openness at that tick.

    beeped is the step's set of cues already given; beep(hz, ms) plays one.
    """
    if not step.lid_guide or step.kind != "ramp" or t < step.settle or t >= step.duration:
        return
    k = int(math.floor((t - step.settle) / GUIDE_TICK_S))
    key = f"tick{k}"
    if key in beeped:
        return
    beeped.add(key)
    level = step.guide_level(step.settle + k * GUIDE_TICK_S)
    beep(GUIDE_TONE_SHUT_HZ + int(round((GUIDE_TONE_OPEN_HZ - GUIDE_TONE_SHUT_HZ) * level)), 50)


def _linspace(a, b, n):
    if n == 1:
        return [0.0]
    return [a + (b - a) * i / (n - 1) for i in range(n)]


def fixations(rc, pts, tag):
    """One dot per point: settle, then recorded, the dot shrinking onto its place while settling."""
    s, r = setting(rc, "fixation_settle_s"), setting(rc, "fixation_record_s")
    return [Step(kind="fixation", phase=tag, duration=s + r, settle=s, text="Look at the dot.", target=(yaw, pitch),
                 openness_l=1.0, openness_r=1.0, shrink_dot=True) for yaw, pitch in pts]


def gaze_grid(rc, rng, cols=None, rows=None, tag="grid", yaw_deg=None, pitch_deg=None):
    """A shuffled cols x rows grid of dots within +-yaw by +-pitch (the recording grid when not given)."""
    cols = cols or setting(rc, "grid_cols")
    rows = rows or setting(rc, "grid_rows")
    yaw_deg = yaw_deg or setting(rc, "grid_yaw_deg")
    pitch_deg = pitch_deg or setting(rc, "grid_pitch_deg")
    pts = [(y, p) for y in _linspace(-yaw_deg, yaw_deg, cols) for p in _linspace(-pitch_deg, pitch_deg, rows)]
    rng.shuffle(pts)
    return fixations(rc, pts, tag)


def outer_ring(rc, rng, tag="grid_edge"):
    """The grid's outer ring again (|yaw| or |pitch| at the edge), shuffled: off-axis gaze is where the errors are largest."""
    gy, gp = setting(rc, "grid_yaw_deg"), setting(rc, "grid_pitch_deg")
    pts = [(y, p) for y in _linspace(-gy, gy, setting(rc, "grid_cols")) for p in _linspace(-gp, gp, setting(rc, "grid_rows"))
           if abs(abs(y) - gy) < 1e-9 or abs(abs(p) - gp) < 1e-9]
    rng.shuffle(pts)
    return fixations(rc, pts, tag)


# the rings of inner_ring: degrees from the centre
INNER_RADII_DEG = (4.0, 7.0)


def inner_ring(rc, rng, radii_deg=None, tag="grid_inner"):
    """Dots near the centre, 8 directions on each ring (INNER_RADII_DEG), shuffled. The grid's nearest dots are 8.3 and
    10 degrees out while every eyelid prompt is at the centre dot, so real recordings held 41 % of their gaze labels
    within 3 degrees of the centre and nothing at all 3 to 8 degrees out: the model pulled small looks away from the
    centre back onto it, a dead zone around (0, 0)."""
    pts = [(round(r * math.cos(k * math.pi / 4), 9), round(r * math.sin(k * math.pi / 4), 9))
           for r in (radii_deg or INNER_RADII_DEG) for k in range(8)]
    rng.shuffle(pts)
    return fixations(rc, pts, tag)


def inner_pursuit(seconds):
    """The moving dot again, small (+-8 by +-7 degrees) and through the centre, for the same reason as inner_ring."""
    return _pursuit_path(seconds, 8.0, 7.0)


def check_grid(rc, rng):
    """The check dots: 3x3 within the check range."""
    return gaze_grid(rc, rng, 3, 3, "grid_check", setting(rc, "check_yaw_deg"), setting(rc, "check_pitch_deg"))


def pursuit(rc, seconds=None):
    return _pursuit_path(seconds or setting(rc, "pursuit_seconds"),
                         setting(rc, "grid_yaw_deg") * 0.9, setting(rc, "grid_pitch_deg") * 0.9)


def _pursuit_path(seconds, ay, ap):
    def path(t):
        k = min(1.0, t / 1.0)  # ease in over the first second
        return (k * ay * math.sin(2 * math.pi * 0.11 * t), k * ap * math.sin(2 * math.pi * 0.17 * t + 0.5))

    return [Step(kind="pursuit", phase="pursuit", duration=seconds, settle=1.5,
                 text="Follow the dot with your eyes.", path=path, openness_l=1.0, openness_r=1.0)]


def eyelid_hold(s, d, phase, text, ol, orr, squint=0.0, wide=0.0, target=None, beep=True, gl=1.0, gr=1.0,
                brow_up=0.0, brow_down=0.0):
    """One eyelid hold: s seconds to get ready, then d seconds recorded, with the labels the trainer learns from."""
    return Step(kind="eyelid", phase=phase, duration=s + d, settle=s, text=text,
                target=(0.0, 0.0) if target is None else target, openness_l=ol, openness_r=orr, squint=squint, wide=wide,
                gaze_valid_l=gl, gaze_valid_r=gr, brow_up=brow_up, brow_down=brow_down, beep_start=beep, beep_end=beep)


def slow_blink(s, ramp_s):
    """A slow blink following the eyelid picture and the falling, then rising tone: close over half, open over the other."""
    return Step(kind="ramp", phase="slow_blink", duration=s + ramp_s, settle=s, target=(0.0, 0.0), lid_guide=True,
                text="SLOWLY close your eyes with the picture and the falling tone, then SLOWLY open them as the tone rises.",
                say="Slowly close your eyes with the falling tone, starting at the beep.", say_mid="Now slowly open.",
                ramps={"openness": [(0.0, 1.0), (0.5, 0.0), (1.0, 1.0)]}, beeps_at=[0.5], beep_start=True, beep_end=True)


# the in-between eyelid holds: (level, phase, how it is said)
LID_LEVELS = ((0.75, "lid_75", "three-quarters open"), (0.5, "half_closed", "half open"), (0.25, "lid_25", "a quarter open"))


def lid_hold(s, d, level, target=None):
    """An in-between eyelid hold with the eyelid picture: lower the lids to level and keep looking at the dot."""
    _, phase, words = next(x for x in LID_LEVELS if abs(x[0] - level) < 1e-9)
    step = eyelid_hold(s, d, phase, "Lower your eyelids to match the picture: " + words
                       + ". Keep looking at the dot. Relax at the beep.", level, level, target=target)
    step.lid_guide = True
    return step


def blink_natural(s, seconds, target=None):
    """Normal blinking while looking at a dot (the centre one unless given)."""
    return Step(kind="eyelid", phase="blink_natural", duration=s + seconds, settle=s,
                text="Blink normally a few times while looking at the dot.",
                target=(0.0, 0.0) if target is None else target, gaze_valid_l=NAN, gaze_valid_r=NAN)


def squint_hold(s, d, target=None):
    """A squint hold: openness 0.6 (a squint is never a closed eye) and no gaze (a squinting eye's gaze is off)."""
    return eyelid_hold(s, d, "squint", "SQUINT while looking at the dot. Relax at the beep.", 0.6, 0.6, squint=1.0,
                       target=target, gl=0.0, gr=0.0, brow_up=NAN, brow_down=NAN)


def squint_ramp(s, ramp_s, target):
    """Squint harder, then relax: squint 0 -> 1 -> 0 and each eye's openness 1 -> 0.6 -> 1 with it, no gaze."""
    up_down = [(0.0, 0.0), (0.5, 1.0), (1.0, 0.0)]
    lids = [(0.0, 1.0), (0.5, 0.6), (1.0, 1.0)]
    return Step(kind="ramp", phase="slow_squint", duration=s + ramp_s, settle=s, target=target,
                text="SLOWLY squint harder until the beep, then SLOWLY relax until the next beep.",
                say="Slowly squint harder, starting at the beep.", say_mid="Now slowly relax.",
                gaze_valid_l=0.0, gaze_valid_r=0.0, brow_up=NAN, brow_down=NAN,
                ramps={"squint": up_down, "openness_l": lids, "openness_r": list(lids)},
                beeps_at=[0.5], beep_start=True, beep_end=True)


def squint_wide_targets(rc):
    """Where squint and wide are held: the centre and the grid's four edges."""
    gy, gp = setting(rc, "grid_yaw_deg"), setting(rc, "grid_pitch_deg")
    return [(0.0, 0.0), (-gy, 0.0), (gy, 0.0), (0.0, gp), (0.0, -gp)]


def wide_hold(s, d, target=None):
    """A wide hold: wide 1, eyes open, gaze counts."""
    return eyelid_hold(s, d, "wide", "WIDEN your eyes while looking at the dot. Relax at the beep.", 1.0, 1.0, wide=1.0,
                       target=target, brow_up=NAN, brow_down=NAN)


def eyelid_block(rc, rng):
    """The eyelid prompts: the holds shuffled, then the slow ramps, then normal blinking at the centre and to each side."""
    s, d = setting(rc, "eyelid_settle_s"), setting(rc, "eyelid_step_s")
    yaw, pitch = setting(rc, "grid_yaw_deg"), setting(rc, "grid_pitch_deg")
    gy, gp, by = yaw * 0.6, pitch * 0.6, yaw * 0.8
    c = (0.0, 0.0)

    def hold(phase, text, ol, orr, **kw):
        return eyelid_hold(s, d, phase, text, ol, orr, **kw)

    def wink(phase, text, ol, orr):
        return eyelid_hold(setting(rc, "wink_settle_s"), setting(rc, "wink_step_s"), phase, text, ol, orr)

    closed = "Gently CLOSE BOTH eyes. Open them at the beep."
    left = "Close your LEFT eye only. Open it at the beep."
    right = "Close your RIGHT eye only. Open it at the beep."
    items = [
        hold("open_relaxed", "Eyes relaxed and open. Look at the dot.", 1.0, 1.0, beep=False),
        hold("closed", closed, 0.0, 0.0),
        hold("closed", closed, 0.0, 0.0),
        hold("closed_tight", "Close both eyes TIGHTLY. Open them at the beep.", 0.0, 0.0, squint=1.0, brow_down=NAN),
        lid_hold(s, d, 0.75),
        lid_hold(s, d, 0.5),
        lid_hold(s, d, 0.5),
        lid_hold(s, d, 0.25),
        wink("wink_left", left, 0.0, 1.0),
        wink("wink_left", left, 0.0, 1.0),
        wink("wink_right", right, 1.0, 0.0),
        wink("wink_right", right, 1.0, 0.0),
        hold("look_down_open", "Look at the LOW dot. Keep your eyes open.", 1.0, 1.0, target=(0.0, -pitch), beep=False),
        hold("look_up_open", "Look at the HIGH dot. Keep your eyes open.", 1.0, 1.0, target=(0.0, pitch), beep=False),
    ]
    # squint and wide while looking in different directions, out to the grid's edges, so they aren't confused with gaze
    for tgt in squint_wide_targets(rc):
        items.append(squint_hold(s, d, tgt))
        items.append(wide_hold(s, d, tgt))
    # eyebrows: off (the cameras barely see them; eye-wide does the job). Set rc["brow_prompts"] to bring back.
    for tgt in ((c, (0.0, -gp)) if rc.get("brow_prompts") else ()):
        items.append(hold("brow_up", "RAISE your EYEBROWS, eyes normally open. Relax at the beep.", NAN, NAN,
                          wide=NAN, target=tgt, brow_up=1.0))
        items.append(hold("brow_down", "FROWN: pull your eyebrows DOWN and together. Relax at the beep.", NAN, NAN,
                          squint=NAN, target=tgt, brow_down=1.0))
    rng.shuffle(items)

    rs = setting(rc, "ramp_seconds")
    items += [
        slow_blink(s, rs),
        squint_ramp(s, rs, c),
        squint_ramp(s, rs, (-gy, 0.0)),
        squint_ramp(s, rs, (gy, 0.0)),
        Step(kind="ramp", phase="slow_wide", duration=s + rs, settle=s, target=c,
             text="SLOWLY widen your eyes until the beep, then SLOWLY relax until the next beep.",
             say="Slowly widen your eyes, starting at the beep.", say_mid="Now slowly relax.",
             openness_l=1.0, openness_r=1.0, brow_up=NAN, brow_down=NAN,
             ramps={"wide": [(0.0, 0.0), (0.5, 1.0), (1.0, 0.0)]}, beeps_at=[0.5], beep_start=True, beep_end=True),
    ]
    if rc.get("brow_prompts"):
        items.append(Step(kind="ramp", phase="slow_brow", duration=s + rs, settle=s, target=c,
                          text="SLOWLY raise your eyebrows until the beep, then SLOWLY lower them until the next beep.",
                          say="Slowly raise your eyebrows, starting at the beep.", say_mid="Now slowly lower them.",
                          openness_l=NAN, openness_r=NAN, wide=NAN,
                          ramps={"brow_up": [(0.0, 0.0), (0.5, 1.0), (1.0, 0.0)]}, beeps_at=[0.5],
                          beep_start=True, beep_end=True))
    items += [blink_natural(s, setting(rc, "blink_natural_s"), tgt) for tgt in (c, (-by, 0.0), (by, 0.0))]
    return items


def message(phase, duration, text, say=None):
    """A message on the panel, nothing recorded."""
    return Step(kind="message", phase=phase, duration=duration, record=False, text=text, say=say)


def pause(phase, text, say=None, seconds=BREAK_S):
    """Facet's pause, timed here: the standalone has no button to continue with."""
    return message(phase, seconds, text, say)


def rest(next_part):
    return pause("break", "Short break. Blink freely.\nNext: " + next_part)


def build_protocol(rc, quick=False, rng=None):
    """The full session (about 8 minutes), or the short test version.

    The dots in two halves, the outer ring again, the dots near the centre, the moving dot (large, then small through
    the centre), the eyelid holds in two halves, the slow ramps and normal blinking, then the 3x3 check dots, with a
    short break between the parts.
    """
    rng = rng or random.Random(rc.get("seed"))
    if quick:  # short version for testing the setup
        rc = dict(rc, grid_cols=3, grid_rows=3, pursuit_seconds=8.0, eyelid_step_s=3.0, wink_step_s=3.0,
                  blink_natural_s=4.0, ramp_seconds=7.0)
    steps = [pause("intro", "Put the headset on the way it normally sits on your face, and get comfortable.\n"
                   "During the recording, move only your eyes.",
                   "Eye tracking recording. Put the headset on the way it normally sits, and get comfortable. "
                   "During the recording, move only your eyes.", seconds=INTRO_S)]
    grid = gaze_grid(rc, rng)
    half = (len(grid) + 1) // 2
    steps += grid[:half]
    steps.append(rest("more dots."))
    steps += grid[half:]
    steps.append(rest("the outer dots again."))
    steps += outer_ring(rc, rng)
    steps.append(rest("dots near the centre."))
    steps += inner_ring(rc, rng, (5.5,) if quick else None)
    steps.append(rest("follow a moving dot."))
    steps += pursuit(rc)
    steps += inner_pursuit(6.0 if quick else 12.0)
    steps.append(pause("break", "Next: eyelid prompts.\nWhen your eyes are closed, listen for the beeps."))
    block = eyelid_block(rc, rng)
    if quick:  # one of each kind of prompt
        seen = set()
        block = [b for b in block if not (b.phase in seen or seen.add(b.phase))]
    # the shuffled holds in two halves, then the slow ramps and the normal blinking
    ramps = next((i for i, b in enumerate(block) if b.kind == "ramp"), len(block))
    mid = (ramps + 1) // 2
    steps += block[:mid]
    if mid < ramps:
        steps.append(rest("more eyelid prompts."))
        steps += block[mid:ramps]
    if ramps < len(block):
        steps.append(rest("slow movements. Start at the beep, turn back at the next beep."))
        steps += block[ramps:]
    steps.append(pause("break", "Last part: a few more dots."))
    steps += check_grid(rc, rng)
    steps.append(message("done", 3.0, "Done! You can take the headset off."))
    return steps


def total_seconds(steps):
    return sum(s.duration for s in steps)


GAZE_PHASES = {"grid", "grid_edge", "grid_inner", "grid_check", "pursuit", "look_down_open", "look_up_open"}
NICE = {"grid": "looking around", "grid_edge": "looking far out", "grid_inner": "looking near the centre",
        "grid_check": "looking around",
        "pursuit": "following a moving dot", "look_down_open": "looking down", "look_up_open": "looking up",
        "squint": "squint", "wide": "wide", "brow_up": "eyebrows up", "brow_down": "frown", "closed": "closed eyes",
        "closed_tight": "tight closed eyes", "half_closed": "half-closed eyes", "wink_left": "left wink",
        "wink_right": "right wink", "slow_blink": "slow blink", "slow_squint": "slow squint", "slow_wide": "slow widen",
        "slow_brow": "slow eyebrow raise", "open_relaxed": "relaxed eyes", "blink_natural": "normal blinking",
        "lid_75": "three-quarters open eyes", "lid_25": "quarter open eyes"}


def build_topup(rc, weak_phases, rng=None):
    """A short session that practises only what the model is still worst at (model_meta.json weak_phases).

    A 5x4 grid, the dots near the centre and the moving dot (large and small) for weak gaze, the outer ring again
    when the edge is weak, and the weak eyelid prompts (winks two per side), with a relaxed hold so the model doesn't
    drift toward the weak ones.
    """
    rng = rng or random.Random()
    brows = {"brow_up", "brow_down", "slow_brow"}
    weak = [p for p in (weak_phases or ()) if p in NICE and (rc.get("brow_prompts") or p not in brows)] \
        or ["grid", "squint", "wide"]
    names = ", ".join(dict.fromkeys(NICE[p] for p in weak))
    steps = [pause("intro", f"Top-up session: {names}.\nPut the headset on the way it normally sits. Move only your eyes.",
                   f"Top up session. {names}. Put the headset on the way it normally sits.", seconds=INTRO_S)]
    if any(p != "grid_edge" and p in GAZE_PHASES for p in weak):
        steps += gaze_grid(rc, rng, cols=5, rows=4)
        steps += inner_ring(rc, rng)
        steps += pursuit(rc, 12.0)
        steps += inner_pursuit(12.0)
    if "grid_edge" in weak:
        if len(steps) > 1:
            steps.append(rest("the outer dots."))
        steps += outer_ring(rc, rng)
    block = eyelid_block(rc, rng)
    chosen = [b for b in block if b.phase in weak]
    chosen += [b for b in block if b.phase == "open_relaxed"]
    rng.shuffle(chosen)
    if chosen:
        steps.append(pause("break", "Next: eyelid prompts.\nListen for the beeps."))
        steps += chosen
    steps.append(pause("break", "Last part: a few more dots."))
    steps += check_grid(rc, rng)
    steps.append(message("done", 3.0, "Done!"))
    return steps
