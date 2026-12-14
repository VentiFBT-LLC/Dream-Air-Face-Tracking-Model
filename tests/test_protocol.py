"""Recording script checks, ported from Facet's EyeProtocolTests and EyeSectionsTests (the protocol parts).

Run from the repo root:  python tests/test_protocol.py
"""
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from facet_eye.data import LABEL_VERSION, PHASES  # noqa: E402
from eyetrack import protocol as P  # noqa: E402


def near(a, b, tol=1e-9):
    return abs(a - b) < tol


def at(s, y, p):
    return s.target is not None and near(s.target[0], y) and near(s.target[1], p)


def check(ok, what):
    assert ok, what
    print("  ok  " + what)


def full_session():
    rc = dict(P.FACET_RECORDER)
    steps = P.build_protocol(rc, rng=random.Random(1))
    prompts = [s for s in steps if s.kind != "message"]

    def of(phase):
        return [s for s in prompts if s.phase == phase]

    breaks = [s for s in steps if s.kind == "message" and s.phase != "done"]
    total = P.total_seconds(steps)
    prompt_s = total - sum(s.duration for s in breaks)
    check(near(prompt_s, 449.0, 1e-6),
          f"the full session is {prompt_s:.1f} s of prompts: 35 dots, 20 outer dots and 16 dots near the centre at 2.2 s, "
          "a 20 s and a 12 s moving dot, 20 eyelid holds and 4 winks at 6.5 s, 5 slow ramps at 11 s, 3 x 9 s of blinking, "
          "9 check dots, 3 s 'done'")
    check(near(total, 449.0 + P.INTRO_S + 8 * P.BREAK_S, 1e-6),
          f"with the timed start and 8 breaks: {total:.1f} s ({total / 60:.1f} minutes)")

    grid, edge, chk = of("grid"), of("grid_edge"), of("grid_check")
    timing = all(s.kind == "fixation" and near(s.settle, 0.7) and near(s.duration - s.settle, 1.5) and s.shrink_dot
                 for s in grid + edge + chk)
    ring = sorted((round(s.target[0], 6), round(s.target[1], 6)) for s in grid
                  if near(abs(s.target[0]), 25) or near(abs(s.target[1]), 20))
    edge_t = [(round(s.target[0], 6), round(s.target[1], 6)) for s in edge]
    check(len(grid) == 35 and timing and len(ring) == 20 and sorted(edge_t) == ring and edge_t != ring,
          "dots: 35 on the +-25 by +-20 deg 7x5 grid, then its 20 outer dots again, shuffled; 0.7 s to get there, 1.5 s recorded")
    check(len(chk) == 9 and sorted({round(s.target[0], 9) for s in chk}) == [-20, 0, 20]
          and sorted({round(s.target[1], 9) for s in chk}) == [-15, 0, 15], "the check dots: 3x3 within +-20 by +-15 deg")

    # the dots near the centre and the small moving dot: the recordings had no gaze 3-8 deg out, a dead zone round (0, 0)
    inner = of("grid_inner")
    rings = {}
    for s in inner:
        rings.setdefault(round(math.hypot(*s.target), 6), set()).add(round(math.atan2(s.target[1], s.target[0]) / (math.pi / 4)) % 8)
    check(len(inner) == 16 and sorted(rings) == [4.0, 7.0] and all(len(d) == 8 for d in rings.values())
          and all(s.kind == "fixation" and near(s.settle, 0.7) and near(s.duration - s.settle, 1.5) and s.shrink_dot
                  for s in inner),
          "dots near the centre: 8 directions on rings 4 and 7 deg out, 0.7 s to get there and 1.5 s recorded")
    pur = of("pursuit")
    small = [pur[1].path(i * pur[1].duration / 1200) for i in range(1200)] if len(pur) == 2 else [(99.0, 99.0)]
    check(len(pur) == 2 and near(pur[0].duration, 20) and near(pur[1].duration, 12)
          and all(abs(y) <= 8 + 1e-9 and abs(p) <= 7 + 1e-9 for y, p in small)
          and max(abs(y) for y, _ in small) > 7 and max(abs(p) for _, p in small) > 6
          and sum(1 for y, p in small if 3 <= math.hypot(y, p) <= 8) > 480,
          "the moving dot twice: 20 s over the grid, then 12 s within +-8 by +-7 deg, over 40 % of it 3-8 deg from the "
          "centre")

    def first(pred):
        return next(i for i, s in enumerate(steps) if pred(s))

    def last(pred):
        return max(i for i, s in enumerate(steps) if pred(s))

    check(last(lambda s: s.phase == "grid") < first(lambda s: s.phase == "grid_edge")
          and last(lambda s: s.phase == "grid_edge") < first(lambda s: s.phase == "grid_inner")
          and last(lambda s: s.phase == "grid_inner") < first(lambda s: s.phase == "pursuit")
          and first(lambda s: s.phase == "pursuit") < first(lambda s: s.kind == "eyelid")
          and first(lambda s: s.phase == "grid_check") > last(lambda s: s.kind in ("eyelid", "ramp"))
          and steps[-1].phase == "done",
          "in order: the dots, the outer dots, the dots near the centre, the moving dot, the eyelid prompts, the check dots, "
          "done")

    winks = of("wink_left") + of("wink_right")
    check(len(of("wink_left")) == 2 and len(of("wink_right")) == 2
          and all(near(s.settle, 2.0) and near(s.duration, 6.5) for s in winks)
          and all(near(s.settle, 3.0) and near(s.duration, 6.5) for s in of("closed") + of("half_closed")),
          "winks: two per side, 2.0 s to get ready and 4.5 s recorded (the other holds 3.0 s and 3.5 s)")
    wl, wr = of("wink_left")[0].labels_at(4), of("wink_right")[0].labels_at(4)
    check(wl["openness_l"] == 0 and wl["openness_r"] == 1 and wl["gaze_valid_l"] == 0 and wl["gaze_valid_r"] == 1
          and wr["openness_r"] == 0 and wr["openness_l"] == 1 and wr["gaze_valid_r"] == 0 and wr["gaze_valid_l"] == 1,
          "a wink's labels: the closed eye 0 with no gaze, the open eye 1 with its gaze")

    sq, wd = of("squint"), of("wide")
    sq_at = [(0.0, 0.0), (-25.0, 0.0), (25.0, 0.0), (0.0, 20.0), (0.0, -20.0)]

    def sq_ok(s):
        lab = s.labels_at(s.settle + 1)
        return (lab["openness_l"] == 0.6 and lab["openness_r"] == 0.6 and lab["squint"] == 1
                and lab["gaze_valid_l"] == 0 and lab["gaze_valid_r"] == 0)

    check(len(sq) == 5 and all(sq_ok(s) for s in sq) and all(any(at(s, *t) for s in sq) for t in sq_at)
          and [tuple(t) for t in P.squint_wide_targets(P.FACET_RECORDER)] == sq_at,
          "squint holds at the centre and the grid's edges: squint 1, openness 0.6 and no gaze written into the step")

    def wd_ok(s):
        lab = s.labels_at(s.settle + 1)
        return lab["wide"] == 1 and lab["openness_l"] == 1 and lab["gaze_valid_l"] == 1

    check(len(wd) == 5 and all(wd_ok(s) for s in wd) and all(any(at(s, *t) for s in wd) for t in sq_at),
          "wide holds at the centre and the grid's edges: wide 1, open, with its gaze")

    def ramp_ok(s):
        r = s.duration - s.settle
        a, q, m, z = (s.labels_at(s.settle), s.labels_at(s.settle + r / 4), s.labels_at(s.settle + r / 2),
                      s.labels_at(s.duration))
        return (a["squint"] == 0 and a["openness_l"] == 1 and a["openness_r"] == 1 and near(q["squint"], 0.5)
                and near(q["openness_l"], 0.8) and near(q["openness_r"], 0.8) and m["squint"] == 1
                and m["openness_l"] == 0.6 and m["openness_r"] == 0.6 and z["squint"] == 0 and z["openness_l"] == 1
                and a["gaze_valid_l"] == 0 and m["gaze_valid_r"] == 0 and s.beeps_at == [0.5]
                and s.say_mid == "Now slowly relax.")

    sr = of("slow_squint")
    check(len(sr) == 3 and all(ramp_ok(s) for s in sr) and all(any(at(s, y, 0) for s in sr) for y in (0.0, -15.0, 15.0)),
          "squint harder, then relax, at the centre and +-15 deg: squint 0 -> 1 -> 0, openness 1 -> 0.6 -> 1, no gaze")

    bn = of("blink_natural")
    check(len(of("closed")) == 2 and len(of("half_closed")) == 2 and len(of("closed_tight")) == 1 and len(bn) == 3
          and all(any(at(s, y, 0) for s in bn) for y in (0.0, -20.0, 20.0))
          and of("closed")[0].labels_at(4)["openness_l"] == 0 and of("half_closed")[0].labels_at(4)["openness_r"] == 0.5,
          "two closed and two half-closed holds, one tight; normal blinking at the centre and at +-20 deg")
    mid = of("lid_75") + of("half_closed") + of("lid_25")
    check(len(of("lid_75")) == 1 and len(of("lid_25")) == 1 and of("lid_75")[0].labels_at(4)["openness_l"] == 0.75
          and of("lid_25")[0].labels_at(4)["openness_r"] == 0.25 and all(s.lid_guide for s in mid)
          and len(of("slow_blink")) == 1 and of("slow_blink")[0].lid_guide and not of("closed")[0].lid_guide
          and not of("slow_squint")[0].lid_guide,
          "in-between holds with the eyelid picture (three-quarters, two half, a quarter); the slow blink is guided too")

    idx = {}
    for i, s in enumerate(steps):
        idx.setdefault(s.phase if s.kind != "eyelid" and s.kind != "ramp" else s.kind, i)
    no_two = all(not (steps[i].kind == "message" and steps[i - 1].kind == "message") for i in range(1, len(steps)))
    check(steps[0].phase == "intro" and near(steps[0].duration, P.INTRO_S) and len(breaks) == 9 and no_two
          and all(not s.record and near(s.duration, P.BREAK_S) for s in breaks[1:])
          and steps[idx["grid"] + 18].kind == "message" and steps[idx["grid_edge"] - 1].kind == "message"
          and steps[idx["grid_inner"] - 1].kind == "message"
          and steps[idx["pursuit"] - 1].kind == "message" and steps[idx["eyelid"] - 1].kind == "message"
          and steps[idx["ramp"] - 1].kind == "message" and steps[idx["grid_check"] - 1].kind == "message",
          "a timed start and 8 timed breaks, never two in a row: halfway through the dots, before the outer dots, the "
          "dots near the centre, the moving dot, the eyelid holds, halfway through them, the slow movements and the "
          "check dots")

    phases = {s.phase for s in steps if s.record}
    check(phases <= set(PHASES) and phases <= set(P.NICE),
          "every recorded phase is one facet_eye.data knows, with a readable name")
    check(LABEL_VERSION == 2, "the labelled protocol is label_version 2, as facet_eye.data reads it")
    return total


def guided_steps():
    rc = dict(P.FACET_RECORDER)
    h75, h50, h25 = (P.lid_hold(3.0, 3.0, lv) for lv in (0.75, 0.5, 0.25))
    plain = P.eyelid_hold(3.0, 3.0, "open_relaxed", "Eyes relaxed and open. Look at the dot.", 1, 1, beep=False)
    check(h75.labels_at(4)["gaze_valid_l"] == 1 and h25.labels_at(4)["gaze_valid_l"] == 0
          and h25.guide_level(0) == 0.25 and h75.guide_level(5) == 0.75 and P.guide_level(h50, 1) == 0.5
          and plain.guide_level(4) is None and "three-quarters open" in h75.text
          and (h75.phase, h50.phase, h25.phase) == ("lid_75", "half_closed", "lid_25"),
          "a three-quarters hold keeps its gaze, a quarter hold has none; the picture shows the level from the start; "
          "plain holds have no picture")

    ramp = P.slow_blink(3.0, rc["ramp_seconds"])
    tones, beeped = [], set()
    t = 0.0
    while t < ramp.duration:
        P.guide_ticks(ramp, t, beeped, lambda hz, ms: tones.append((hz, ms)))
        t += 0.05
    hz = [h for h, _ in tones]
    low = hz.index(min(hz))
    falls = all(hz[i] <= hz[i - 1] for i in range(1, low + 1))
    rises = all(hz[i] >= hz[i - 1] for i in range(low + 1, len(hz)))
    check(len(hz) == round(rc["ramp_seconds"] / P.GUIDE_TICK_S) and hz[0] == P.GUIDE_TONE_OPEN_HZ
          and min(hz) <= P.GUIDE_TONE_SHUT_HZ + 70 and falls and rises and all(ms == 50 for _, ms in tones)
          and near(ramp.guide_level(ramp.settle + rc["ramp_seconds"] / 4), 0.5) and ramp.guide_level(0) == 1,
          f"the slow blink ticks every 0.25 s ({len(hz)} ticks), {hz[0]} Hz open down to {min(hz)} Hz shut and back up; "
          "the picture is half shut a quarter of the way in")
    none = set()
    P.guide_ticks(h50, 4.0, none, lambda hz, ms: tones.append(hz))
    check(not none, "a held level has the picture but no ticking tone")


def quick_session(full_total):
    rc = dict(P.FACET_RECORDER)
    quick = P.build_protocol(rc, quick=True, rng=random.Random(2))
    qe = [s for s in quick if s.kind in ("eyelid", "ramp")]
    count = lambda ph: sum(1 for s in quick if s.phase == ph)  # noqa: E731
    total = P.total_seconds(quick)
    check(count("grid") == 9 and count("grid_edge") == 8 and count("grid_inner") == 8 and count("grid_check") == 9
          and len(qe) == 16 and len({s.phase for s in qe}) == 16 and total < full_total / 2,
          f"the short test session: a 3x3 grid, its 8 outer dots and 8 dots near the centre, one of each of the 16 "
          f"eyelid prompts ({total:.0f} s)")


def topups():
    rc = dict(P.FACET_RECORDER)

    def no_two(steps):
        return all(not (steps[i].kind == "message" and steps[i - 1].kind == "message") for i in range(1, len(steps)))

    t1 = P.build_topup(rc, ["grid_edge", "wink_left"], random.Random(3))
    c1 = lambda ph: sum(1 for s in t1 if s.phase == ph)  # noqa: E731
    check(c1("grid_edge") == 20 and not any(s.phase in ("grid", "grid_inner") or s.kind == "pursuit" for s in t1)
          and c1("wink_left") == 2
          and c1("wink_right") == 0 and c1("open_relaxed") == 1 and c1("grid_check") == 9
          and t1[0].text.startswith("Top-up session: looking far out, left wink.") and no_two(t1),
          "top-up for weak outer dots and left winks: the 20 outer dots again, both left winks, a relaxed hold, the check dots")
    t2 = P.build_topup(rc, ["grid", "squint", "closed", "brow_up"], random.Random(4))
    c2 = lambda ph: sum(1 for s in t2 if s.phase == ph)  # noqa: E731
    check(c2("grid") == 20 and c2("grid_inner") == 16 and sum(1 for s in t2 if s.kind == "pursuit") == 2
          and c2("grid_edge") == 0 and c2("squint") == 5 and c2("closed") == 2
          and not any(s.phase.startswith("brow") for s in t2) and no_two(t2),
          "top-up for weak gaze, squint and closed eyes (eyebrow prompts off): a 5x4 grid, the dots near the centre, "
          "both moving dots, the five squints, both closed holds")
    t3 = P.build_topup(rc, [], random.Random(5))
    c3 = lambda ph: sum(1 for s in t3 if s.phase == ph)  # noqa: E731
    check(c3("grid") == 20 and c3("squint") == 5 and c3("wide") == 5, "top-up with nothing weak: gaze, squint and wide")
    brows = P.build_protocol(dict(rc, brow_prompts=True), rng=random.Random(6))
    phases = {s.phase for s in brows if s.record}
    check({"brow_up", "brow_down", "slow_brow"} <= phases <= set(PHASES)
          and all({s.phase for s in t if s.record} <= set(PHASES) for t in (t1, t2, t3)),
          "with eyebrow prompts on, and in every top-up, the phases are all ones facet_eye.data knows")


def main():
    print("Recording script:")
    total = full_session()
    guided_steps()
    quick_session(total)
    topups()
    print("All protocol checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
