"""Checks for Mark your pupils (eyetrack/marks.py, eyetrack/marker_window.py): labels_manual.json (round trip, unknown keys,
old files, atomic write, broken JSON), the iris fit, the frames picked from a recording, Hardest first, the hints, the marking
session, that facet_eye's trainer reads the marks, and a hidden marking window on a synthetic recording (its canvas saved to
%TEMP%\\dae-port\\marker-window.png).

Ported from Facet's eye tracking (tests/AppTests/PupilMarkerTests.cs). License: GPL-3.0.
"""
import datetime as dt
import json
import math
import os
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from eyetrack import marks as mk  # noqa: E402

FACET_TOOLS = ROOT.parent / "FacetV2" / "CrystalNative" / "payload" / "eye" / "tools"
if (ROOT / "facet_eye" / "data.py").exists():
    from facet_eye import data as fe_data  # noqa: E402
    FACET_EYE_FROM = str(ROOT / "facet_eye")
else:
    sys.path.insert(0, str(FACET_TOOLS))
    from facet_eye import data as fe_data  # noqa: E402
    FACET_EYE_FROM = str(FACET_TOOLS / "facet_eye")

SANDBOX = Path(tempfile.mkdtemp(prefix="dae-marks-"))


def check(ok, what):
    assert ok, what
    print("  ok  " + what)


# ------------------------------------------------------------------ labels_manual.json
def labels_file():
    d = SANDBOX / "labels" / "rec"
    d.mkdir(parents=True)
    lab = mk.ManualLabels.load(d)
    check(not lab.marks and lab.load_error is None and not lab.path.exists(), "no file yet: no marks, nothing written by loading")
    lab.set(mk.ManualMark(123, "left", 12, pupil=[101.254, 88.5], iris_r=18.5, lid_top=[100.0, 60.0], lid_bottom=[99.0, 120.25],
                          time="2026-12-12T12:00:00Z"))
    lab.set(mk.ManualMark(124, "right", 12, mk.CLOSED, time="2026-12-12T12:00:01Z"))
    lab.set(mk.ManualMark(125, "left", 13, mk.NOT_VISIBLE, pupil=[1.0, 2.0], time="2026-12-12T12:00:02Z"))
    lab.set(mk.ManualMark(123, "right", 12, pupil=[50.0, 60.0], time="2026-12-12T12:00:03Z"))
    lab.save()
    j = json.loads(lab.path.read_text(encoding="utf-8"))
    f0, f1, f2 = j["frames"][0], j["frames"][1], j["frames"][2]
    check(j["version"] == 1 and len(j["frames"]) == 4 and f0["frame_id"] == 123 and f0["eye"] == "left" and f0["step_index"] == 12
          and f0["state"] == "visible" and f0["pupil"][0] == 101.25 and f0["iris_r"] == 18.5 and len(f0["lid_top"]) == 2
          and f0["by"] == "user" and f0["time"] == "2026-12-12T12:00:00Z" and f1["state"] == "closed" and f1["pupil"] is None
          and f1["iris_r"] is None and "lid_top" not in f1 and f1["iris_points"] is None and f1["iris"] is None
          and f1["eye_outline"] is None and f2["pupil"] is None,
          "the file as Facet writes it: version 1, frames with frame_id, eye, step_index, state, pupil (null unless visible), "
          "iris_r, iris_points, iris, eye_outline, by, time; lid points only where a frame has them; pupil to 0.01 px")
    text = lab.path.read_text(encoding="utf-8")
    check(text.startswith('{"version": 1, "frames": [\n  {"frame_id":123,"eye":"left"') and text.endswith("\n]}\n"),
          "one frame per line, Facet's spacing")
    back = mk.ManualLabels.load(d)
    a, b, c, e = back.get(123, "left"), back.get(124, "right"), back.get(125, "left"), back.get(123, "right")
    check(back.load_error is None and len(back.marks) == 4 and a.pupil == [101.25, 88.5] and a.iris_r == 18.5 and a.lid_top[1] == 60
          and a.lid_bottom[1] == 120.25 and a.step_index == 12 and b.state == mk.CLOSED and b.pupil is None
          and c.state == mk.NOT_VISIBLE and c.pupil is None and e.pupil[0] == 50 and e.iris_r is None and back.get(124, "left") is None,
          "round trip: every field back, the same frame per eye kept apart, closed and not visible without a pupil")

    lab.path.write_text('{"version": 1, "source": "x", "frames": [{"frame_id": 7, "eye": "left", "step_index": 1, "state": "visible", '
                        '"pupil": [1.5, 2.5], "iris_r": null, "lid_top": null, "lid_bottom": null, "by": "user", "time": "t", "note": "kept"},'
                        ' {"frame_id": 8, "eye": "middle", "state": "visible"}]}', encoding="utf-8")
    extra = mk.ManualLabels.load(d)
    extra.set(mk.ManualMark(9, "right", state=mk.CLOSED))
    extra.save()
    text = lab.path.read_text(encoding="utf-8")
    check(len(extra.marks) == 2 and '"note":"kept"' in text and '"source": "x"' in text and "middle" not in text,
          "unknown keys of a frame and of the file are kept; a frame with an unknown eye is left out")

    sd = SANDBOX / "labels" / "shapes"
    sd.mkdir(parents=True)
    shapes = mk.ManualLabels.load(sd)
    fit = mk.IrisFit(100.123, 90.456, 24.004, 18.016, 20.004, True)
    shapes.set(mk.ManualMark(1, "left", pupil=[100.0, 90.0], iris_points=[[80.111, 90.0], [100.0, 70.0], [120.0, 90.0], [99.0, 108.0], [85.0, 80.0]],
                             iris=fit, iris_r=fit.mean_r, outline=[[50.0, 90.0], [100.0, 55.0], [150.0, 90.0], [100.0, 125.0]], outline_closed=True))
    shapes.set(mk.ManualMark(2, "left", iris_points=[[1.0, 2.0]], outline=[[10.0, 10.0], [20.0, 5.0]]))
    shapes.save()
    sj = json.loads(shapes.path.read_text(encoding="utf-8"))["frames"]
    s0, s1 = sj[0], sj[1]
    keys = (len(s0["iris_points"]) == 5 and s0["iris_points"][0][0] == 80.11 and s0["iris"] == {"cx": 100.12, "cy": 90.46, "rx": 24, "ry": 18.02, "angle_deg": 20}
            and s0["iris_r"] == 21.01 and len(s0["eye_outline"]) == 4 and "eye_outline_open" not in s0 and s1["eye_outline"] is None
            and len(s1["eye_outline_open"]) == 2 and s1["state"] == "visible" and s1["pupil"] is None)
    sb = mk.ManualLabels.load(sd)
    r0, r1 = sb.get(1, "left"), sb.get(2, "left")
    check(keys and len(r0.iris_points) == 5 and r0.iris.rx == 24 and r0.iris.angle_deg == 20 and r0.iris.ellipse and r0.outline_closed
          and len(r0.outline) == 4 and r0.outline[1][1] == 55 and r1 is not None and not r1.outline_closed and len(r1.outline) == 2
          and r1.pupil is None and not r1.done and r0.done,
          "shapes round trip: iris_points, iris {cx, cy, rx, ry, angle_deg}, iris_r their mean, eye_outline when closed, an open "
          "outline kept as eye_outline_open; a frame with shapes but no pupil is kept and doesn't count as marked")
    shapes.path.write_text('{"version": 1, "frames": [{"frame_id": 5, "eye": "right", "step_index": 2, "state": "visible", "pupil": [60, 70], '
                           '"iris_r": 17.5, "lid_top": [61, 40], "lid_bottom": [62, 98], "by": "user", "time": "t", "zoom_hint": 3}]}', encoding="utf-8")
    old = mk.ManualLabels.load(sd)
    om = old.get(5, "right")
    old.set(mk.ManualMark(6, "right", state=mk.CLOSED))
    old.save()
    text = shapes.path.read_text(encoding="utf-8")
    check(old.load_error is None and om.lid_top[1] == 40 and om.lid_bottom[1] == 98 and om.iris_r == 17.5 and not om.iris_points
          and om.iris is None and not om.outline and '"lid_top":[61,40]' in text and '"zoom_hint":3' in text,
          "a file from before the shapes: lid points read and written back, iris_r kept, unknown keys kept")

    # atomic: a reader reading as the file is rewritten never sees half a file, and no temporary file is left
    big = mk.ManualLabels.load(d)
    stop, partial, reads = threading.Event(), [0], [0]

    def reader():
        while not stop.is_set():
            r = mk.ManualLabels.load(d)
            reads[0] += 1
            if r.load_error is not None and "Permission" not in r.load_error:
                partial[0] += 1
    t = threading.Thread(target=reader)
    t.start()
    for i in range(150):
        big.set(mk.ManualMark(1000 + i, "left" if i % 2 == 0 else "right", i, pupil=[i * 0.5, 100 - i * 0.25], iris_r=10 + i % 7, time="t"))
        big.save()
    stop.set()
    t.join()
    check(partial[0] == 0 and reads[0] > 10 and len(mk.ManualLabels.load(d).marks) == len(big.marks)
          and not Path(str(lab.path) + ".tmp").exists(),
          f"atomic write: 150 saves while another thread reads {reads[0]} times, never a partial file, no .tmp left")
    before = lab.path.read_text(encoding="utf-8")
    os.mkdir(str(lab.path) + ".tmp")
    big.set(mk.ManualMark(99999, "left", state=mk.CLOSED))
    threw = False
    try:
        big.save()
    except OSError:
        threw = True
    os.rmdir(str(lab.path) + ".tmp")
    check(threw and lab.path.read_text(encoding="utf-8") == before, "a save that fails raises and leaves the old file whole")
    lab.path.write_text('{"version": 1, "frames": [', encoding="utf-8")
    broken = mk.ManualLabels.load(d)
    check(broken.load_error is not None and not broken.marks, f"a file that isn't JSON: no marks, the reason given ({broken.load_error})")


# ------------------------------------------------------------------ the iris fit
def iris_arc(truth, from_deg, to_deg, n, noise=0.0):
    out = []
    for i in range(n):
        x, y = truth.at(math.radians(from_deg + (to_deg - from_deg) * i / (n - 1)))
        k = noise * (i * 4 % 5 - 2) / 2.0
        dx, dy = x - truth.cx, y - truth.cy
        d = math.hypot(dx, dy)
        out.append([x + dx / d * k, y + dy / d * k])
    return out


def iris_gap(a, b):
    return max(abs(b.distance(*a.at(i * math.pi / 36))) for i in range(72))


def iris_fit():
    circle = mk.IrisFit(100, 90, 22, 22)
    arc = iris_arc(circle, 210, 330, 6, 0.1)
    c, ci = mk.fit_circle(arc), mk.fit_iris(arc, 200, 200)
    err = max(math.hypot(c.cx - 100, c.cy - 90), abs(c.rx - 22))
    check(err < 0.5 and ci is not None and not ci.ellipse and ci.cx == c.cx and ci.rx == c.rx,
          f"circle from 6 points on a 120° arc (±0.1 px): within {err:.3f} px; fit_iris keeps the circle")
    exact3 = mk.fit_iris(iris_arc(circle, 210, 330, 3), 200, 200)
    check(exact3 is not None and iris_gap(circle, exact3) < 1e-6, "3 points: the circle through them")
    ellipse = mk.IrisFit(100, 90, 24, 18, 20)
    earc = iris_arc(ellipse, 160, 280, 7)
    e, ei = mk.fit_ellipse(earc), mk.fit_iris(earc, 200, 200)
    major, minor = max(e.rx, e.ry), min(e.rx, e.ry)
    major_angle = e.angle_deg if e.rx >= e.ry else e.angle_deg + 90
    ang_err = abs(((major_angle - 20) % 180 + 270) % 180 - 90)
    check(abs(e.cx - 100) < .5 and abs(e.cy - 90) < .5 and abs(major - 24) < .5 and abs(minor - 18) < .5 and ang_err < 1
          and iris_gap(ellipse, e) < .5 and ei is not None and ei.ellipse and iris_gap(ellipse, ei) < .5,
          f"ellipse from 7 points on a 120° arc: radii {major:.2f} x {minor:.2f} at {major_angle:.2f}°; fit_iris picks it")
    noisy = iris_arc(circle, 210, 330, 9, 1.0)
    ni = mk.fit_iris(noisy, 200, 200)
    check(ni is not None and not ni.ellipse, "9 clicks on a 120° arc with ±1 px error: the circle is kept")
    line = [[50.0 + 10 * i, 40.0 + 5 * i] for i in range(6)]
    tiny = iris_arc(mk.IrisFit(50, 50, 1.5, 1.5), 0, 240, 5)
    huge = iris_arc(mk.IrisFit(100, 300, 220, 220), 250, 290, 6)
    same = [[80.0, 80.0]] * 4
    check(mk.fit_iris(line, 200, 200) is None and mk.fit_iris(arc[:2], 200, 200) is None and mk.fit_iris(tiny, 200, 200) is None
          and mk.fit_iris(huge, 200, 200) is None and mk.fit_iris(same, 200, 200) is None and mk.collinear(line),
          "degenerate points give no iris: a line, 2 points, one point 4 times, radius under 2 px, over half the image")
    check("points don't fit a circle yet" in mk.tool_status(mk.ManualMark(iris_points=line), mk.IRIS), "the status says so")
    outline = [[50.0, 90.0], [100.0, 60.0], [150.0, 90.0], [100.0, 115.0]]
    check(mk.inside(outline, 100, 90) and not mk.inside(outline, 100, 50) and not mk.inside(outline, 100, 120)
          and not mk.inside(outline[:2], 100, 90), "the eye outline: inside the opening, outside above and below")


# ------------------------------------------------------------------ a synthetic recording
HEADER = ["frame_id", "eye", "byte_offset", "byte_len", "stream_seq", "t_session", "step_index", "kind", "phase", "settle",
          "target_yaw_deg", "target_pitch_deg"]


def eye_jpeg(x, y):
    """A grey 200x200 eye-like JPEG with a dark pupil centred on pixel (x, y)."""
    img = np.full((200, 200), 130, np.uint8)
    cv2.circle(img, (x, y), 22, 95, -1)
    cv2.circle(img, (x, y), 8, 25, -1)
    return cv2.imencode(".jpg", img)[1].tobytes()


def pupil_of(fid):
    return 60 + fid % 40, 70 + fid % 30


def synthetic_recording(folder, steps):
    """steps: (step, kind, phase, settle rows, rows after the settle); both eyes per moment, 0.1 s apart."""
    folder.mkdir(parents=True)
    rows, fid, t = [], 0, 0.0
    off = {"left": 0, "right": 0}
    with open(folder / "left.bin", "wb") as fl, open(folder / "right.bin", "wb") as fr:
        for step, kind, phase, settle, after in steps:
            for i in range(settle + after):
                for eye in ("left", "right"):
                    b = eye_jpeg(*pupil_of(fid))
                    (fl if eye == "left" else fr).write(b)
                    rows.append([fid, eye, off[eye], len(b), 1000 + len(rows) // 2, f"{t:.5f}", step, kind, phase,
                                 "1" if i < settle else "0", 5 * step - 10, 2.5])
                    off[eye] += len(b)
                    fid += 1
                t += 0.1
    with open(folder / "labels.csv", "w", encoding="utf-8", newline="") as f:
        f.write(",".join(HEADER) + "\r\n")
        for r in rows:
            f.write(",".join(str(v) for v in r) + "\r\n")
    (folder / "meta.json").write_text(json.dumps({"ended": "now", "ipd_mm": 64, "config": {}}), encoding="utf-8")


def frame_picker():
    d = SANDBOX / "picker" / "synthetic"
    synthetic_recording(d, [(1, "fixation", "grid", 2, 5), (2, "fixation", "grid_check", 3, 4), (3, "eyelid", "squint", 2, 6),
                            (4, "pursuit", "pursuit", 1, 10), (5, "eyelid", "wink_left", 2, 6), (6, "eyelid", "closed", 2, 2),
                            (7, "fixation", "grid", 3, 0), (8, "fixation", "grid_edge", 0, 1), (9, "eyelid", "look_up_open", 2, 3)])
    rows = mk.read_labels(d)
    items = mk.pick(rows)

    def after(step, eye):
        return sorted((r for r in rows if r.step_index == step and r.eye == eye and not r.settle), key=lambda r: r.t)
    fix_ok = all(len(mine) == 1 and mine[0].kind == mk.FIXATION and mine[0].frame is after(s, e)[len(after(s, e)) // 2]
                 for s in (1, 2, 8, 9) for e in (0, 1)
                 for mine in [[i for i in items if i.frame.step_index == s and i.frame.eye == e]])
    pursuit_l = [i.frame for i in items if i.frame.step_index == 4 and i.frame.eye == 0]
    pa = after(4, 0)
    extras_ok = (pursuit_l == [pa[0], pa[5]] and sum(i.frame.step_index == 5 for i in items) == 6
                 and sum(i.frame.step_index == 6 for i in items) == 4
                 and all(i.kind == mk.WINK for i in items if i.frame.step_index == 5)
                 and all(i.kind == mk.CLOSED_KIND for i in items if i.frame.step_index == 6))
    check(len(rows) == 2 * (7 + 7 + 8 + 11 + 8 + 4 + 3 + 1 + 5) and fix_ok and extras_ok and not any(i.frame.settle for i in items)
          and not any(i.frame.step_index in (3, 7) for i in items) and len(items) == 8 + 4 + 6 + 4,
          f"picker: the middle frame after the settle per fixation prompt and eye, pursuit frames 0.5 s apart, 3 per wink, "
          f"all of a short closed prompt, never a settle frame, squint and settle-only dots left out ({len(items)} frames)")
    keys = [(i.frame.step_index, i.frame.eye) for i in items]
    check(keys == sorted(keys), "recording order: by prompt, the left eye's frames first")
    with_images = mk.SessionImages(d)
    try:
        g = with_images.gray(items[0].frame)
        check(g is not None and g.shape == (200, 200), "every picked frame decodes (200 x 200)")
    finally:
        with_images.close()


class FakeModel:
    """A model whose answer for a frame is set by the test (the contract's Predictor shape)."""
    ready = True

    def __init__(self, answer, meta=None):
        self.answer, self.calls, self.meta = answer, 0, meta or {}

    def predict(self, frames):
        self.calls += 1
        return {e: r for e, g in frames.items() if g is not None for r in [self.answer(g, e)] if r is not None}

    def input_to_camera(self, eye, u, v, w, h):
        return u * w, v * h


def hardest_first():
    spec = [("A", mk.FIXATION, 0.0, 1.0, -5.0), ("B", mk.FIXATION, 10.0, 10.0, -1.0), ("C", mk.FIXATION, 0.0, 8.0, -4.0),
            ("D", mk.WINK, 0.0, 30.0, -3.0), ("E", mk.FIXATION, 0.0, math.nan, 0.0), ("F", mk.PURSUIT, 5.0, 8.0, -6.0)]
    items = [mk.MarkItem(mk.SessionFrame(i, i % 2, target_yaw=s[2], target_pitch=0.0), s[1]) for i, s in enumerate(spec)]

    def answer(g, e):
        s = spec[int(g[0, 0])]
        return None if math.isnan(s[3]) else {"yaw": s[3], "pitch": 0.0, "logvar": s[4], "pupil": None}
    model, progress = FakeModel(answer), [0]
    order = mk.hardest_first(items, lambda f: np.full((1, 1), f.frame_id, np.uint8), model, None, lambda n: progress.__setitem__(0, n))
    names = "".join(spec[i.frame.frame_id][0] for i in order)
    check(names == "ECBDFA" and progress[0] == 6 and model.calls == 6 and order[0].hardness == 2 and abs(items[2].gaze_err_deg - 8) < 1e-9
          and math.isnan(items[3].gaze_err_deg) and abs(items[0].hardness - 1 / 3) < 1e-9,
          f"Hardest first: no eye first, then the higher rank of log variance and gaze error, ties by the larger error: {names}")
    ev = threading.Event()
    ev.set()
    try:
        mk.hardest_first(items, lambda f: np.zeros((1, 1), np.uint8), model, ev)
        cancelled = False
    except mk.Cancelled:
        cancelled = True
    check(cancelled, "Hardest first stops when cancelled")


def hints():
    g = cv2.imdecode(np.frombuffer(eye_jpeg(80, 90), np.uint8), cv2.IMREAD_GRAYSCALE)
    fh = mk.finder_hint(g, False, None)
    check(fh.has and math.hypot(fh.x - 80.5, fh.y - 90.5) < 2.5 and 4 < fh.r < 13,
          f"image finder hint: the pupil at ({fh.x:.1f}, {fh.y:.1f}) r {fh.r:.1f} for one drawn at (80.5, 90.5) r 8, sure {fh.confidence:.2f}")
    v3 = FakeModel(lambda gg, e: None, {"format": "facet-eye", "version": 3, "input_size": 64,
                                       "crop": {"left": [0.1, 0.2, 0.9, 0.9], "right": [0.0, 0.0, 1.0, 1.0]}})
    fc = mk.finder_hint(g, False, v3)
    check(fc.has and math.hypot(fc.x - 80.5, fc.y - 90.5) < 3, f"... through a v3 model's crop, mapped back to camera pixels ({fc.x:.1f}, {fc.y:.1f})")
    m = FakeModel(lambda gg, e: {"yaw": 0, "pitch": 0, "logvar": 0, "pupil": (0.3, 0.4, 0.2) if e == "right" else None})
    mh, ml = mk.model_hint(g, True, m), mk.model_hint(g, False, m)
    check(mh.has and abs(mh.x - 60) < 1e-9 and abs(mh.y - 80) < 1e-9 and mh.confidence == 0.2 and not ml.has
          and not mk.model_hint(g, False, None).has,
          "model hint: the model's pupil through input_to_camera, its visibility; none without the pupil output or a model")


def mark_session():
    d = SANDBOX / "session" / "rec"
    synthetic_recording(d, [(1, "fixation", "grid", 1, 3), (2, "fixation", "grid", 1, 3), (3, "eyelid", "closed", 1, 3)])
    items = mk.pick(mk.read_labels(d))
    s = mk.MarkSession(d, items)
    s.clock = lambda: dt.datetime(2026, 12, 12, 12, 0, 0, tzinfo=dt.timezone.utc)
    s.image_w = s.image_h = 200
    check(s.index == 0 and s.progress_text == f"0 of {len(items)} marked", "opens at the first frame")
    s.mark_pupil(50.25, 60.5)
    m = s.current_mark
    check(m.pupil == [50.25, 60.5] and m.time == "2026-12-12T12:00:00Z" and s.marked == 1 and s.labels.path.exists(),
          "a pupil marks the frame and is saved at once")
    for p in iris_arc(mk.IrisFit(50, 60, 20, 20), 200, 340, 5):
        s.add_point(mk.IRIS, *p)
    check(s.current_mark.iris is not None and abs(s.current_mark.iris_r - 20) < 0.01, "iris points fit, iris_r is their radius")
    for p in ([20, 60], [50, 40], [80, 60]):
        s.add_point(mk.LIDS, *p)
    check(s.close_outline() and s.current_mark.outline_closed, "the outline closes from 3 points")
    s.next()
    check(s.copy_from_previous() is None, "K: nothing to copy from the other eye")
    s.next()
    src = s.copy_from_previous()
    check(src is items[0] and len(s.current_mark.iris_points) == 5 and s.current_mark.outline_closed and s.current_mark.pupil is None,
          "K copies the iris and outline of the previous frame of this eye, the pupil stays unmarked")
    s.mark_state(mk.NOT_VISIBLE)
    check(s.labels.get(items[2].frame.frame_id, items[2].frame.eye_name).state == mk.NOT_VISIBLE and s.index == 3,
          "N: not visible, then the next frame")
    check(s.undo() and s.index == 2 and s.current_mark.state == mk.VISIBLE, "undo takes the change back and shows its frame")
    check(s.remove_last_point(mk.IRIS) and len(s.current_mark.iris_points) == 4, "Backspace removes the tool's last point")
    check(s.clear_shape(mk.LIDS) and not s.current_mark.outline, "Delete clears the tool's shape")
    again = mk.MarkSession(d, mk.pick(mk.read_labels(d)))
    check(again.index == 1, "reopened: the first unmarked frame after the last marked one")
    # facet_eye's trainer reads the marks marks.py writes
    marks = fe_data.read_marks(d / mk.FILE_NAME)
    f0 = items[0].frame
    check(marks.get((f0.frame_id, "left")) == {"state": "visible", "pupil": (50.25, 60.5), "iris_r": 20.0}
          and (items[2].frame.frame_id, items[2].frame.eye_name) not in marks,
          f"facet_eye.data.read_marks (from {FACET_EYE_FROM}) reads the marks: the pupil and iris_r; a frame with shapes only is skipped")
    s.go(len(items) - 1)
    s.mark_state(mk.CLOSED)
    marks = fe_data.read_marks(d / mk.FILE_NAME)
    lf = items[-1].frame
    check(marks.get((lf.frame_id, lf.eye_name)) == {"state": "closed", "pupil": None, "iris_r": None}, "... and closed marks")


# ------------------------------------------------------------------ the window (hidden)
def window():
    import tkinter as tk
    from eyetrack import marker_window as mw
    sess = SANDBOX / "ui" / "sessions"
    rec = sess / "2026-12-12_05-55-20"
    synthetic_recording(rec, [(1, "fixation", "grid", 2, 6), (2, "fixation", "grid", 2, 6), (3, "pursuit", "pursuit", 1, 9),
                              (4, "eyelid", "closed", 1, 6)])
    synthetic_recording(sess / "2026-12-11_10-00-00", [(1, "fixation", "grid", 1, 3)])
    root = tk.Tk()
    root.withdraw()
    model = FakeModel(lambda g, e: {"yaw": 0.0, "pitch": 0.0, "logvar": float(g[100, 100]) / 50,
                                    "pupil": (0.45, 0.5, 0.9)}, {"pupil_output": True})
    w = mw.open_marker_window(root, sess, lambda: model, log=lambda *_: None)
    try:
        w.withdraw()
        check(mw.open_marker_window(root, sess, None) is w, "one window at a time")
        w.model_loaded.wait(10)
        for _ in range(100):
            w.update()
            w.pump()
            if w.model_hint.has:
                break
            threading.Event().wait(0.02)
        s = w.session
        check(s is not None and s.folder == rec and len(w.session_box["values"]) == 2 and s.index == 0
              and w.progress_text.cget("text") == f"0 of {len(s.items)} marked",
              f"opens the newest recording at its first frame, \"0 of {len(s.items)} marked\"")
        check(w.finder_hint.has and w.model_hint.has, "hints: the image finder's guess and the model's pupil (" + w.hint_text.cget("text") + ")")
        vp = mw.Viewport()
        vp.set_view(600, 400)
        vp.set_image(200, 200)
        o0 = vp.to_image(100, 0)
        at = (250, 130)
        under = vp.to_image(*at)
        vp.zoom_at(*at, 3)
        vp.pan_by(-40, 25)
        under2 = vp.to_image(at[0] - 40, at[1] + 25)
        rt = vp.to_image(*vp.to_screen(123.4, 56.7))
        vp.zoom_at(*at, 100)
        check(o0 == (0, 0) and math.dist(under, under2) < 1e-9 and math.dist(rt, (123.4, 56.7)) < 1e-9 and vp.zoom == mw.MAX_ZOOM,
              "viewport: fitted and centred, zoom keeps the point under the cursor, pan moves it with the image, round trips, zoom capped at 16x")
        ri = next(i for i, it in enumerate(s.items) if it.frame.eye == 1)
        s.go(ri)
        w.zoom_at(300, 200, 2.5)
        w.pan_by(-37, 21)
        fid = s.current.frame.frame_id
        px, py = pupil_of(fid)
        target = (px + 0.5, py + 0.5)
        sx, sy = w.viewport.to_screen(*target)
        w.press_at(sx, sy)
        w.release_at(sx, sy)
        saved = fe_data.read_marks(rec / mk.FILE_NAME).get((fid, "right"))
        check(saved is not None and saved["state"] == "visible" and math.dist(saved["pupil"], target) < 0.01,
              f"a click after zooming and panning marks the camera pixel under it, saved: {saved}")
        check(w.handle_key("i") and w.tool == mk.IRIS, "I picks the iris tool")
        for p in iris_arc(mk.IrisFit(target[0], target[1], 22, 22), 200, 340, 5):
            q = w.viewport.to_screen(*p)
            w.press_at(*q)
            w.release_at(*q)
        w.handle_key("p")
        w.update()
        Path(os.environ.get("TEMP", tempfile.gettempdir()), "dae-port").mkdir(parents=True, exist_ok=True)
        png = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "dae-port" / "marker-window.png"
        w.redraw()
        w.last_render.save(png)
        check(png.exists() and s.current_mark.iris is not None, f"the canvas saved to {png}")
        w.handle_key("c")
        closed = s.labels.get(fid, "right")
        check(closed.state == mk.CLOSED and closed.pupil is None and closed.iris is None and s.index == ri + 1,
              "C marks closed (the pupil and iris go) and moves on")
        w.handle_key("a")
        check(s.labels.get(s.items[ri + 1].frame.frame_id, s.items[ri + 1].frame.eye_name) is not None or not w.finder_hint.has,
              "A takes the hint")
    finally:
        w.destroy()
        root.destroy()
    check(mw._current is None, "closed")


def main():
    for fn in (labels_file, iris_fit, frame_picker, hardest_first, hints, mark_session, window):
        print(fn.__name__)
        fn()
    print("all marks checks passed")


if __name__ == "__main__":
    main()
