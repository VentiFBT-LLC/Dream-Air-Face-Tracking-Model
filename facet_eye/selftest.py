# Dream Air Eye Tracking: toolchain self-test for the eye trainer (the trainer developed in Facet's eye tracking).
# Ported from Facet's eye tracking (payload/eye/tools/facet_eye/selftest.py); replaces eyetrack/selftest_train.py.
"""Checks the training tools end to end without a headset: writes two small synthetic recordings, trains 2 rounds,
exports, loads the model in onnxruntime, checks it against PyTorch and times it.

    python -u -m facet_eye.selftest
Prints PASS or FAIL: <why> as its last line (Build App.bat logs it); exit code 0 or 1.
"""
import csv
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

COLUMNS = ["frame_id", "eye", "byte_offset", "byte_len", "stream_seq", "t_session", "step_index", "kind", "phase", "settle",
           "target_yaw_deg", "target_pitch_deg", "openness_l", "openness_r", "squint", "wide", "brow_up", "brow_down",
           "gaze_valid_l", "gaze_valid_r"]


def fake_eye(cv2, rng, yaw, pitch, openness, right):
    """A 200x200 grey 'eye': skin, an almond opening as high as the lid is open, an iris and pupil where it looks."""
    img = np.full((200, 200), 150, np.uint8)
    img = cv2.add(img, (rng.random((200, 200)) * 20).astype(np.uint8))
    cx, cy = 70 + yaw * 1.6, 60 - pitch * 1.6
    if openness > 0.05:
        mask = np.zeros_like(img)
        cv2.ellipse(mask, (70, 60), (45, max(2, int(28 * openness))), 0, 0, 360, 255, -1)
        eye = np.full_like(img, 210)
        cv2.circle(eye, (int(cx), int(cy)), 16, 90, -1)
        cv2.circle(eye, (int(cx), int(cy)), 7, 20, -1)
        img = np.where(mask > 0, eye, img)
    cv2.line(img, (25, 60 - int(28 * openness)), (115, 60 - int(28 * openness)), 60, 2)
    return img[:, ::-1].copy() if right else img


def pupil_at(yaw, pitch, right):
    """Where fake_eye draws the pupil (the eye's own yaw), in camera pixels (a pixel's centre at +0.5), unmirrored frame."""
    x, y = int(70 + yaw * 1.6) + 0.5, int(60 - pitch * 1.6) + 0.5
    return (200.0 - x if right else x), y


BLINK_CENTRES = (30, 65, 100)   # the synthetic blinking prompt's blinks (frame of the prompt, fully shut there)


def blink_open(k):
    """The synthetic blinking prompt's openness at its frame k: shut at each BLINK_CENTRES, open 4 frames either side."""
    return min(min(abs(k - c) / 4.0, 1.0) for c in BLINK_CENTRES)


def write_session(cv2, folder, seed, off_dot=False):
    """A synthetic recording, with labels_manual.json: one visible pupil mark per grid prompt and eye, a closed mark per
    closed prompt, and a normal-blinking prompt (no openness labels) with three blinks. off_dot adds a grid prompt whose
    eye looks 20° right while its label says 20° left (the eye wasn't on the dot). Returns the true pupil per
    (frame_id, eye) for the open grid frames, the true openness per (frame_id, eye) of the blinking prompt and the
    off-dot prompt's step index (None without one)."""
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True)
    nan = float("nan")
    steps = [("grid", y, p, 1.0, 1.0, 0.0) for y in (-20, -10, 0, 10, 20) for p in (-15, 0, 15)]
    steps += [("wink_left", 0, 0, 0.0, 1.0, 0.0), ("wink_right", 0, 0, 1.0, 0.0, 0.0), ("closed", 0, 0, 0.0, 0.0, 0.0),
              ("half_closed", 0, 0, 0.5, 0.5, 0.0), ("squint", 0, 0, nan, nan, 1.0),
              ("open_relaxed", 0, 0, 1.0, 1.0, 0.0)] * 2
    steps += [("grid_check", y, p, 1.0, 1.0, 0.0) for y in (-15, 0, 15) for p in (-10, 10)]
    steps += [("blink_natural", 0, 0, nan, nan, 0.0)]
    if off_dot:
        steps += [("grid", -20, 0, 1.0, 1.0, 0.0, 20)]
    bins = {e: open(folder / f"{e}.bin", "wb") for e in ("left", "right")}
    rows, fid, t, marks, truth, blinks = [], 0, 0.0, [], {}, {}
    try:
        for si, (phase, yaw, pitch, ol, orr, sq, *drawn) in enumerate(steps, start=1):
            looks = drawn[0] if drawn else yaw
            for k in range(120 if phase == "blink_natural" else 40):
                settle = "1" if k < 8 else "0"
                for eye in ("left", "right"):
                    o = orr if eye == "right" else ol
                    shown = blink_open(k) if phase == "blink_natural" else 0.55 if np.isnan(o) else o
                    if phase == "blink_natural" and settle == "0":
                        blinks[(fid, eye)] = shown
                    jpg = cv2.imencode(".jpg", fake_eye(cv2, rng, looks if eye == "left" else -looks, pitch, shown,
                                                        eye == "right"))[1].tobytes()
                    f = bins[eye]
                    rows.append({"frame_id": fid, "eye": eye, "byte_offset": f.tell(), "byte_len": len(jpg), "stream_seq": fid // 2,
                                 "t_session": f"{t:.4f}", "step_index": si, "kind": "fixation", "phase": phase, "settle": settle,
                                 "target_yaw_deg": yaw, "target_pitch_deg": pitch,
                                 "openness_l": "" if np.isnan(ol) else ol, "openness_r": "" if np.isnan(orr) else orr,
                                 "squint": sq, "wide": 0.0, "brow_up": 0.0, "brow_down": 0.0,
                                 "gaze_valid_l": 1.0 if (np.isnan(ol) or ol >= 0.6) else 0.0,
                                 "gaze_valid_r": 1.0 if (np.isnan(orr) or orr >= 0.6) else 0.0})
                    f.write(jpg)
                    if phase in ("grid", "grid_check") and not drawn:
                        truth[(fid, eye)] = pupil_at(yaw if eye == "left" else -yaw, pitch, eye == "right")
                    if k == 20 and phase in ("grid", "grid_check", "closed") and not drawn:
                        visible = phase != "closed"
                        marks.append({"frame_id": fid, "eye": eye, "step_index": si,
                                      "state": "visible" if visible else "closed",
                                      "pupil": list(truth[(fid, eye)]) if visible else None, "iris_r": 16.0 if visible else None,
                                      "lid_top": None, "lid_bottom": None, "by": "user", "time": "2026-01-01T00:00:00Z"})
                    fid += 1
                t += 1 / 60
    finally:
        for f in bins.values():
            f.close()
    with open(folder / "labels.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    (folder / "meta.json").write_text(json.dumps({"ended": "now", "aborted": False, "topup": False, "ipd_mm": 64,
                                                  "geometry": {"distance_m": 2.0, "head_locked": True},
                                                  "config": {}}), encoding="utf-8")
    (folder / "labels_manual.json").write_text(json.dumps({"version": 1, "frames": marks}), encoding="utf-8")
    return truth, blinks, (len(steps) if off_dot else None)


def check_blinks(data, folder, truth):
    """Natural blinks are found in the images: each shut frame labelled at most 0.15, the open frames away from the blinks
    labelled open, nothing open labelled under 0.9. Returns why not, or None."""
    tg = data.Session(folder).blink_targets(data.DEFAULT_CROP)
    if len(tg) < 0.6 * len(truth):
        return f"only {len(tg)} of {len(truth)} blinking frames got an openness label"
    for k, shown in truth.items():
        v = tg.get(k)
        if shown == 0.0 and (v is None or v > 0.15):
            return f"a shut frame of a blink was labelled {v}"
        if v is not None and shown == 1.0 and v < 0.9:
            return f"an open frame was labelled {v:.2f}"
    return None


def check_marks(data, folder, truth):
    """The marks are read and spread over their prompts at the drawn pupil (within 1 px), and the labels land on the
    pupil in the network input (crop, resize, mirror; within 1.5 px). Returns why not, or None."""
    s = data.Session(folder)
    targets = s.pupil_targets()
    seen = {k: v for k, v in targets.items() if v[2] > 0.5}
    marked = sum(1 for m in s.marks.values() if m["state"] == "visible")
    if not marked or len(seen) < 0.8 * marked * 32:
        return f"{marked} pupil marks labelled only {len(seen)} frames"
    if len(targets) - len(seen) != len(s.marks) - marked:
        return "closed marks were not read"
    err = max(np.hypot(v[0] - truth[k][0], v[1] - truth[k][1]) for k, v in seen.items())
    if err > 1.0:
        return f"a spread pupil mark is {err:.1f} px off"
    X, Y, _ = s.load(112, data.DEFAULT_CROP)
    pick = np.nonzero((Y[:, data.PUP_VIS] > 0.5) & ~np.isnan(Y[:, data.PUP_X]))[0]
    ys, xs = np.mgrid[0:112, 0:112] + 0.5
    checked = 0
    for i in pick[::7]:
        dark = X[i] < 50
        if dark.sum() < 0.8 * np.pi * (7 * 112 / 136) ** 2:
            continue                      # the lid covers part of the pupil: its dark part isn't centred on it
        c = np.array([xs[dark].mean(), ys[dark].mean()])
        if np.hypot(*(c - Y[i, data.PUP_X:data.PUP_Y + 1] * 112)) > 1.5:
            return f"a pupil label is off the pupil in the network input ({c} vs {Y[i, data.PUP_X:data.PUP_Y + 1] * 112})"
        checked += 1
    if checked < 20:
        return f"only {checked} pupil labels could be checked in the network input"
    return None


def check_augment_moves_pupils(torch, F, train):
    """A bright dot through the training augmentation lands where move_pupils says (within 1.5 px)."""
    torch.manual_seed(5)
    n, s = 16, 112
    p = torch.rand(n, 2) * 0.5 + 0.25
    ys, xs = torch.meshgrid(torch.arange(s).float() + 0.5, torch.arange(s).float() + 0.5, indexing="ij")
    x = 0.2 + 0.7 * (((xs - p[:, 0, None, None] * s) ** 2 + (ys - p[:, 1, None, None] * s) ** 2) < 9).float()
    out, theta = train.augment(torch, F, x.unsqueeze(1), 1.0)
    moved = train.move_pupils(torch, p, theta) * s
    for i in range(n):
        img = out[i, 0]
        wgt = (img - img.median()).clamp_min(0) * (img > img.median() + 0.5 * (img.max() - img.median()))
        c = torch.stack([(wgt * xs).sum(), (wgt * ys).sum()]) / wgt.sum()
        if float((c - moved[i]).norm()) > 1.5:
            return f"augmentation moved a pupil to {c.tolist()}, move_pupils says {moved[i].tolist()}"
    return None


def check_gaze_weights(torch, F, train):
    """gaze_weights caps a spot that holds most of the gaze at GAZE_CAP_MULT times the 90th-percentile spot and leaves
    the rest at 1; with all weights 1 the gaze loss is the old one (half the mean nll, 10 times the mean smooth L1)."""
    rng = np.random.default_rng(7)
    spots = [(y, p) for y in range(-25, 26, 5) for p in range(-20, 21, 5) if (y, p) != (0, 0)]
    Y = np.full((1000 + 10 * len(spots) + 50, 14), np.nan, np.float32)
    Y[:, 6] = 1.0
    Y[:1000, :2] = rng.uniform(0.2, 2.3, (1000, 2))                      # the centre prompts, all in one spot
    Y[1000:1000 + 10 * len(spots), :2] = np.repeat(np.array(spots, np.float32) + 1.0, 10, axis=0)
    Y[-50:, 6] = 0.0                                                     # no gaze label
    w = np.full(len(Y), 1.0 / len(Y))
    gw = train.gaze_weights(Y, w)
    share = lambda m: float((w * gw)[m].sum() / (w * gw)[Y[:, 6] > 0.5].sum())  # noqa: E731
    centre, other = np.arange(len(Y)) < 1000, (np.arange(len(Y)) >= 1000) & (Y[:, 6] > 0.5)
    want = train.GAZE_CAP_MULT * 10 / (1000 + 10 * len(spots))           # every other spot is the 90th percentile
    got = float((w * gw)[centre].sum() / w[Y[:, 6] > 0.5].sum())
    if not (np.allclose(gw[centre], gw[0]) and gw[0] < 0.1 and abs(got - want) < 1e-6 and (gw[other] == 1).all()
            and (gw[-50:] == 1).all()):
        return f"gaze_weights: the centre spot kept {share(centre):.0%} of the gaze (weight {gw[0]:.3f}), others {gw[other].min():.3f}"
    torch.manual_seed(3)
    n = 64
    out = [torch.randn(n, 2), torch.randn(n, 2) * 0.3] + [torch.rand(n, 1) for _ in range(5)]
    y = torch.full((n, 14), float("nan"))
    y[:, :2] = torch.randn(n, 2) * 15
    y[:, 6] = (torch.rand(n) > 0.2).float()
    y[:, 2] = torch.rand(n)
    a = train.loss_fn(torch, F, out, y, 30.0)
    b = train.loss_fn(torch, F, out, y, 30.0, gw=torch.ones(n))
    gm = y[:, 6] > 0.5
    g, t, lv = out[0][gm], y[gm, :2] / 30.0, out[1][gm]
    old = 0.5 * (0.5 * ((g - t) ** 2 * torch.exp(-lv) + lv)).mean() + 10.0 * F.smooth_l1_loss(g, t, beta=0.05) \
        + 3.0 * F.smooth_l1_loss(out[2][:, 0], y[:, 2], beta=0.1)
    if not (abs(float(a - old)) < 1e-5 and abs(float(b - old)) < 1e-5):
        return f"the gaze loss with all weights 1 is {float(a):.6f} / {float(b):.6f}, before it was {float(old):.6f}"
    return None


def slip_scene(cv2, rng, dx, dy, openness=1.0):
    """A synthetic eye picture with the face moved by (dx, dy) px and two camera-fixed LED spots that stay put."""
    from . import slip
    face = np.minimum(fake_eye(cv2, np.random.default_rng(7), 0, 0, openness, False), 180)   # only the LEDs saturate
    img = slip.shift(face, dx, dy)
    img = cv2.add(img, (rng.random(img.shape) * 12).astype(np.uint8))
    cv2.circle(img, (40, 150), 5, 255, -1)
    cv2.circle(img, (160, 30), 4, 255, -1)
    return img


def check_slip(cv2, data):
    """slip.Reference finds a face shift (within 1 px) past fixed LED spots; SlipFollower settles on a held slip and ignores
    closed eyes and pictures that don't match; prep_eye with an offset equals cropping an edge-padded frame."""
    from . import slip
    rng = np.random.default_rng(11)
    ref = slip.Reference(np.mean([slip_scene(cv2, rng, 0, 0).astype(np.float32) for _ in range(8)], 0))
    for dx, dy in ((0, 0), (20, 0), (-20, 0), (0, 20), (0, -20), (13, -7), (-17, 19), (5, 11)):
        mean = np.mean([slip_scene(cv2, rng, dx, dy).astype(np.float32) for _ in range(4)], 0)
        mx, my, peak = ref.measure(mean)
        if abs(mx - dx) > 1 or abs(my - dy) > 1 or peak < slip.PEAK_MIN:
            return f"slip measure: a shift of ({dx}, {dy}) px read as ({mx:+.1f}, {my:+.1f}) (match {peak:.2f})"
    back = slip.Reference.from_json(json.loads(json.dumps(ref.to_json())))
    if back is None or back.to_json() != ref.to_json():
        return "slip reference does not survive to_json / from_json"
    f = slip.SlipFollower(ref)
    t = 0.0
    noise = [(rng.random((200, 200)) * 255).astype(np.uint8) for _ in range(4)]
    for k in range(60):                      # 2 s of pictures that match nothing, eye open: no move
        f.feed(noise[k % 4], 1.0, t)
        t += 1 / 30
    if f.offset != (0, 0) or f.target is not None:
        return f"slip follower moved on pictures that don't match (offset {f.offset})"
    shut = slip_scene(cv2, rng, -18, 18, openness=0.0)
    held = [slip_scene(cv2, rng, 12, -8) for _ in range(4)]
    for k in range(180):                     # 6 s of a held slip, every third frame a closed eye moved elsewhere
        if k % 3 == 2:
            f.feed(shut, 0.1, t)
        else:
            f.feed(held[k % 4], 1.0, t)
        t += 1 / 30
    ox, oy = f.offset
    if np.hypot(ox - 12, oy + 8) > slip.DEADBAND_PX + 0.5:
        return f"slip follower settled at {f.offset}, not near the held slip (12, -8)"
    frame = (rng.random((200, 200)) * 255).astype(np.uint8)
    for rect in (data.DEFAULT_CROP["left"], data.DEFAULT_CROP["right"]):
        x, y, w, h = data.crop_px(rect, 200, 200)
        pad = cv2.copyMakeBorder(frame, 300, 300, 300, 300, cv2.BORDER_REPLICATE)
        for ox, oy in ((0, 0), (5, -3), (-90, 0), (0, 160), (-150, -150), (200, 7)):
            want = cv2.resize(pad[300 + y + oy:300 + y + oy + h, 300 + x + ox:300 + x + ox + w], (64, 64),
                              interpolation=cv2.INTER_AREA)
            got = data.prep_eye(frame, "left", 64, rect, offset=(ox, oy))
            if not np.array_equal(got, want):
                return f"prep_eye with offset ({ox}, {oy}) is not the crop of the edge-padded frame"
    return None


def main():
    tmp = Path(tempfile.mkdtemp(prefix="facet_eye_selftest_"))
    try:
        try:
            import cv2
            import onnxruntime as ort
            import torch
        except ImportError as exc:
            print(f"FAIL: {exc.name} is not installed")
            return 1
        print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}"
              + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""), flush=True)
        made = [write_session(cv2, tmp / "sessions" / f"2026-01-0{i + 1}_00-00-00", seed=i, off_dot=i == 1) for i in range(2)]
        from . import data, export, model, train
        why = check_slip(cv2, data) \
            or check_marks(data, tmp / "sessions" / "2026-01-01_00-00-00", made[0][0]) \
            or check_blinks(data, tmp / "sessions" / "2026-01-01_00-00-00", made[0][1]) \
            or check_augment_moves_pupils(torch, torch.nn.functional, train) \
            or check_gaze_weights(torch, torch.nn.functional, train)
        if why:
            print(f"FAIL: {why}")
            return 1
        t0 = time.perf_counter()
        rc = train.main(["--data", str(tmp / "sessions"), "--out", str(tmp / "model"), "--epochs", "2", "--batch-size", "64",
                         "--fresh", "--crop", "default"])
        if rc != 0 or not (tmp / "model" / "model.onnx").exists():
            print(f"FAIL: training did not produce model.onnx (exit code {rc})")
            return 1
        print(f"trained 2 rounds in {time.perf_counter() - t0:.1f}s", flush=True)
        meta = json.loads((tmp / "model" / "model_meta.json").read_text(encoding="utf-8"))
        if meta.get("format") != "facet-eye" or meta.get("version") != 3 or "crop" not in meta:
            print("FAIL: model_meta.json is not facet-eye v3")
            return 1
        if meta.get("pupil_output") is not True or meta.get("outputs", {}).get("pupil") != [3]:
            print("FAIL: the pupil marks did not give a pupil output (model_meta.json v3.1)")
            return 1
        from .slip import Reference
        refs = meta.get("slip_reference") or {}
        if set(refs) != {"left", "right"} or any(Reference.from_json(refs[e]) is None
                                                 or Reference.from_json(refs[e]).to_json() != refs[e] for e in refs):
            print("FAIL: model_meta.json has no usable slip_reference for both eyes")
            return 1
        if set(meta.get("slip_offsets") or {}) != {"2026-01-01_00-00-00", "2026-01-02_00-00-00"}:
            print("FAIL: model_meta.json slip_offsets does not list both recordings")
            return 1
        left_out = {(p["session"], p["step"], p["eye"]) for p in meta.get("left_out_prompts", [])}
        if left_out != {("2026-01-02_00-00-00", made[1][2], e) for e in ("left", "right")}:
            print(f"FAIL: the screening should leave out exactly the off-dot prompt {made[1][2]}, both eyes; it left out "
                  f"{sorted(left_out)}")
            return 1
        from .data import prep_eye, to_input
        size = meta["input_size"]
        o = ort.SessionOptions()
        o.intra_op_num_threads = 1
        sess = ort.InferenceSession(str(tmp / "model" / "model.onnx"), o, providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(3)
        imgs = [fake_eye(cv2, rng, 5, 5, 1.0, False), fake_eye(cv2, rng, -5, 5, 1.0, True)]
        u8 = np.stack([prep_eye(g, e, size, meta["crop"][e]) for g, e in zip(imgs, ("left", "right"))])
        x = to_input(u8, [0.0, 1.0])
        out = sess.run(None, {"input": x})
        names = [n.name for n in sess.get_outputs()]
        if names != model.OUTPUTS + [model.PUPIL_OUTPUT] or out[0].shape != (2, 2) or out[7].shape != (2, 3):
            print("FAIL: the model's outputs are not the expected ones")
            return 1
        if not all(np.isfinite(a).all() for a in out):
            print("FAIL: the model gives non-finite outputs")
            return 1
        one = sess.run(None, {"input": x[:1]})
        if not all(np.allclose(a, b[:1], atol=1e-4) for a, b in zip(one, out)):
            print("FAIL: batch of 1 and batch of 2 disagree")
            return 1
        # without pupil marks the model is plain v3: the same seven outputs
        cfg = {"size": size, "width": 8, "depth": 1}
        plain = export.export(model.build(cfg), tmp / "plain", cfg, data.DEFAULT_CROP, (200, 200), {}, {})
        pnames = [n.name for n in ort.InferenceSession(str(tmp / "plain" / "model.onnx"),
                                                       providers=["CPUExecutionProvider"]).get_outputs()]
        if plain.get("pupil_output") is not False or "pupil" in plain["outputs"] or pnames != model.OUTPUTS:
            print("FAIL: a model without a pupil head does not export as plain v3")
            return 1
        for _ in range(10):
            sess.run(None, {"input": x})
        t0 = time.perf_counter()
        for _ in range(50):
            sess.run(None, {"input": x})
        print(f"live model speed: {(time.perf_counter() - t0) / 50 * 1000:.1f} ms per frame pair")
        print("PASS")
        return 0
    except Exception as exc:  # anything unexpected is a failed self-test, with the reason
        print(f"FAIL: {type(exc).__name__}: {exc}")
        return 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
