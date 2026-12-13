"""Recorder checks: a run that reaches its end is kept, one that stops early is not, the eyelid picture and
the flicker-free panel hand-over.

Ported from Facet's EyeProtocolTests (EyeSessionFormat: stopped early, could not be deleted) and
EyeSectionsTests (the eyelid picture). Uses the fake eye stream and no display (no SteamVR); the
Direct3D 11 textures are made headless and skipped when Direct3D 11 isn't there.

Run from the repo root:  python tests/test_recorder.py
Saves the panel with the eyelid picture at 50% to %TEMP%\\dae-port\\lid-guide-50.png.
"""
import copy
import csv
import json
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from facet_eye.data import LABEL_VERSION, PHASES, Session  # noqa: E402
from eyetrack import overlay, protocol as P, recorder, recordings  # noqa: E402
from eyetrack.config import DEFAULTS  # noqa: E402
from eyetrack.fake_stream import FakeStreamServer  # noqa: E402
from eyetrack.inspect_session import summarize  # noqa: E402
from eyetrack.mjpeg import open_eye_readers  # noqa: E402

PORT = 5597
STOPPED = "so it was not kept: only a recording that reaches the end is used for training."


def check(ok, what):
    assert ok, what
    print("  ok  " + what)


def short_steps():
    return [
        P.message("intro", 0.3, "Starting."),
        P.fixations({"fixation_settle_s": 0.2, "fixation_record_s": 0.4}, [(10.0, 8.0)], "grid")[0],
        P.lid_hold(0.2, 0.5, 0.5),
        P.slow_blink(0.2, 1.0),
        P.message("done", 0.2, "Done!"),
    ]


class Capture:
    """A display that keeps what it was shown, with the step it was shown in."""

    def __init__(self, current):
        self.current = current
        self.shown = []

    def show(self, img):
        self.shown.append((self.current[0], img))

    def poll(self):
        return True

    def close(self):
        pass


def lid_pixels(img):
    a = np.asarray(img.convert("RGB"))
    return int((a == np.array(overlay.LID_COLOUR[:3], np.uint8)).all(axis=2).sum())


def run(cfg, readers, steps, **kw):
    logs = []
    folder = recorder.run_session(cfg, readers, kw.pop("factory", lambda g: overlay.NullDisplay()), steps=steps,
                                  log=logs.append, **kw)
    return folder, logs


def folders(sessions):
    return sorted(p for p in sessions.iterdir() if p.is_dir()) if sessions.exists() else []


def recording_runs(tmp):
    cfg = copy.deepcopy(DEFAULTS)
    cfg["stream"]["left_url"] = f"http://127.0.0.1:{PORT}/left.mjpg"
    cfg["stream"]["right_url"] = f"http://127.0.0.1:{PORT}/right.mjpg"
    sessions = tmp / "sessions"
    cfg["recorder"]["data_dir"] = str(sessions)
    cfg["recorder"]["voice"] = False
    tones = []
    lock = threading.Lock()

    def fake_beep(hz=880, ms=150):
        with lock:
            tones.append((hz, ms))

    recorder.beep = fake_beep          # no sound from the test
    recordings.REMOVE_FOLDER = shutil.rmtree   # the test's folders skip the Recycle Bin
    server = FakeStreamServer(port=PORT, fps=120).start()
    readers = open_eye_readers(cfg)
    try:
        # a run that reaches its end
        steps = short_steps()
        current = [None]
        ticks = []

        def on_step(i, step, t, settle):
            current[0] = i
            ticks.append((i, step.phase, settle))

        display = Capture(current)
        folder, logs = run(cfg, readers, steps, factory=lambda g: display, on_step=on_step,
                           meta_extra={"section": "lid_levels"})
        check(folder is not None and Path(folder).is_dir(), f"a run that reaches its end returns its folder ({folder})")
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        check(meta["config"]["label_version"] == LABEL_VERSION and meta["section"] == "lid_levels"
              and meta["aborted"] is False and meta["ended"] and recordings.complete(folder)
              and Session(folder, 64.0).complete,
              "meta.json: label_version 2, the section from meta_extra, not aborted; complete for the trainer too")
        with open(folder / "labels.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        phases = {r["phase"] for r in rows}
        check(rows and phases <= set(PHASES) and {"grid", "half_closed", "slow_blink"} <= phases
              and list(rows[0]) == recorder.CSV_FIELDS,
              f"labels.csv in the same columns, {len(rows)} rows, phases {sorted(phases)}")
        dot = [r for r in rows if r["phase"] == "grid"]
        hy, hp = recorder.make_geometry(cfg["recorder"]).head_angles(10.0, 8.0)
        check(dot and all(r["panel_yaw_deg"] == "10.0" and r["panel_pitch_deg"] == "8.0"
                          and float(r["target_yaw_deg"]) == round(hy, 4) and float(r["target_pitch_deg"]) == round(hp, 4)
                          for r in dot) and hp < 8.0,
              f"the dot at panel (10, 8) deg is labelled with its direction from the head ({hy:.2f}, {hp:.2f}) deg")
        check(len(display.shown) < len(ticks) / 5,
              f"the panel is drawn only when it changes: {len(display.shown)} images in {len(ticks)} ticks")
        half = [r for r in rows if r["phase"] == "half_closed" and r["settle"] == "0"]
        check(half and all(r["openness_l"] == "0.5" and r["gaze_valid_l"] == "0.0" for r in half),
              "the half-open hold is labelled 0.5 open with no gaze")
        check({i for i, _, _ in ticks} == set(range(len(steps)))
              and any(s for i, _, s in ticks if i == 2) and any(not s for i, _, s in ticks if i == 2),
              f"on_step is called every tick, through every step, settle and recorded ({len(ticks)} ticks)")
        guided = [hz for hz, ms in tones if ms == 50]
        check(len(guided) == 4 and guided[0] == P.GUIDE_TONE_OPEN_HZ and min(guided) < guided[0]
              and all(P.GUIDE_TONE_SHUT_HZ <= h <= P.GUIDE_TONE_OPEN_HZ for h in guided),
              f"the guided slow blink ticks every 0.25 s: {guided} Hz")
        lit = {i: max(lid_pixels(img) for j, img in display.shown if j == i) for i in range(len(steps))}
        check(lit[2] > 0 and lit[3] > 0 and lit[1] == 0 and lit[0] == 0,
              "the eyelid picture is shown for the half-open hold and the slow blink, not for the dot")
        lines = []
        summarize(folder, log=lines.append)
        check(any("half_closed" in line for line in lines) and (folder / "contact_sheet.jpg").exists(),
              "inspect_session summarises the new phases")
        info = recordings.list_recordings(sessions)
        check(len(info) == 1 and info[0].complete and info[0].what == "In-between eyelids" and info[0].frames == len(rows)
              and "In-between eyelids" in info[0].title and "frames" in info[0].details
              and "incomplete" not in info[0].details,
              f"listed: {info[0].title} / {info[0].details}")

        # stopped by the stop event: no folder left, None returned
        before = folders(sessions)
        stop = threading.Event()

        def stop_at_2(i, step, t, settle):
            if i == 2:
                stop.set()

        got, logs = run(cfg, readers, short_steps(), stop_event=stop, on_step=stop_at_2)
        check(got is None and folders(sessions) == before
              and any(line == "Recording stopped early (stopped), " + STOPPED for line in logs),
              "stopped early: None, its folder removed, and the user told why")

        # stopped by max_seconds
        got, logs = run(cfg, readers, short_steps(), max_seconds=0.6)
        check(got is None and folders(sessions) == before and any(STOPPED in line for line in logs),
              "cut off by max_seconds: None, its folder removed")

        # the folder can't be removed: left, marked aborted, left out of training
        def in_use(path):
            raise OSError("in use")

        recordings.REMOVE_FOLDER = in_use
        try:
            got, logs = run(cfg, readers, short_steps(), max_seconds=0.6)
        finally:
            recordings.REMOVE_FOLDER = shutil.rmtree
        left = [p for p in folders(sessions) if p not in before]
        meta = json.loads((left[0] / "meta.json").read_text(encoding="utf-8")) if left else {}
        info = {i.folder: i for i in recordings.list_recordings(sessions)}
        check(got is None and len(left) == 1 and meta.get("aborted") is True and not recordings.complete(left[0])
              and not Session(left[0], 64.0).complete
              and any(line.endswith("It could not be deleted (in use); it is left out of training.") for line in logs)
              and "incomplete, not used for training" in info[left[0]].details,
              "one that can't be removed stays marked aborted, so it is left out of training")
        check(recordings.remove(left[0]) is None and not left[0].exists(), "recordings.remove takes it away")
    finally:
        for r in readers:
            r.stop()
        server.stop()


def presenter():
    """The flicker fix: a picture is sent only when it changed, into the texture not on screen."""
    import openvr

    class FakeOverlay:
        def __init__(self):
            self.calls = []

        def setOverlayTexture(self, handle, tex):
            self.calls.append(("texture", tex.handle, int(tex.eType), int(tex.eColorSpace)))

        def setOverlayRaw(self, handle, buf, w, h, bpp):
            self.calls.append(("raw", bytes(buf), w, h, bpp))

    check(overlay.to_bgra_premultiplied(Image.new("RGBA", (1, 1), (255, 0, 0, 128))) == bytes([0, 0, 128, 128]),
          "images go over as premultiplied BGRA")
    renderer = overlay.Renderer(recorder.make_geometry(DEFAULTS["recorder"]))
    a = renderer.render("Look at the dot.", (0.0, 0.0), 2.0)
    b = renderer.render("Look at the dot.", (0.0, 0.0), 1.0)
    c = renderer.render("Look at the dot.", (10.0, 0.0), 1.0)
    ovr, logs = FakeOverlay(), []
    pr = overlay.OverlayPresenter(ovr, 1, log=logs.append, openvr=openvr)
    try:
        sent = [pr.present(a), pr.present(a), pr.present(b), pr.present(b.copy()), pr.present(c)]
        check(sent == [True, False, True, False, True] and len(ovr.calls) == 3,
              "an unchanged picture is not sent again (5 shown, 3 sent)")
        if pr.texture is None:
            print("  SKIP the Direct3D 11 textures: " + (logs[0] if logs else "not available"))
        else:
            handles = [x[1] for x in ovr.calls]
            check(all(x[0] == "texture" and x[2] == int(openvr.TextureType_DirectX) and x[3] == int(openvr.ColorSpace_Auto)
                      for x in ovr.calls) and handles[0] and handles[1] and handles[0] != handles[1]
                  and handles[2] == handles[0] and not logs,
                  "Direct3D 11: two shared textures, used in turn (each picture goes to the one not on screen)")
    finally:
        pr.close()

    def no_d3d(w, h):
        raise OSError("no Direct3D 11 here")

    ovr2, logs2 = FakeOverlay(), []
    pr2 = overlay.OverlayPresenter(ovr2, 1, log=logs2.append, openvr=openvr, texture_factory=no_d3d)
    for img in (a, a, b, c, c):
        pr2.present(img)
    check(len(ovr2.calls) == 3 and all(x[0] == "raw" and x[2:] == (a.width, a.height, 4) for x in ovr2.calls)
          and ovr2.calls[0][1] == np.asarray(a.convert("RGBA")).tobytes()
          and len(logs2) == 1 and "SetOverlayRaw" in logs2[0],
          "without Direct3D 11: setOverlayRaw (RGBA), only on change, said once in the log")


def lid_picture():
    rc = DEFAULTS["recorder"]
    renderer = overlay.Renderer(recorder.make_geometry(rc))
    hold = P.lid_hold(3.0, 3.0, 0.5)
    pw = renderer.font_px * 7.5
    x = int(renderer.geo.tex_w * 0.15 + pw / 2)   # the middle column of the picture
    lit = []
    for lv in (1.0, 0.75, 0.5, 0.25, 0.0):
        img = renderer.render(hold.text if lv < 1 else "Eyes relaxed and open. Look at the dot.", (0.0, 0.0), 1.0,
                              "3", lid=lv).convert("RGB")
        c = overlay.LID_COLOUR[:3]
        lit.append(sum(1 for y in range(img.height) if img.getpixel((x, y)) == c))
        if lv == 0.5:
            out = Path(tempfile.gettempdir()) / "dae-port" / "lid-guide-50.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            img.save(out)
    plain = renderer.render(hold.text, (0.0, 0.0), 1.0, "3")
    check(all(lit[i] > lit[i - 1] for i in range(1, len(lit))) and lit[0] == 0 and lid_pixels(plain) == 0
          and overlay.lid_words(0.5) == "50% open" and overlay.lid_words(1.0) == "open" and overlay.lid_words(0.0) == "shut",
          f"the picture's upper lid comes down as the level falls (lid rows in the middle column: {lit}), "
          f"'50% open' under it; {out}")


def main():
    print("Recorder:")
    tmp = Path(tempfile.mkdtemp(prefix="dae-recorder-"))
    try:
        presenter()
        lid_picture()
        recording_runs(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("All recorder checks passed.")
    return 0


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    raise SystemExit(main())
