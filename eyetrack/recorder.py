"""Records a labelled eye-tracking session for training your personal model.

Used by the app's "Record session" button. Can also run on its own:
    python -m eyetrack.recorder [--quick] [--preview] [--note "..."]

Output: data/sessions/<date_time>/
    left.bin, right.bin  raw JPEG frames exactly as SRanibro sent them
    labels.csv           one row per saved frame (where to find it + what you were doing)
    meta.json            settings, timings and frame counts
"""
import argparse
import csv
import json
import math
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

from .config import load_config, resolve_path
from .mjpeg import open_eye_readers
from .overlay import DesktopDisplay, Geometry, NullDisplay, Renderer, SteamVRDisplay, Voice, beep
from .eyecheck import EyeVisibility
from .protocol import build_protocol, total_seconds

CSV_FIELDS = ["frame_id", "eye", "byte_offset", "byte_len", "stream_seq", "t_session", "step_index",
              "kind", "phase", "settle", "target_yaw_deg", "target_pitch_deg", "target_x_m", "target_y_m",
              "panel_yaw_deg", "panel_pitch_deg", "openness_l", "openness_r", "squint", "wide",
              "brow_up", "brow_down", "gaze_valid_l", "gaze_valid_r", "head_yaw_deg", "head_pitch_deg", "head_roll_deg", "head_x_m", "head_y_m", "head_z_m"]
# target_yaw/pitch: direction of the dot relative to the HEAD at that frame (what the model learns)
# panel_yaw/pitch:  where the dot is on the panel (the prompt as designed)
# head_*:           head pose relative to where it was when the session started


class SessionWriter:
    """Writes frames + labels on a background thread so recording never stalls."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.bins = {eye: open(self.folder / f"{eye}.bin", "wb") for eye in ("left", "right")}
        self.offsets = {"left": 0, "right": 0}
        self.counts = {"left": 0, "right": 0}
        self.csv_file = open(self.folder / "labels.csv", "w", newline="", encoding="utf-8")
        self.csv = csv.DictWriter(self.csv_file, fieldnames=CSV_FIELDS)
        self.csv.writeheader()
        self.q = queue.Queue(maxsize=4000)
        self.dropped = 0
        self._next_id = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def put(self, eye, jpeg, row):
        try:
            self.q.put_nowait((eye, jpeg, row))
        except queue.Full:
            self.dropped += 1

    def _run(self):
        last_flush = time.perf_counter()
        while True:
            item = self.q.get()
            if item is None:
                break
            eye, jpeg, row = item
            self.bins[eye].write(jpeg)
            row.update(frame_id=self._next_id, eye=eye, byte_offset=self.offsets[eye], byte_len=len(jpeg))
            self.offsets[eye] += len(jpeg)
            self.counts[eye] += 1
            self._next_id += 1
            self.csv.writerow(row)
            if time.perf_counter() - last_flush > 1.0 or self.q.empty():
                # bins first, then the CSV, so a reader (the live trainer) never sees a row
                # that points past the end of a .bin file
                for f in self.bins.values():
                    f.flush()
                self.csv_file.flush()
                last_flush = time.perf_counter()

    def close(self):
        self.q.put(None)
        self._thread.join(timeout=30)
        for f in self.bins.values():
            f.close()
        self.csv_file.close()


def wait_for_streams(left, right, timeout_s=15.0, stop_event=None):
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < timeout_s:
        if stop_event is not None and stop_event.is_set():
            return False
        if left.get_latest()[2] is not None and right.get_latest()[2] is not None:
            return True
        time.sleep(0.1)
    return False


def _fmt(v):
    return "" if v is None or (isinstance(v, float) and math.isnan(v)) else round(v, 4)


def make_geometry(rc):
    return Geometry(rc["overlay_distance_m"], rc["grid_yaw_deg"], rc["grid_pitch_deg"], rc["texture_width_px"])


def run_session(cfg, readers, display_factory, quick=False, note="", ipd=None,
                stop_event=None, log=print, max_seconds=None, steps=None):
    """Runs one recording session. Returns the session folder, or None if it couldn't start.

    readers         (left, right) LatestFrameReader, already started (not stopped here)
    display_factory callable(geometry) -> display (SteamVRDisplay / DesktopDisplay / NullDisplay / ...)
    stop_event      threading.Event to stop early (what's recorded so far is kept)
    max_seconds     stop after this long (testing)
    """
    stop_event = stop_event or threading.Event()
    rc = cfg["recorder"]
    steps = steps or build_protocol(rc, quick=quick)
    geo = make_geometry(rc)
    renderer = Renderer(geo)
    left_r, right_r = readers

    log(f"Session length: about {total_seconds(steps) / 60:.1f} minutes.")
    log("Waiting for both eye cameras...")
    if not wait_for_streams(left_r, right_r, stop_event=stop_event):
        log("No eye images received. In SRanibro: Settings > Output > tick 'Enable HTTP output'.")
        return None
    vis = EyeVisibility()
    for _ in range(30):
        for eye, r in (("left", left_r), ("right", right_r)):
            vis.feed(eye, r.get_latest()[2])
        time.sleep(0.03)
    problem = vis.problem()
    if problem:
        log("WARNING: " + problem)
        log("Recording anyway - but put the headset on before recording, or the data is useless.")

    try:
        display = display_factory(geo)
    except Exception as exc:
        log(f"Couldn't open the VR panel: {exc}")
        log("Is SteamVR running? (Or tick 'Show on monitor instead of VR' to test.)")
        return None

    folder = resolve_path(rc["data_dir"]) / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    writer = SessionWriter(folder)
    min_gap = 1.0 / float(rc["save_fps_cap"]) - 0.002 if rc["save_fps_cap"] else 0.0
    eye_readers = {"left": left_r, "right": right_r}
    last_seq = {"left": left_r.get_latest()[0], "right": right_r.get_latest()[0]}
    last_saved = {"left": -1e9, "right": -1e9}
    started = datetime.now().isoformat(timespec="seconds")
    log(f"Recording to {folder}")

    voice = Voice() if rc.get("voice", True) else None
    t_session = time.perf_counter()
    aborted = False
    prev_phase = None
    try:
        for idx, step in enumerate(steps):
            log(f"[{idx + 1}/{len(steps)}] {step.text}")
            if voice and (step.kind not in ("fixation",) or step.phase != prev_phase):
                voice.say(step.say or step.text.replace("...", "."))
            prev_phase = step.phase
            t0 = time.perf_counter()
            shown_state, last_push = None, 0.0
            shown_target = step.target_at(0.0)
            beeped = set()
            while True:
                now = time.perf_counter()
                t = now - t0
                if t >= step.duration:
                    break
                if stop_event.is_set() or (max_seconds and now - t_session > max_seconds):
                    raise KeyboardInterrupt
                settle = t < step.settle

                target = step.target_at(t)
                scale = 1.0 + 2.0 * (1.0 - t / step.settle) if (step.shrink_dot and settle and step.settle > 0) else 1.0
                # countdown for eyelid prompts: "get ready" during settle, then seconds until the end beep
                countdown = None
                if step.kind in ("eyelid", "ramp"):
                    if settle:
                        countdown = f"Get ready... {math.ceil(step.settle - t)}"
                    else:
                        countdown = f"{math.ceil(step.duration - t)}"
                if step.beep_start and not settle and "start" not in beeped:
                    beeped.add("start")
                    beep(520, 120)
                state = (step.text, None if target is None else (round(target[0], 2), round(target[1], 2)),
                         round(scale, 2), countdown)
                if state != shown_state and (shown_state is None or now - last_push >= 1 / 20):
                    display.show(renderer.render(step.text, target, scale, countdown))
                    shown_state, last_push, shown_target = state, now, target
                if not display.poll():
                    raise KeyboardInterrupt

                for frac in step.beeps_at:
                    tb = step.settle + frac * (step.duration - step.settle)
                    if tb <= t and tb not in beeped:
                        beeped.add(tb)
                        beep(760, 150)
                        if voice and step.say_mid:
                            voice.say(step.say_mid)
                if step.record:
                    labels = step.labels_at(t)
                    for eye, reader in eye_readers.items():
                        seq, t_arr, jpeg = reader.get_latest()
                        if jpeg is None or seq == last_seq[eye]:
                            continue
                        last_seq[eye] = seq
                        if t_arr - last_saved[eye] < min_gap:
                            continue
                        last_saved[eye] = t_arr
                        if vis.feed(eye, jpeg):
                            p = vis.problem()
                            if p:
                                log("WARNING: " + p)
                        has_t = shown_target is not None
                        p_yaw, p_pitch = shown_target if has_t else (None, None)
                        x_m, y_m = geo.plane_xy(p_yaw, p_pitch) if has_t else (None, None)
                        h_yaw, h_pitch = p_yaw, p_pitch
                        if has_t and hasattr(display, "head_angles"):
                            h_yaw, h_pitch = display.head_angles(shown_target)
                        row = {
                            "stream_seq": seq, "t_session": round(t_arr - t_session, 5), "step_index": idx,
                            "kind": step.kind, "phase": step.phase, "settle": int(settle),
                            "target_yaw_deg": _fmt(h_yaw), "target_pitch_deg": _fmt(h_pitch),
                            "target_x_m": _fmt(x_m), "target_y_m": _fmt(y_m),
                            "panel_yaw_deg": _fmt(p_yaw), "panel_pitch_deg": _fmt(p_pitch),
                        }
                        row.update({k: _fmt(v) for k, v in labels.items()})
                        if hasattr(display, "head_pose_fields"):
                            row.update(display.head_pose_fields())
                        writer.put(eye, jpeg, row)
                time.sleep(0.001)
            if step.beep_end:
                beep(990, 180)
    except KeyboardInterrupt:
        aborted = True
        log("Stopped early. What was recorded so far is kept.")
    finally:
        try:
            display.close()
        except Exception:
            pass
        if voice:
            voice.close()
        writer.close()

    meta = {
        "started": started, "ended": datetime.now().isoformat(timespec="seconds"), "aborted": aborted,
        "quick": quick, "note": note, "ipd_mm": ipd,
        "frames_saved": writer.counts, "frames_dropped_by_writer": writer.dropped,
        "geometry": {"distance_m": geo.d, "width_m": geo.width_m, "height_m": geo.height_m,
                     "center_y_m": geo.center_y_m, "texture_px": [geo.tex_w, geo.tex_h]},
        "config": cfg,
        "steps": [{"phase": s.phase, "kind": s.kind, "duration": s.duration, "settle": s.settle,
                   "target": s.target, "record": s.record} for s in steps],
    }
    with open(folder / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
    log(f"Saved {writer.counts['left']} left + {writer.counts['right']} right frames.")
    if writer.dropped:
        log(f"Warning: {writer.dropped} frames dropped because the disk couldn't keep up.")
    return folder


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--quick", action="store_true", help="short test session")
    ap.add_argument("--preview", action="store_true", help="show prompts on the monitor instead of SteamVR")
    ap.add_argument("--headless", action="store_true", help="no display at all (automated testing)")
    ap.add_argument("--note", default="")
    ap.add_argument("--ipd", type=float, default=None)
    ap.add_argument("--max-seconds", type=float, default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.headless:
        factory = lambda geo: NullDisplay()
    elif args.preview:
        factory = lambda geo: DesktopDisplay()
    else:
        factory = SteamVRDisplay
    readers = open_eye_readers(cfg)
    try:
        folder = run_session(cfg, readers, factory, quick=args.quick, note=args.note, ipd=args.ipd,
                             max_seconds=args.max_seconds)
    finally:
        for r in readers:
            r.stop()
    if folder:
        from .inspect_session import summarize
        summarize(folder)
    return 0 if folder else 1


if __name__ == "__main__":
    raise SystemExit(main())
