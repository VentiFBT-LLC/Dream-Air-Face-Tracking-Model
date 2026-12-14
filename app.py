"""Dream Air Eye Tracking: the desktop app (built into DreamAirEyeTracking.exe).

Tabs:
  Record  record labelled sessions (prompts in VR, fixed to the headset); manage recordings; mark your pupils
  Train   train your personal eye model on the GPU (the trainer developed in Facet's eye tracking)
  Live    run the model and send eye tracking to VRCFT; quick calibration, calibration sections, keep gaze aligned
Run from source with:  python app.py
"""
import argparse
import io
import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from PIL import Image, ImageTk

from eyetrack import __version__
from eyetrack.config import CONFIG_PATH, PROJECT_ROOT, ensure_config_file, load_config, resolve_path, save_setting
from eyetrack.eyecheck import EyeVisibility
from eyetrack.inspect_session import summarize
from eyetrack.mjpeg import LatestFrameReader, decode_gray
from eyetrack.overlay import Renderer, SteamVRDisplay
from eyetrack.recorder import make_geometry, run_session

PREVIEW_H = 220
LOG_PATH = resolve_path("app_log.txt")  # next to the app, so problems can be checked remotely
TICK_MS = 33

# The training tools (PyTorch) live in build-tools\venv next to the App folder; the .exe starts them.
SOURCE_ROOT = PROJECT_ROOT.parent if getattr(sys, "frozen", False) else PROJECT_ROOT

HELP_RECORD = (
    "1. SteamVR and SRanibro running, SRanibro: Settings > Output > 'Enable HTTP output' ticked.\n"
    "2. Put the headset on and check that you can see your eyes above.\n"
    "3. Press Record and follow the prompts (they move with your head). Record 3-5 sessions; take the headset off and "
    "on between them. A recording stopped before the end is not kept."
)
HELP_TRAIN = (
    "Trains your own eye model on your GPU from all complete recordings. It holds one recording back to score the "
    "model, and keeps the current model if the new one scores worse. After a new model, the calibration is measured "
    "again from your saved calibration sections."
)
HELP_LIVE = (
    "Sends your eye tracking to VRCFaceTracking. Press Quick calibrate each time you put the headset on (15 seconds), "
    "or use the Calibration sections tab for a finer fit. Live tracking switches to each new model automatically."
)
HELP_SECTIONS = (
    "Each section measures one thing in the headset and saves it into your calibration at once (live tracking starts "
    "by itself). Its frames are kept as a recording, so training learns from them too, and after each training the "
    "calibration is measured again from them. Do them in order the first time; redo any that feels off later."
)
FRESH_FLAG = "train_fresh.flag"   # recordings were deleted: the next training starts from scratch


class QueueWriter(io.TextIOBase):
    """Sends print() output to the app's log box (the .exe has no console)."""

    def __init__(self, q):
        self.q = q

    def write(self, s):
        if s:
            self.q.put(s)
        return len(s)

    def flush(self):
        pass


class WindowPromptDisplay:
    """Shows the prompts in a window instead of VR. Safe to call from a worker thread."""

    def __init__(self, app):
        self.app = app

    def show(self, img):
        self.app.prompt_image = img

    def poll(self):
        return not self.app.stop_event.is_set()

    def close(self):
        self.app.prompt_close = True


class Bar:
    """A labelled horizontal bar on a canvas."""

    def __init__(self, parent, label, row, col=0, lo=0.0, hi=1.0, color="#5fb0ff"):
        ttk.Label(parent, text=label, width=14).grid(row=row, column=col, sticky="w", padx=4)
        self.c = tk.Canvas(parent, width=180, height=14, bg="#202020", highlightthickness=0)
        self.c.grid(row=row, column=col + 1, padx=4, pady=1)
        self.lo, self.hi = lo, hi
        mid = 0 if lo >= 0 else 180 * (-lo) / (hi - lo)
        self.mid = mid
        self.rect = self.c.create_rectangle(mid, 2, mid, 12, fill=color, width=0)
        self.txt = ttk.Label(parent, text="", width=6)
        self.txt.grid(row=row, column=col + 2, sticky="w")

    def set(self, v):
        if v is None:
            self.c.coords(self.rect, self.mid, 2, self.mid, 12)
            self.txt.configure(text="")
            return
        x = 180 * (min(max(v, self.lo), self.hi) - self.lo) / (self.hi - self.lo)
        self.c.coords(self.rect, min(x, self.mid), 2, max(x, self.mid), 12)
        self.txt.configure(text=f"{v:.2f}" if abs(self.hi) <= 1.5 else f"{v:.0f}")


class App:
    def __init__(self, root, cfg, selftest=False):
        self.root = root
        self.cfg = cfg
        self.selftest = selftest
        self.log_q = queue.Queue()
        self.stop_event = threading.Event()
        self.busy = None            # "record" / "calibrate" while one of them owns the VR panel
        self.worker = None
        self.last_folder = None
        self.prompt_image = None
        self.prompt_close = False
        self.prompt_win = None
        self.preview_updates = 0
        self.train_proc = None
        self._train_exit = None     # (exit code, model.onnx time before) once a training run ends
        self.train_done_text = ""
        self.live = None
        self.vis = EyeVisibility()

        s = cfg["stream"]
        self.readers = {
            "left": LatestFrameReader(s["left_url"], "left", s["timeout_s"], s["reconnect_delay_s"]).start(),
            "right": LatestFrameReader(s["right_url"], "right", s["timeout_s"], s["reconnect_delay_s"]).start(),
        }
        self.shown_seq = {"left": 0, "right": 0}
        self.models_dir = resolve_path(cfg["model"]["models_dir"])
        self.data_dir = resolve_path(cfg["recorder"]["data_dir"])
        self._build_ui()
        self.root.after(TICK_MS, self._tick)
        self.root.after(1000, self._slow_tick)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        r = self.root
        r.title(f"Dream Air Eye Tracking  v{__version__}")
        r.minsize(640, 600)
        r.geometry("860x860")
        r.protocol("WM_DELETE_WINDOW", self.on_close)
        pad = {"padx": 8, "pady": 4}

        cams = ttk.Frame(r)
        cams.pack(fill="x", **pad)
        self.cam_labels, self.cam_status = {}, {}
        self._blank = ImageTk.PhotoImage(Image.new("L", (PREVIEW_H, PREVIEW_H), 24))
        for col, eye in enumerate(("left", "right")):
            f = ttk.LabelFrame(cams, text=f"{eye.capitalize()} eye")
            f.grid(row=0, column=col, padx=6, sticky="n")
            lbl = tk.Label(f, image=self._blank, bg="#202020")  # pixel-sized placeholder
            lbl.pack(padx=4, pady=4)
            st = tk.Label(f, text="waiting...", fg="#b0b0b0")
            st.pack(pady=(0, 4))
            self.cam_labels[eye], self.cam_status[eye] = lbl, st
        side = ttk.Frame(cams)
        side.grid(row=0, column=2, padx=6, sticky="nw")
        self.monitor_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(side, text="Show prompts on the monitor\ninstead of in VR (testing)",
                        variable=self.monitor_var).pack(anchor="w", pady=2)
        self.eye_warn = tk.Label(side, text="", fg="#ff8080", wraplength=220, justify="left")
        self.eye_warn.pack(anchor="w", pady=6)

        nb = ttk.Notebook(r)
        nb.pack(fill="x", **pad)
        self._build_record_tab(nb)
        self._build_train_tab(nb)
        self._build_live_tab(nb)
        self._build_sections_tab(nb)
        self.nb = nb

        btns = ttk.Frame(r)
        btns.pack(fill="x", **pad)
        ttk.Button(btns, text="Open recordings folder", command=lambda: self._open_dir(self.data_dir)).pack(side="left", padx=4)
        ttk.Button(btns, text="Open models folder", command=lambda: self._open_dir(self.models_dir)).pack(side="left", padx=4)
        ttk.Button(btns, text="Settings", command=self.open_settings).pack(side="left", padx=4)

        logf = ttk.LabelFrame(r, text="Log")
        logf.pack(fill="both", expand=True, **pad)
        self.log_box = tk.Text(logf, height=8, wrap="word", state="disabled", bg="#151515", fg="#d8d8d8")
        sb = ttk.Scrollbar(logf, command=self.log_box.yview)
        self.log_box.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log_box.pack(fill="both", expand=True)

    def _build_record_tab(self, nb):
        t = ttk.Frame(nb)
        nb.add(t, text="  1. Record  ")
        ttk.Label(t, text=HELP_RECORD, justify="left", wraplength=780).grid(row=0, column=0, columnspan=3, sticky="w", padx=6, pady=4)
        self.quick_var = tk.BooleanVar(value=False)
        from eyetrack.protocol import build_protocol, total_seconds
        quick_min = max(1, round(total_seconds(build_protocol(self.cfg["recorder"], quick=True)) / 60))
        full_min = max(1, round(total_seconds(build_protocol(self.cfg["recorder"])) / 60))
        self.rec_btn_text = f"Record session (about {full_min} min)"
        ttk.Checkbutton(t, text=f"Quick test (about {quick_min} minutes)", variable=self.quick_var).grid(
            row=1, column=0, sticky="w", padx=6, pady=2)
        ttk.Label(t, text="Note (optional):").grid(row=2, column=0, sticky="w", padx=6)
        self.note_var = tk.StringVar()
        ttk.Entry(t, textvariable=self.note_var, width=50).grid(row=2, column=1, sticky="we", padx=6, pady=2)
        self.rec_btn = ttk.Button(t, text=self.rec_btn_text, command=self.toggle_record)
        self.rec_btn.grid(row=3, column=0, sticky="w", padx=6, pady=6)
        self.rec_state = ttk.Label(t, text="")
        self.rec_state.grid(row=3, column=1, sticky="w", padx=6)
        self.topup_btn = ttk.Button(t, text="Top-up session (about 2 min)", command=self.start_topup)
        self.topup_btn.grid(row=5, column=0, sticky="w", padx=6, pady=2)
        self.topup_lbl = ttk.Label(t, text="", wraplength=560, justify="left")
        self.topup_lbl.grid(row=5, column=1, sticky="w", padx=6)
        ttk.Button(t, text="Open last sample frames", command=self.open_contact_sheet).grid(
            row=4, column=0, sticky="w", padx=6, pady=2)
        self.sessions_lbl = ttk.Label(t, text="")
        self.sessions_lbl.grid(row=4, column=1, sticky="w", padx=6)
        tools = ttk.Frame(t)
        tools.grid(row=6, column=0, columnspan=3, sticky="w", padx=2, pady=4)
        ttk.Button(tools, text="Manage recordings...", command=self.open_recordings).pack(side="left", padx=4)
        ttk.Button(tools, text="Mark your pupils...", command=self.open_marker).pack(side="left", padx=4)
        ttk.Label(tools, text="Marking pupils in a few frames teaches the model where your pupil is.",
                  foreground="#808080").pack(side="left", padx=6)

    def _build_train_tab(self, nb):
        t = ttk.Frame(nb)
        nb.add(t, text="  2. Train  ")
        ttk.Label(t, text=HELP_TRAIN, justify="left", wraplength=780).grid(row=0, column=0, columnspan=3, sticky="w", padx=6, pady=4)
        self.fresh_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(t, text="Start from scratch (forget the previous model)",
                        variable=self.fresh_var).grid(row=2, column=0, columnspan=2, sticky="w", padx=6)
        self.train_btn = ttk.Button(t, text="Start training", command=self.toggle_train)
        self.train_btn.grid(row=3, column=0, sticky="w", padx=6, pady=6)
        self.train_state = ttk.Label(t, text="Not running.", wraplength=620, justify="left")
        self.train_state.grid(row=3, column=1, sticky="w", padx=6)
        self.model_lbl = ttk.Label(t, text="", wraplength=780, justify="left")
        self.model_lbl.grid(row=4, column=0, columnspan=3, sticky="w", padx=6, pady=4)

    def _build_live_tab(self, nb):
        t = ttk.Frame(nb)
        nb.add(t, text="  3. Live  ")
        ttk.Label(t, text=HELP_LIVE, justify="left", wraplength=780).grid(row=0, column=0, columnspan=6, sticky="w", padx=6, pady=4)
        self.live_btn = ttk.Button(t, text="Start live tracking", command=self.toggle_live)
        self.live_btn.grid(row=1, column=0, sticky="w", padx=6, pady=4)
        self.cal_btn = ttk.Button(t, text="Quick calibrate (15 s)", command=self.start_calibrate)
        self.cal_btn.grid(row=1, column=1, sticky="w", padx=6, pady=4)
        ttk.Button(t, text="Mouth: learn neutral face (3 s)", command=self.mouth_neutral).grid(
            row=1, column=2, sticky="w", padx=6, pady=4)
        self.align_var = tk.BooleanVar(value=bool(self.cfg["live"].get("auto_align", True)))
        ttk.Checkbutton(t, text="Keep gaze aligned", variable=self.align_var, command=self._toggle_align).grid(
            row=1, column=3, sticky="w", padx=6, pady=4)
        self.slip_var = tk.BooleanVar(value=bool(self.cfg["live"].get("slip_follow", True)))
        ttk.Checkbutton(t, text="Follow headset slips", variable=self.slip_var, command=self._toggle_slip).grid(
            row=1, column=4, sticky="w", padx=6, pady=4)
        self.live_state = ttk.Label(t, text="Not running.")
        self.live_state.grid(row=4, column=0, columnspan=4, sticky="w", padx=6)
        bars = ttk.Frame(t)
        bars.grid(row=2, column=0, columnspan=3, sticky="w", padx=6, pady=4)
        self.bars = {}
        names = [("open_l", "Left open", 0, 1), ("open_r", "Right open", 0, 1),
                 ("squint_l", "Left squint", 0, 1), ("squint_r", "Right squint", 0, 1),
                 ("wide_l", "Left wide", 0, 1), ("wide_r", "Right wide", 0, 1),
                 ("left_yaw", "Gaze left/right", -40, 40), ("left_pitch", "Gaze up/down", -35, 35),
                 ("vergence", "Vergence °", -2, 8), ("pupil_l", "Pupil size", 0, 1)]
        for i, (k, label, lo, hi) in enumerate(names):
            self.bars[k] = Bar(bars, label, i % 5, (i // 5) * 3, lo, hi,
                               "#80e080" if k.startswith("open") else "#5fb0ff")
        self.gaze_c = tk.Canvas(t, width=170, height=140, bg="#151515", highlightthickness=0)
        self.gaze_c.grid(row=2, column=3, padx=8, pady=4, sticky="n")
        adj = ttk.LabelFrame(t, text="Adjust (saved automatically)")
        adj.grid(row=3, column=0, columnspan=4, sticky="we", padx=6, pady=4)
        self.adj_vars = {}
        for i, (key, label, lo, hi) in enumerate((("pitch_offset_deg", "Gaze up / down", -10, 10),
                                                  ("yaw_offset_deg", "Gaze left / right", -10, 10),
                                                  ("gaze_gain", "Gaze strength", 0.5, 2.0))):
            ttk.Label(adj, text=label, width=16).grid(row=i, column=0, sticky="w", padx=4)
            var = tk.DoubleVar(value=float(self.cfg["live"].get(key, 0.0)))
            val = ttk.Label(adj, width=6)
            sc = ttk.Scale(adj, from_=lo, to=hi, variable=var, length=300,
                           command=lambda v, k=key, var=var, lbl=val: self._adjust(k, var, lbl))
            sc.grid(row=i, column=1, padx=4, pady=1)
            val.grid(row=i, column=2, sticky="w")
            val.configure(text=f"{var.get():+.1f}" if "offset" in key else f"{var.get():.2f}x")
            self.adj_vars[key] = var
        ttk.Button(adj, text="Reset", command=self._reset_adjust).grid(row=0, column=3, padx=8)
        self.gaze_c.create_line(85, 0, 85, 140, fill="#333")
        self.gaze_c.create_line(0, 70, 170, 70, fill="#333")
        self.dot_l = self.gaze_c.create_oval(0, 0, 0, 0, fill="#ff7070", width=0)
        self.dot_r = self.gaze_c.create_oval(0, 0, 0, 0, fill="#70a0ff", width=0)

    def _build_sections_tab(self, nb):
        from eyetrack.sections import QUICK_MEASURES, SECTIONS
        t = ttk.Frame(nb)
        nb.add(t, text="  4. Calibration sections  ")
        ttk.Label(t, text=HELP_SECTIONS, justify="left", wraplength=780).grid(
            row=0, column=0, columnspan=3, sticky="w", padx=6, pady=4)
        self.section_done = {}
        for i, s in enumerate(list(SECTIONS) + list(QUICK_MEASURES)):
            ttk.Button(t, text=f"{s.name} (about {s.seconds} s)", width=30,
                       command=lambda sid=s.id, q=s in QUICK_MEASURES: self.start_section(sid, quick=q)).grid(
                row=i + 1, column=0, sticky="w", padx=6, pady=2)
            ttk.Label(t, text=s.what, wraplength=420, justify="left").grid(row=i + 1, column=1, sticky="w", padx=6)
            done = ttk.Label(t, text="", foreground="#808080")
            done.grid(row=i + 1, column=2, sticky="w", padx=6)
            self.section_done[s.id] = done
        row = len(SECTIONS) + len(QUICK_MEASURES) + 1
        self.section_stop = ttk.Button(t, text="Stop", command=self.stop_event.set, state="disabled")
        self.section_stop.grid(row=row, column=0, sticky="w", padx=6, pady=6)
        self.section_state = ttk.Label(t, text="", wraplength=620, justify="left")
        self.section_state.grid(row=row, column=1, columnspan=2, sticky="w", padx=6)
        self.section_msg = ""

    def _update_sections_view(self):
        from eyetrack.calibration import EyeCalibration
        cal = EyeCalibration.load(self.models_dir / "calibration.json")
        for sid, lbl in self.section_done.items():
            when = cal.done(sid)
            lbl.configure(text=f"done {when.strftime('%d %b %H:%M')}" if when else "not done yet")
        running = self.busy == "section"
        self.section_stop.configure(state="normal" if running else "disabled")
        self.section_state.configure(text="Running in the headset..." if running else self.section_msg)

    def log(self, msg):
        self.log_q.put(str(msg) + "\n")

    # ------------------------------------------------------------------ loops
    def _tick(self):
        self._drain_log()
        self._update_previews()
        self._update_prompt_window()
        if self.busy is None:
            if str(self.rec_btn["text"]) != self.rec_btn_text:
                self.rec_btn.configure(text=self.rec_btn_text)
                self.rec_state.configure(text="Finished." if self.last_folder else "")
            if str(self.cal_btn["text"]) != "Quick calibrate (15 s)":
                self.cal_btn.configure(text="Quick calibrate (15 s)")
        self._update_live_view()
        self.root.after(TICK_MS, self._tick)

    def _slow_tick(self):
        try:
            self._update_train_view()
            self._update_sections_view()
            from eyetrack.recordings import list_recordings
            recs = list_recordings(self.data_dir) if self.data_dir.exists() else []
            n = sum(1 for r in recs if r.complete)
            self.sessions_lbl.configure(text=f"{n} complete recording(s) so far.")
            from eyetrack.protocol import NICE
            weak = self._weak_phases()
            self.topup_lbl.configure(text=("Practises what the model is weakest at right now: "
                                           + ", ".join(dict.fromkeys(NICE.get(p, p) for p in weak)))
                                     if weak else "Practises the model's weakest spots (none flagged yet: "
                                     "it does a general touch-up).")
            st = self.vis.status()
            warn = [f"{e.capitalize()}: {', '.join(i)}" for e, i in sorted(st.items()) if i]
            self.eye_warn.configure(text=("No eye visible!\n" + "\n".join(warn)) if warn else "")
        except Exception:
            pass
        self.root.after(1000, self._slow_tick)

    def _drain_log(self):
        chunks = []
        while True:
            try:
                chunks.append(self.log_q.get_nowait())
            except queue.Empty:
                break
        if chunks:
            try:
                with open(LOG_PATH, "a", encoding="utf-8") as f:
                    f.write("".join(chunks))
            except OSError:
                pass
            self.log_box.configure(state="normal")
            self.log_box.insert("end", "".join(chunks))
            # keep the box from growing forever
            if int(self.log_box.index("end-1c").split(".")[0]) > 2000:
                self.log_box.delete("1.0", "500.0")
            self.log_box.see("end")
            self.log_box.configure(state="disabled")

    def _update_previews(self):
        for eye, reader in self.readers.items():
            seq, _, jpeg = reader.get_latest()
            st = self.cam_status[eye]
            if jpeg is None:
                err = reader.last_error or "waiting for frames"
                st.configure(text=f"No stream ({err[:60]})", fg="#ff8080")
                continue
            fps = reader.fps()
            st.configure(text=f"{fps:5.0f} fps", fg="#80ff80" if fps >= 30 else "#ffd060")
            self.vis.feed(eye, jpeg)
            if seq == self.shown_seq[eye]:
                continue
            self.shown_seq[eye] = seq
            img = decode_gray(jpeg)
            if img is None:
                continue
            if self.live is not None and self.live.predictor.ready:
                img = self._overlay(eye, img)
            pil = Image.fromarray(img)
            pil.thumbnail((PREVIEW_H, PREVIEW_H))
            tk_img = ImageTk.PhotoImage(pil)
            lbl = self.cam_labels[eye]
            lbl.configure(image=tk_img)
            lbl.image = tk_img
            self.preview_updates += 1

    def _overlay(self, eye, gray):
        """Live view: pupil circle + what the model reads, drawn over the camera image."""
        import cv2
        img = cv2.cvtColor(cv2.resize(gray, (PREVIEW_H, PREVIEW_H)), cv2.COLOR_GRAY2RGB)
        k = PREVIEW_H / gray.shape[1]
        state, raw, _ = self.live.snapshot()
        s = "l" if eye == "left" else "r"
        r = raw.get(eye, {})
        if state.get(f"open_{s}", 1) > 0.5:
            from eyetrack.pupil import measure_pupil
            near = None
            pu = r.get("pupil")
            if pu and pu[2] >= 0.5:   # the model's own pupil point: look for the blob there
                near = self.live.predictor.input_to_camera(eye, pu[0], pu[1], gray.shape[1], gray.shape[0],
                                                           state.get("slip_" + s))
            m = measure_pupil(gray, near=near) if near is not None or pu is None else None
            if m:
                (cx, cy), d = m[1], m[0]
                cv2.circle(img, (int(cx * k), int(cy * k)), max(2, int(d * k / 2)), (255, 60, 60), 2)
            if near is not None:
                cv2.drawMarker(img, (int(near[0] * k), int(near[1] * k)), (255, 255, 0), cv2.MARKER_CROSS, 10, 1)
            elif m:
                cv2.drawMarker(img, (int(cx * k), int(cy * k)), (255, 255, 0), cv2.MARKER_CROSS, 10, 1)
        h = img.shape[0]
        # bars along the bottom: open (green), squint (orange), wide (cyan), brows (magenta)
        items = [("open", state.get(f"open_{s}", 0), (80, 220, 80)),
                 ("squint", state.get(f"squint_{s}", 0), (255, 160, 40)),
                 ("wide", state.get(f"wide_{s}", 0), (40, 220, 255))]
        for i, (name, v, col) in enumerate(items):
            y = h - 12 - 16 * (len(items) - 1 - i)
            cv2.rectangle(img, (52, y - 9), (52 + int(110 * max(0, min(1, v))), y), col, -1)
            cv2.putText(img, name, (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(img, f"gaze {r.get('yaw', 0):+.0f} {r.get('pitch', 0):+.0f}", (4, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        return img

    def _update_prompt_window(self):
        if self.prompt_close:
            self.prompt_close = False
            self.prompt_image = None
            if self.prompt_win is not None:
                self.prompt_win.destroy()
                self.prompt_win = None
            return
        img = self.prompt_image
        if img is None:
            return
        self.prompt_image = None
        if self.prompt_win is None:
            self.prompt_win = tk.Toplevel(self.root)
            self.prompt_win.title("Prompts (preview)")
            self.prompt_win.protocol("WM_DELETE_WINDOW", self.stop_event.set)
            self.prompt_label = tk.Label(self.prompt_win, bg="#000000")
            self.prompt_label.pack()
        bg = Image.new("RGBA", img.size, (0, 0, 0, 255))
        shown = Image.alpha_composite(bg, img.convert("RGBA")).convert("RGB")
        shown.thumbnail((700, 700))
        tk_img = ImageTk.PhotoImage(shown)
        self.prompt_label.configure(image=tk_img)
        self.prompt_label.image = tk_img

    def _update_live_view(self):
        if self.live is None:
            return
        state, raw, fps = self.live.snapshot()
        if not self.live.predictor.ready:
            self.live_state.configure(text="Waiting for a trained model (Train tab)...")
            return
        port = self.cfg["live"]["osc_port"]
        extra = ""
        if state.get("headset_moved"):
            extra = "   HEADSET MOVED - press Quick calibrate"
        elif state.get("align_phase") == "realign":
            extra = "   headset put on again: re-aligning the gaze..."
        elif abs(state.get("align_yaw") or 0) + abs(state.get("align_pitch") or 0) > 0.3:
            extra = f"   keeping gaze aligned {state.get('align_yaw') or 0:+.1f}° / {state.get('align_pitch') or 0:+.1f}°"
        from eyetrack.live import slip_text
        slip = slip_text(state)
        if slip:
            extra += "   " + slip
        self.live_state.configure(text=f"Running at {fps:.0f} Hz, sending to VRCFT.{extra}")
        for k, b in self.bars.items():
            b.set(state.get(k))

        def place(dot, yaw, pitch):
            if yaw is None:
                return
            x = 85 + 85 * max(-1, min(1, yaw / 40))
            y = 70 - 70 * max(-1, min(1, pitch / 35))
            self.gaze_c.coords(dot, x - 5, y - 5, x + 5, y + 5)
        place(self.dot_l, state.get("left_yaw"), state.get("left_pitch"))
        place(self.dot_r, state.get("right_yaw"), state.get("right_pitch"))

    def _update_train_view(self):
        running = self.train_proc is not None and self.train_proc.poll() is None
        if not running and self.train_proc is not None:
            self.train_proc = None
        done = self._train_exit
        if done is not None and not running:
            self._train_exit = None
            self._train_finished(*done)
        self.train_btn.configure(text="Stop training" if running else "Start training")
        sp = self.models_dir / "train_status.json"
        if running and sp.exists():
            try:
                st = json.loads(sp.read_text(encoding="utf-8"))
                self.train_state.configure(text=st.get("message", ""))
            except (OSError, ValueError):
                pass
        elif not running and not self.train_done_text:
            self.train_state.configure(text="Not running.")
        elif not running:
            self.train_state.configure(text=self.train_done_text)
        mp = self.models_dir / "model_meta.json"
        if mp.exists():
            try:
                m = json.loads(mp.read_text(encoding="utf-8"))
                from_m = m.get("metrics") or {}
                parts = [f"Current model: saved {m.get('exported', '?')}, {m.get('train_images', '?')} training images."]
                if from_m.get("gaze_err_deg") is not None:
                    parts.append(f"Gaze error {from_m['gaze_err_deg']:.2f}° (Quest Pro is roughly 1.5-2°).")
                if from_m.get("blink_accuracy") is not None:
                    parts.append(f"Open/closed right {from_m['blink_accuracy'] * 100:.0f}% of the time.")
                self.model_lbl.configure(text=" ".join(parts))
            except (OSError, ValueError):
                pass
        else:
            self.model_lbl.configure(text="No model trained yet.")

    # ------------------------------------------------------------------ record
    def _display_factory(self):
        if self.monitor_var.get():
            return lambda geo: WindowPromptDisplay(self)
        return SteamVRDisplay

    def toggle_record(self):
        if self.busy == "record":
            self.stop_event.set()
            self.rec_state.configure(text="Stopping...")
            return
        if self.busy:
            self.log("Wait for the calibration to finish first.")
            return
        self.start_recording(self.quick_var.get(), self.monitor_var.get(), self.note_var.get())

    def start_recording(self, quick, on_monitor, note, max_seconds=None, steps=None):
        self.stop_event.clear()
        self.busy = "record"
        self.rec_btn.configure(text="Stop")
        self.rec_state.configure(text="Recording... put the headset on." if not on_monitor else "Recording...")
        factory = (lambda geo: WindowPromptDisplay(self)) if on_monitor else SteamVRDisplay
        self.worker = threading.Thread(target=self._record_worker,
                                       args=(quick, factory, note, max_seconds, steps), daemon=True)
        self.worker.start()

    def _weak_phases(self):
        try:
            m = json.loads((self.models_dir / "model_meta.json").read_text(encoding="utf-8"))
            return m.get("weak_phases") or []
        except (OSError, ValueError):
            return []

    def start_topup(self):
        if self.busy:
            self.log("Wait for the current recording / calibration to finish first.")
            return
        from eyetrack.protocol import build_topup
        steps = build_topup(self.cfg["recorder"], self._weak_phases())
        self.stop_event.clear()
        self.busy = "record"
        self.rec_btn.configure(text="Stop")
        self.rec_state.configure(text="Top-up recording... put the headset on.")
        factory = self._display_factory()
        self.worker = threading.Thread(target=self._record_worker,
                                       args=(False, factory, "top-up", None, steps), daemon=True)
        self.worker.start()

    def _record_worker(self, quick, factory, note, max_seconds, steps=None):
        try:
            folder = run_session(self.cfg, (self.readers["left"], self.readers["right"]), factory, quick=quick,
                                 note=note, ipd=self.cfg["model"]["ipd_mm"], stop_event=self.stop_event,
                                 log=self.log, max_seconds=max_seconds, steps=steps)
            if folder:
                self.last_folder = folder
                summarize(folder, log=self.log)
        except Exception:
            self.log(traceback.format_exc())
        finally:
            self.busy = None

    # ------------------------------------------------------------------ train
    def _trainer_cmd(self):
        if getattr(sys, "frozen", False):
            py = SOURCE_ROOT / "build-tools" / "venv" / "Scripts" / "python.exe"
            if not py.exists():
                return None
            py = str(py)
        else:
            py = sys.executable
        return [py, "-u", "-m", "facet_eye.train", "--data", str(self.data_dir), "--out", str(self.models_dir),
                "--ipd", str(self.cfg["model"]["ipd_mm"])]

    def toggle_train(self):
        if self.train_proc is not None and self.train_proc.poll() is None:
            self.models_dir.mkdir(parents=True, exist_ok=True)
            (self.models_dir / "stop_training").write_text("stop", encoding="utf-8")
            self.log("Stopping training after this round. The best model so far stays.")
            return
        cmd = self._trainer_cmd()
        if cmd is None:
            self.log("The training tools aren't installed. Run 'Build App.bat' again (it installs them).")
            return
        fresh_flag = self.models_dir / FRESH_FLAG
        if self.fresh_var.get() or fresh_flag.exists():
            cmd.append("--fresh")
            self.fresh_var.set(False)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        flags = 0x08000000 if sys.platform == "win32" else 0  # CREATE_NO_WINDOW
        before = self._model_mtime()
        try:
            self.train_proc = subprocess.Popen(cmd, cwd=str(SOURCE_ROOT), stdout=subprocess.PIPE,
                                               stderr=subprocess.STDOUT, env=env, creationflags=flags,
                                               text=True, encoding="utf-8", errors="replace", bufsize=1)
        except OSError as exc:
            self.log(f"Couldn't start training: {exc}")
            return
        self.train_done_text = ""
        self.log("Training started" + (" from scratch." if "--fresh" in cmd else "."))
        threading.Thread(target=self._pipe_log, args=(self.train_proc, before), daemon=True).start()

    def _model_mtime(self):
        try:
            return (self.models_dir / "model.onnx").stat().st_mtime
        except OSError:
            return None

    def _pipe_log(self, proc, model_before):
        for line in proc.stdout:
            self.log("[train] " + line.rstrip())
        proc.wait()
        self._train_exit = (proc.returncode, model_before)   # handled on the UI thread (_update_train_view)

    def _train_finished(self, code, model_before):
        """What a training run ended with (facet_eye.train exit codes), and the calibration measured again after a new model."""
        new_model = code == 0 and self._model_mtime() not in (None, model_before)
        if code == 1:
            text = "Not enough recordings to train yet. Record another session first."
        elif code == 0:
            text = ("Training finished; the new model is in use." if new_model
                    else "Training finished; the model did not improve, so the previous one stays.")
        elif code == 4:
            text = "Training finished; the current model scored better on the held-out recording, so it stays."
        elif code == 3:
            text = "Training stopped before a new model was saved; the current one stays."
        else:
            text = f"Training stopped (exit {code}). See the log."
        self.train_done_text = text
        self.log(text)
        if new_model:
            try:
                (self.models_dir / FRESH_FLAG).unlink(missing_ok=True)
            except OSError:
                pass
            threading.Thread(target=self._recalibrate_worker, daemon=True).start()

    def _recalibrate_worker(self):
        try:
            from eyetrack.recalibrate import recalibrate
            changed, summary = recalibrate(self.models_dir, self.data_dir, log=self.log)
            self.log(summary)
            if changed:
                self.train_done_text += " " + summary
                live = self.live
                if live is not None:
                    from eyetrack.calibration import EyeCalibration
                    live.set_calibration(EyeCalibration.load(self.models_dir / "calibration.json"))
        except Exception:
            self.log(traceback.format_exc())

    # ------------------------------------------------------------------ live
    def toggle_live(self):
        if self.live is not None:
            self.live.stop()
            self.live = None
            self.live_btn.configure(text="Start live tracking")
            self.live_state.configure(text="Not running.")
            for b in self.bars.values():
                b.set(None)
            return
        try:
            from eyetrack.live import LiveTracker
            self.live = LiveTracker(self.cfg, (self.readers["left"], self.readers["right"]), log=self.log).start()
        except Exception:
            self.log(traceback.format_exc())
            self.live = None
            return
        self.live_btn.configure(text="Stop live tracking")
        self.log("Live tracking started. In VRCFT, use the Dream Air Eye Tracking module (or the EyeTrackVR module) "
                 "and turn off other eye tracking modules: only one module can supply eyes.")

    def _toggle_align(self):
        v = bool(self.align_var.get())
        self.cfg["live"]["auto_align"] = v   # live tracking reads this every frame
        save_setting("live", "auto_align", v)

    def _toggle_slip(self):
        v = bool(self.slip_var.get())
        self.cfg["live"]["slip_follow"] = v   # live tracking reads this every frame
        save_setting("live", "slip_follow", v)

    def _busy_reason(self):
        if self.train_proc is not None and self.train_proc.poll() is None:
            return "Training is running. Stop it first, then delete recordings."
        if self.busy:
            return "A recording or calibration is running. Stop it first, then delete recordings."
        return None

    def open_recordings(self):
        from eyetrack.recordings_window import open_recordings_window

        def changed(removed):
            self.models_dir.mkdir(parents=True, exist_ok=True)
            (self.models_dir / FRESH_FLAG).write_text(time.strftime("%Y-%m-%dT%H:%M:%S"), encoding="utf-8")
            self.log(f"Deleted {len(removed)} recording(s). The next training starts fresh.")
        open_recordings_window(self.root, self.data_dir, on_changed=changed, is_busy=self._busy_reason, log=self.log)

    def open_marker(self):
        from eyetrack.marker_window import open_marker_window
        models = self.models_dir

        def model_factory():   # runs on the window's worker thread: a model of its own, not the live tracker's
            if not (models / "model.onnx").exists():
                return None
            from eyetrack.live import Predictor
            p = Predictor(models, log=self.log)   # loads model.onnx before returning
            return p if p.ready else None
        open_marker_window(self.root, self.data_dir, model_factory, log=self.log)

    def _adjust(self, key, var, lbl):
        v = round(float(var.get()), 1 if "offset" in key else 2)
        self.cfg["live"][key] = v  # live tracking reads this every frame
        lbl.configure(text=f"{v:+.1f}" if "offset" in key else f"{v:.2f}x")
        if getattr(self, "_save_job", None):
            self.root.after_cancel(self._save_job)
        self._save_job = self.root.after(500, lambda: save_setting("live", key, v))

    def _reset_adjust(self):
        for key, var in self.adj_vars.items():
            var.set(1.0 if key == "gaze_gain" else 0.0)
            self.cfg["live"][key] = var.get()
            save_setting("live", key, var.get())

    def mouth_neutral(self):
        """Tells our VRCFT module to learn your relaxed mouth for 3 seconds."""
        import socket
        try:
            from eyetrack.overlay import Voice
            v = Voice()
            v.say("Relax your face with your mouth gently closed.")
            threading.Timer(6.0, v.close).start()
        except Exception:
            pass

        def send():
            time.sleep(2.0)  # time to relax after the voice prompt
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.sendto(b"DAMN", ("127.0.0.1", self.cfg["live"].get("module_port", 8890)))
            self.log("Learning your neutral mouth for 3 seconds... keep your face relaxed.")
        threading.Thread(target=send, daemon=True).start()

    def start_calibrate(self):
        if self.busy == "calibrate":
            self.stop_event.set()
            return
        if self.busy:
            self.log("Wait for the recording to finish first.")
            return
        if self.live is None:
            self.toggle_live()
            if self.live is None:
                return
        if not self.live.predictor.ready:
            self.log("No trained model yet. Record a session and train first.")
            return
        self.stop_event.clear()
        self.busy = "calibrate"
        self.cal_btn.configure(text="Cancel calibration")
        factory = self._display_factory()
        self.worker = threading.Thread(target=self._calib_worker, args=(factory,), daemon=True)
        self.worker.start()

    def _calib_worker(self, factory):
        display = None
        try:
            geo = make_geometry(self.cfg["recorder"])
            display = factory(geo)
            self.live.quick_calibrate(display, Renderer(geo), log=self.log, stop_event=self.stop_event)
        except Exception:
            self.log(traceback.format_exc())
        finally:
            if display is not None:
                try:
                    display.close()
                except Exception:
                    pass
            self.busy = None

    def start_section(self, section_id, quick=False):
        """One calibration section (or Recentre / Neutral face) in the headset: measured from live tracking, saved into
        calibration.json and used at once. A section's frames are kept as a recording too."""
        if self.busy:
            self.log("Wait for the current recording / calibration to finish first.")
            return
        if self.live is None:
            self.toggle_live()
            if self.live is None:
                return
        if not self.live.predictor.ready:
            self.log("No trained model yet. Record a session and train first.")
            return
        self.stop_event.clear()
        self.busy = "section"
        self.section_msg = ""
        factory = self._display_factory()
        self.worker = threading.Thread(target=self._section_worker, args=(section_id, quick, factory), daemon=True)
        self.worker.start()

    def _section_worker(self, section_id, quick, factory):
        try:
            from eyetrack.sections import run_quick_measure, run_section
            run = run_quick_measure if quick else run_section
            _, self.section_msg = run(section_id, self.cfg, self.live, (self.readers["left"], self.readers["right"]),
                                      factory, self.models_dir, stop_event=self.stop_event, log=self.log)
        except Exception:
            self.log(traceback.format_exc())
        finally:
            self.busy = None

    # ------------------------------------------------------------------ misc
    def open_contact_sheet(self):
        if self.last_folder and (self.last_folder / "contact_sheet.jpg").exists():
            _open_path(self.last_folder / "contact_sheet.jpg")
        else:
            self.log("No session recorded yet in this run. Use 'Open recordings folder' for older ones.")

    def _open_dir(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        _open_path(folder)

    def open_settings(self):
        path = ensure_config_file()
        self.log(f"Settings file: {path}  (restart the app after changing it)")
        if sys.platform == "win32":
            subprocess.Popen(["notepad.exe", str(path)])
        else:
            _open_path(path)

    def on_close(self):
        self.stop_event.set()
        if self.worker and self.worker.is_alive():
            self.worker.join(timeout=5)
        if self.live is not None:
            self.live.stop()
        if self.train_proc is not None and self.train_proc.poll() is None:
            try:
                (self.models_dir / "stop_training").write_text("stop", encoding="utf-8")
                self.train_proc.wait(timeout=20)
            except Exception:
                self.train_proc.kill()
        for reader in self.readers.values():
            reader.stop()
        self.root.destroy()


def _open_path(path):
    if sys.platform == "win32":
        os.startfile(str(path))
    else:
        subprocess.Popen(["xdg-open", str(path)])


# ---------------------------------------------------------------------- self-test (used by Build App.bat)
def run_selftest(root, app, result_path):
    """Checks the stream preview, a short recording, live-tracking parts and the training tools."""
    checks = {}
    done = []

    def finish():
        if done:
            return
        done.append(True)
        ok = all(v for k, v in checks.items() if not k.startswith("info_"))
        lines = [f"{'PASS' if ok else 'FAIL'}"] + [f"{k}: {v}" for k, v in checks.items()]
        result_path.write_text("\n".join(lines), encoding="utf-8")
        app.exit_code = 0 if ok else 1
        app.on_close()

    def after_record():
        if app.busy:
            root.after(300, after_record)
            return
        folder = app.last_folder
        rows = 0
        if folder and (folder / "labels.csv").exists():
            rows = sum(1 for _ in open(folder / "labels.csv", encoding="utf-8")) - 1
        checks["recording_saved_frames"] = rows > 50
        checks["contact_sheet"] = bool(folder and (folder / "contact_sheet.jpg").exists())
        try:
            import onnxruntime  # noqa: F401
            from eyetrack.live import PostProcessor, to_etvr
            pp = PostProcessor(app.cfg["live"])
            fake = {e: dict(yaw=5.0, pitch=2.0, logvar=-2.0, open=1.0, squint=0.0, wide=0.0) for e in ("left", "right")}
            out = pp(fake, 1.0)
            checks["live_parts"] = abs(to_etvr(out, app.cfg["live"])["EyeLidLeft"] - 1.0) < 1e-3
        except Exception as exc:
            checks["live_parts"] = False
            checks["info_live_error"] = repr(exc)
        cmd = app._trainer_cmd()
        checks["info_training_tools_found"] = cmd is not None
        finish()

    def after_preview():
        checks["left_stream"] = app.readers["left"].fps() > 10
        checks["right_stream"] = app.readers["right"].fps() > 10
        checks["preview_drawn"] = app.preview_updates > 10
        from eyetrack.protocol import fixations, message
        rc = app.cfg["recorder"]
        steps = [message("intro", 1.5, "Self-test")] + fixations(rc, [(0.0, 0.0), (10.0, 5.0), (-10.0, -5.0)], "grid")
        app.start_recording(quick=True, on_monitor=True, note="selftest", max_seconds=40, steps=steps)
        root.after(1000, after_record)

    root.after(4000, after_preview)
    root.after(90000, lambda: (checks.setdefault("timeout", False), finish()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args, _ = ap.parse_known_args()

    log_q_early = queue.Queue()
    if sys.stdout is None or getattr(sys, "frozen", False):
        sys.stdout = sys.stderr = QueueWriter(log_q_early)

    if args.selftest:
        from eyetrack.fake_stream import FakeStreamServer
        port = 5599
        FakeStreamServer(port=port, fps=120).start()
        cfg = load_config()
        cfg["stream"]["left_url"] = f"http://127.0.0.1:{port}/left.mjpg"
        cfg["stream"]["right_url"] = f"http://127.0.0.1:{port}/right.mjpg"
        tmp = Path(tempfile.mkdtemp(prefix="eyetrack_selftest_"))
        cfg["recorder"]["data_dir"] = str(tmp / "sessions")
        cfg["model"]["models_dir"] = str(tmp / "models")
    else:
        ensure_config_file()
        cfg = load_config()

    root = tk.Tk()
    app = App(root, cfg, selftest=args.selftest)
    app.exit_code = 0
    while not log_q_early.empty():
        app.log_q.put(log_q_early.get())
    if isinstance(sys.stdout, QueueWriter):
        sys.stdout.q = sys.stderr.q = app.log_q
    app.log(f"Config: {CONFIG_PATH}")

    if args.selftest:
        run_selftest(root, app, resolve_path("selftest_result.txt"))
    root.mainloop()
    sys.exit(app.exit_code)


if __name__ == "__main__":
    main()
