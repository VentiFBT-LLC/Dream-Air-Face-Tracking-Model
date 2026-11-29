"""Dream Air Eye Tracking: the desktop app (built into EyeTracking.exe).

Shows both eye cameras from SRanibro with live fps, and records training
sessions with one button. Run from source with:  python app.py
"""
import argparse
import io
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from eyetrack import __version__
from eyetrack.config import CONFIG_PATH, ensure_config_file, load_config, resolve_path
from eyetrack.inspect_session import summarize
from eyetrack.mjpeg import LatestFrameReader, decode_gray
from eyetrack.overlay import SteamVRDisplay
from eyetrack.recorder import run_session

PREVIEW_H = 220
LOG_PATH = resolve_path("app_log.txt")  # next to the app, so problems can be checked remotely
TICK_MS = 33

HELP_TEXT = (
    "1. Start SteamVR and SRanibro.\n"
    "2. In SRanibro: Settings > Output > tick 'Enable HTTP output' "
    "(leave 'Camera streaming only' off).\n"
    "3. Both eyes should appear below. Then press Record session and put the headset on.\n"
    "Record 4-6 sessions, taking the headset off and back on between each."
)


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
    """Shows the recording prompts in a window instead of VR. Safe to call from the recording thread."""

    def __init__(self, app):
        self.app = app

    def show(self, img):
        self.app.prompt_image = img

    def poll(self):
        return not self.app.stop_event.is_set()

    def close(self):
        self.app.prompt_close = True


class App:
    def __init__(self, root, cfg, selftest=False):
        self.root = root
        self.cfg = cfg
        self.selftest = selftest
        self.log_q = queue.Queue()
        self.stop_event = threading.Event()
        self.recording = False
        self.record_thread = None
        self.last_folder = None
        self.prompt_image = None
        self.prompt_close = False
        self.prompt_win = None
        self.preview_updates = 0

        s = cfg["stream"]
        self.readers = {
            "left": LatestFrameReader(s["left_url"], "left", s["timeout_s"], s["reconnect_delay_s"]).start(),
            "right": LatestFrameReader(s["right_url"], "right", s["timeout_s"], s["reconnect_delay_s"]).start(),
        }
        self.shown_seq = {"left": 0, "right": 0}
        self._build_ui()
        self.root.after(TICK_MS, self._tick)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        r = self.root
        r.title(f"Dream Air Eye Tracking  v{__version__}")
        r.minsize(600, 500)
        r.geometry("820x760")
        r.protocol("WM_DELETE_WINDOW", self.on_close)
        pad = {"padx": 8, "pady": 4}

        ttk.Label(r, text=HELP_TEXT, justify="left", wraplength=740).pack(anchor="w", **pad)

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

        ctl = ttk.LabelFrame(r, text="Record a training session")
        ctl.pack(fill="x", **pad)
        self.quick_var = tk.BooleanVar(value=False)
        self.monitor_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(ctl, text="Quick test (about 1.5 minutes)", variable=self.quick_var).grid(
            row=0, column=0, sticky="w", padx=6, pady=2)
        ttk.Checkbutton(ctl, text="Show prompts on the monitor instead of in VR", variable=self.monitor_var).grid(
            row=0, column=1, sticky="w", padx=6, pady=2)
        ttk.Label(ctl, text="Note (optional):").grid(row=1, column=0, sticky="w", padx=6)
        self.note_var = tk.StringVar()
        ttk.Entry(ctl, textvariable=self.note_var, width=50).grid(row=1, column=1, sticky="we", padx=6, pady=2)
        self.rec_btn = ttk.Button(ctl, text="Record session", command=self.toggle_record)
        self.rec_btn.grid(row=2, column=0, sticky="w", padx=6, pady=6)
        self.rec_state = ttk.Label(ctl, text="")
        self.rec_state.grid(row=2, column=1, sticky="w", padx=6)

        btns = ttk.Frame(r)
        btns.pack(fill="x", **pad)
        ttk.Button(btns, text="Open recordings folder", command=self.open_recordings).pack(side="left", padx=4)
        ttk.Button(btns, text="Open last sample frames", command=self.open_contact_sheet).pack(side="left", padx=4)
        ttk.Button(btns, text="Settings", command=self.open_settings).pack(side="left", padx=4)

        logf = ttk.LabelFrame(r, text="Log")
        logf.pack(fill="both", expand=True, **pad)
        self.log_box = tk.Text(logf, height=10, wrap="word", state="disabled", bg="#151515", fg="#d8d8d8")
        sb = ttk.Scrollbar(logf, command=self.log_box.yview)
        self.log_box.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.log_box.pack(fill="both", expand=True)

    def log(self, msg):
        self.log_q.put(str(msg) + "\n")

    # ------------------------------------------------------------------ loop
    def _tick(self):
        self._drain_log()
        self._update_previews()
        self._update_prompt_window()
        if not self.recording and str(self.rec_btn["text"]) != "Record session":
            self.rec_btn.configure(text="Record session")
            self.rec_state.configure(text="Finished." if self.last_folder else "")
        self.root.after(TICK_MS, self._tick)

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
            if seq == self.shown_seq[eye]:
                continue
            self.shown_seq[eye] = seq
            img = decode_gray(jpeg)
            if img is None:
                continue
            pil = Image.fromarray(img)
            pil.thumbnail((PREVIEW_H, PREVIEW_H))
            tk_img = ImageTk.PhotoImage(pil)
            lbl = self.cam_labels[eye]
            lbl.configure(image=tk_img)
            lbl.image = tk_img
            self.preview_updates += 1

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
            self.prompt_win.title("Recording prompts (preview)")
            self.prompt_win.protocol("WM_DELETE_WINDOW", self.stop_event.set)
            self.prompt_label = tk.Label(self.prompt_win, bg="#5a5a5a")
            self.prompt_label.pack()
        bg = Image.new("RGBA", img.size, (90, 90, 90, 255))
        shown = Image.alpha_composite(bg, img).convert("RGB")
        shown.thumbnail((700, 700))
        tk_img = ImageTk.PhotoImage(shown)
        self.prompt_label.configure(image=tk_img)
        self.prompt_label.image = tk_img

    # ------------------------------------------------------------------ actions
    def toggle_record(self):
        if self.recording:
            self.stop_event.set()
            self.rec_state.configure(text="Stopping...")
            return
        self.start_recording(self.quick_var.get(), self.monitor_var.get(), self.note_var.get())

    def start_recording(self, quick, on_monitor, note, max_seconds=None):
        self.stop_event.clear()
        self.recording = True
        self.rec_btn.configure(text="Stop")
        self.rec_state.configure(text="Recording... put the headset on." if not on_monitor else "Recording...")
        self.record_thread = threading.Thread(target=self._record_worker,
                                              args=(quick, on_monitor, note, max_seconds), daemon=True)
        self.record_thread.start()

    def _record_worker(self, quick, on_monitor, note, max_seconds):
        try:
            cfg = self.cfg
            factory = (lambda geo: WindowPromptDisplay(self)) if on_monitor else SteamVRDisplay
            folder = run_session(cfg, (self.readers["left"], self.readers["right"]), factory, quick=quick,
                                 note=note, stop_event=self.stop_event, log=self.log, max_seconds=max_seconds)
            if folder:
                self.last_folder = folder
                summarize(folder, log=self.log)
        except Exception:
            self.log(traceback.format_exc())
        finally:
            self.recording = False

    def open_recordings(self):
        folder = resolve_path(self.cfg["recorder"]["data_dir"])
        folder.mkdir(parents=True, exist_ok=True)
        _open_path(folder)

    def open_contact_sheet(self):
        if self.last_folder and (self.last_folder / "contact_sheet.jpg").exists():
            _open_path(self.last_folder / "contact_sheet.jpg")
        else:
            self.log("No session recorded yet in this run. Use 'Open recordings folder' for older ones.")

    def open_settings(self):
        path = ensure_config_file()
        self.log(f"Settings file: {path}  (restart the app after changing it)")
        if sys.platform == "win32":
            subprocess.Popen(["notepad.exe", str(path)])
        else:
            _open_path(path)

    def on_close(self):
        self.stop_event.set()
        if self.record_thread and self.record_thread.is_alive():
            self.record_thread.join(timeout=5)
        for reader in self.readers.values():
            reader.stop()
        self.root.destroy()


def _open_path(path):
    if sys.platform == "win32":
        os.startfile(str(path))
    else:
        subprocess.Popen(["xdg-open", str(path)])


# ---------------------------------------------------------------------- self-test (used by the automatic build)
def run_selftest(root, app, result_path):
    """Checks the stream preview and a short recording against the built-in fake stream."""
    checks = {}
    done = []

    def finish():
        if done:
            return
        done.append(True)
        ok = all(checks.values())
        lines = [f"{'PASS' if ok else 'FAIL'}"] + [f"{k}: {v}" for k, v in checks.items()]
        result_path.write_text("\n".join(lines), encoding="utf-8")
        app.exit_code = 0 if ok else 1
        app.on_close()

    def after_record():
        if app.recording:
            root.after(300, after_record)
            return
        folder = app.last_folder
        rows = 0
        if folder and (folder / "labels.csv").exists():
            rows = sum(1 for _ in open(folder / "labels.csv", encoding="utf-8")) - 1
        checks["recording_saved_frames"] = rows > 50
        checks["contact_sheet"] = bool(folder and (folder / "contact_sheet.jpg").exists())
        finish()

    def after_preview():
        checks["left_stream"] = app.readers["left"].fps() > 10
        checks["right_stream"] = app.readers["right"].fps() > 10
        checks["preview_drawn"] = app.preview_updates > 10
        app.start_recording(quick=True, on_monitor=True, note="selftest", max_seconds=12)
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
        cfg["recorder"]["data_dir"] = tempfile.mkdtemp(prefix="eyetrack_selftest_")
    else:
        ensure_config_file()
        cfg = load_config()

    root = tk.Tk()
    app = App(root, cfg, selftest=args.selftest)
    app.exit_code = 0
    # anything printed before the window existed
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
