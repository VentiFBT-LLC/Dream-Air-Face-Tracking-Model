"""Mark your pupils: a window that shows the frames worth marking in a recording one at a time, raw and unmirrored, with the
image finder's and the model's guesses as faint hints. The user clicks the pupil, the iris edge and the eye opening, or says
closed or not visible. Marks go to the recording's labels_manual.json as they are made (eyetrack/marks.py) and the window
opens where the user left off. One window at a time.

Ported from Facet's eye tracking (app/Views/PupilMarkerWindow.xaml, app/Views/PupilMarkerWindow.xaml.cs).
License: GPL-3.0.
"""
import datetime as _dt
import math
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from PIL import Image, ImageDraw, ImageTk

from eyetrack import marks as mk

MAX_ZOOM = 16.0
DRAG_START, HIT_PX = 3.0, 8.0         # screen px a press must move before it drags; how near a point a press picks it up
IRIS_SEGMENTS = 144
VIEW_W, VIEW_H = 960, 560             # the canvas size asked for (also used before the window is laid out)

HELP = ("P pupil: click its centre. I iris: click points on its visible edge; a circle fits them, also where the lid hides it. "
        "L lids: click around the eye opening, along the upper lid and back along the lower; Enter or a click on the first "
        "point closes it. Drag a point to move it. Backspace removes the last point, Delete clears the shape, K copies the iris "
        "and outline from the previous frame of this eye. C closed · N not visible · S skip · A take the hint · "
        "← → or Enter to move · wheel zooms, right-drag moves the image.")

MARK = (0x03, 0xDA, 0xC6, 255)
IRIS_C = (0xBB, 0x86, 0xFC, 255)
LID = (0xFF, 0xEB, 0x3B, 255)
LID_FILL = (0xFF, 0xEB, 0x3B, 0x26)
FINDER = (0x4F, 0xC3, 0xF7, 0xA0)
MODEL = (0xF4, 0x8F, 0xB1, 0xB0)
LABEL_BG = (0, 0, 0, 0xA0)
STATE = (0xE1, 0xE1, 0xE1, 255)
HANDLE_FILL = (0, 0, 0, 0x90)

_current = None


class Viewport:
    """Where the camera image sits in the canvas: fitted to the view, then zoomed (1 to MAX_ZOOM times) and moved. Image
    coordinates are the camera's pixels, continuous: pixel (0, 0) spans 0..1, its centre is (0.5, 0.5)."""

    def __init__(self):
        self.view_w = self.view_h = 0.0
        self.zoom, self.pan_x, self.pan_y = 1.0, 0.0, 0.0
        self.image_w = self.image_h = 0

    @property
    def scale(self):
        if self.image_w <= 0 or self.image_h <= 0 or self.view_w <= 0 or self.view_h <= 0:
            return 1.0
        return min(self.view_w / self.image_w, self.view_h / self.image_h) * self.zoom

    def _origin(self):
        s = self.scale
        return (self.view_w - self.image_w * s) / 2 + self.pan_x, (self.view_h - self.image_h * s) / 2 + self.pan_y

    def to_image(self, sx, sy):
        ox, oy = self._origin()
        s = self.scale
        return (sx - ox) / s, (sy - oy) / s

    def to_screen(self, x, y):
        ox, oy = self._origin()
        s = self.scale
        return ox + x * s, oy + y * s

    def inside(self, x, y):
        return 0 <= x <= self.image_w and 0 <= y <= self.image_h

    def set_view(self, w, h):
        self.view_w, self.view_h = float(w), float(h)

    def set_image(self, w, h):
        """A new image size starts fitted; the same size keeps the zoom and position."""
        if w == self.image_w and h == self.image_h:
            return
        self.image_w, self.image_h = w, h
        self.reset()

    def reset(self):
        self.zoom, self.pan_x, self.pan_y = 1.0, 0.0, 0.0

    def zoom_at(self, sx, sy, factor):
        """Zooms by factor keeping the image point under (sx, sy) where it is."""
        px, py = self.to_image(sx, sy)
        self.zoom = max(1.0, min(MAX_ZOOM, self.zoom * factor))
        s = self.scale
        self.pan_x = sx - px * s - (self.view_w - self.image_w * s) / 2
        self.pan_y = sy - py * s - (self.view_h - self.image_h * s) / 2

    def pan_by(self, dx, dy):
        self.pan_x += dx
        self.pan_y += dy


def _dashed(d, pts, fill, width, on=5.0, off=4.0):
    """A dashed polyline."""
    draw_on, left = True, on
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        seg = math.hypot(x1 - x0, y1 - y0)
        pos = 0.0
        while pos < seg:
            step = min(left, seg - pos)
            if draw_on:
                a, b = pos / seg, (pos + step) / seg
                d.line([(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a), (x0 + (x1 - x0) * b, y0 + (y1 - y0) * b)],
                       fill=fill, width=width)
            pos += step
            left -= step
            if left <= 1e-9:
                draw_on = not draw_on
                left = on if draw_on else off


def _line(d, pts, fill, width, dashed=False):
    if len(pts) < 2:
        return
    if dashed:
        _dashed(d, pts, fill, width)
    else:
        d.line(pts, fill=fill, width=width, joint="curve")


def _circle(d, c, r, outline=None, fill=None, width=1, dashed=False):
    if dashed and outline is not None:
        n = max(16, int(r * 1.5))
        _dashed(d, [(c[0] + r * math.cos(2 * math.pi * i / n), c[1] + r * math.sin(2 * math.pi * i / n)) for i in range(n + 1)],
                outline, width)
        if fill is not None:
            d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=fill)
        return
    d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], outline=outline, fill=fill, width=width)


def render_view(w, h, gray, vp, mark, finder, model, hints, tool):
    """The canvas picture: the camera frame (unmirrored, pixels kept sharp), the hints faint, the frame's mark (the pupil, the
    iris points and the iris fitted to them drawn whole, dashed where it runs outside a closed eye outline, the eye outline
    shaded once closed), the current tool's points as handles. An RGB PIL image of w x h."""
    w, h = max(1, int(w)), max(1, int(h))
    out = Image.new("RGBA", (w, h), (0, 0, 0, 255))
    if gray is None:
        return out.convert("RGB")
    vp.set_view(w, h)
    s = vp.scale
    ox, oy = vp.to_screen(0, 0)
    img = Image.fromarray(gray, "L").transform((w, h), Image.AFFINE, (1 / s, 0, -ox / s, 0, 1 / s, -oy / s),
                                                resample=Image.NEAREST, fillcolor=0)
    out.paste(img.convert("RGBA"))
    layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    def S(x, y):
        return vp.to_screen(x, y)

    def label(text, at, col):
        x0, y0, x1, y1 = d.textbbox((0, 0), text)
        tw, th = x1 - x0, y1 - y0 + 4
        x, y = max(2, min(w - tw - 2, at[0])), max(2, min(h - th - 2, at[1]))
        d.rectangle([x - 2, y, x + tw + 2, y + th], fill=LABEL_BG)
        d.text((x, y + 1), text, fill=col)

    def cross(c, r, col, width):
        d.line([(c[0] - r, c[1]), (c[0] + r, c[1])], fill=col, width=width)
        d.line([(c[0], c[1] - r), (c[0], c[1] + r)], fill=col, width=width)

    def handles(pts, active, col, first_big):
        for i, p in enumerate(pts):
            c = S(p[0], p[1])
            if active:
                r = 6.5 if first_big and i == 0 else 4.5
                _circle(d, c, r, outline=STATE, fill=HANDLE_FILL, width=1)
            _circle(d, c, 2 if active else 2.5, fill=col)

    if hints and finder.has:
        c = S(finder.x, finder.y)
        r = max(4.0, finder.r * s)
        _circle(d, c, r, outline=FINDER, width=2, dashed=True)
        label(f"image {finder.confidence:.2f}", (c[0] + r + 3, c[1] + 2), FINDER)
    if hints and model.has:
        c = S(model.x, model.y)
        cross(c, 7, MODEL, 2)
        label(f"model {model.confidence:.2f}", (c[0] + 9, c[1] - 18), MODEL)
    m = mark
    if m is not None:
        opts = [S(p[0], p[1]) for p in m.outline]
        if m.outline_closed and len(opts) >= 3:
            d.polygon(opts, fill=LID_FILL)
            _line(d, opts + [opts[0]], LID, 2)
        else:
            _line(d, opts, LID, 2, dashed=True)
        f = m.iris
        if f is not None:
            clip = m.outline_closed and len(m.outline) >= 3
            run, run_in = [], None
            for i in range(IRIS_SEGMENTS + 1):
                x, y = f.at(2 * math.pi * i / IRIS_SEGMENTS)
                ins = not clip or mk.inside(m.outline, x, y)
                p = S(x, y)
                if run_in is not None and ins != run_in:
                    run.append(p)
                    _line(d, run, IRIS_C, 2, dashed=not run_in)
                    run = []
                run.append(p)
                run_in = ins
            if run_in is not None:
                _line(d, run, IRIS_C, 2, dashed=not run_in)
            _circle(d, S(f.cx, f.cy), 1.5, fill=IRIS_C)
        elif m.iris_r is not None and m.pupil is not None and not m.iris_points:
            _circle(d, S(*m.pupil), m.iris_r * s, outline=IRIS_C, width=2)   # from before the iris tool
        elif len(m.iris_points) >= mk.CIRCLE_POINTS:
            last = S(*m.iris_points[-1])
            label("points don't fit a circle yet", (last[0] + 8, last[1] + 6), IRIS_C)
        handles(m.iris_points, tool == mk.IRIS, IRIS_C, False)
        handles(m.outline, tool == mk.LIDS, LID, not m.outline_closed and len(m.outline) >= 3)
        for p in (m.lid_top, m.lid_bottom):
            if p is not None:
                _circle(d, S(*p), 3, fill=LID)
        if m.state == mk.VISIBLE and m.pupil is not None:
            c = S(*m.pupil)
            cross(c, 9, MARK, 2)
            if tool == mk.PUPIL:
                _circle(d, c, 5, outline=STATE, width=1)
        elif m.state != mk.VISIBLE:
            label("Marked: closed" if m.state == mk.CLOSED else "Marked: pupil not visible", (8, 8), STATE)
    return Image.alpha_composite(out, layer).convert("RGB")


def recording_title(folder):
    """A recording's folder name (its start time, "2026-12-12_11-56-07") as "12 Dec 2026, 11:56"."""
    name = Path(folder).name
    try:
        t = _dt.datetime.strptime(name, "%Y-%m-%d_%H-%M-%S")
        title = f"{t.day} {t:%b %Y, %H:%M}"
    except ValueError:
        title = name
    return title + (" · has marks" if (Path(folder) / mk.FILE_NAME).exists() else "")


def _deg(v):
    return ("−" if v < -0.05 else "+") + f"{abs(v):.0f}°"


class PupilMarkerWindow(tk.Toplevel):
    """Mark your pupils. model_factory: called on a background thread, returns the current model (the contract's Predictor:
    predict, meta, ready, input_to_camera) or None; None for no model (hints from the image finder only)."""

    def __init__(self, root, sessions_dir, model_factory=None, log=print):
        super().__init__(root)
        self.title("Mark your pupils")
        self.geometry("1040x820")
        self.minsize(520, 460)
        self.log = log
        self.sessions_dir = sessions_dir
        self.session = None
        self.model = None
        self.model_loaded = threading.Event()   # set once the model factory has returned
        self._model_lock = threading.Lock()     # the model is used by one thread at a time
        self._images = None
        self._picked = []
        self._rank_cancel = None
        self.ranking = None                     # the Hardest first thread, or None
        self._q = queue.Queue()                 # callables from the worker threads, run on the UI thread
        self._shown = None                      # the frame shown (uint8 grey) or None
        self._shown_item = None
        self._hint_token = 0
        self.finder_hint = mk.NO_HINT
        self.model_hint = mk.NO_HINT
        self._hint_line = ""
        self._pressing = self._dragged = self._close_on_click = self._panning = False
        self._press = (0.0, 0.0)
        self._pan_from = (0.0, 0.0)
        self._drag_index, self._drag_tool = 0, mk.PUPIL
        self._closed = False
        self._photo = None
        self.last_render = None                 # the PIL image last drawn on the canvas
        self.viewport = Viewport()
        self._build()
        self._recordings = mk.sessions(sessions_dir)
        self.session_box["values"] = [recording_title(p) for p in self._recordings]
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.bind("<KeyPress>", self._on_key)
        self.after(30, self._poll)
        if model_factory is None:
            self.model_loaded.set()
        else:
            threading.Thread(target=self._load_model, args=(model_factory,), daemon=True, name="marker-model").start()
        if self._recordings:
            self.session_box.current(0)        # the newest
            self.open_session(self._recordings[0])
        else:
            self._status("No recordings yet. Record a session first, then mark your pupils in it.")
            self.show_frame()

    # ------------------------------------------------------------ layout
    def _build(self):
        root = ttk.Frame(self, padding=(20, 14, 20, 16))
        root.pack(fill="both", expand=True)
        self.help_text = ttk.Label(root, text=HELP, wraplength=980, justify="left")
        self.help_text.pack(side="top", fill="x")
        bar = ttk.Frame(root)
        bar.pack(side="top", fill="x", pady=(10, 0))
        ttk.Label(bar, text="Recording").pack(side="left", padx=(0, 8))
        self.session_box = ttk.Combobox(bar, state="readonly", width=32)
        self.session_box.pack(side="left", padx=(0, 16))
        self.session_box.bind("<<ComboboxSelected>>", self._on_recording)
        self.hardest_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Hardest first", variable=self.hardest_var, command=self._on_hardest).pack(side="left", padx=(0, 16))
        self.tool_var = tk.StringVar(value=mk.PUPIL)
        for text, value in (("Pupil (P)", mk.PUPIL), ("Iris (I)", mk.IRIS), ("Lids (L)", mk.LIDS)):
            ttk.Radiobutton(bar, text=text, value=value, variable=self.tool_var, command=self.show_frame).pack(side="left")
        self.hints_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Hints", variable=self.hints_var, command=self.show_frame).pack(side="left", padx=(16, 16))
        self.progress_text = ttk.Label(bar, text="", font=("Segoe UI", 10, "bold"))
        self.progress_text.pack(side="left")
        self.status_text = ttk.Label(root, text="", wraplength=980, justify="left")
        self.status_text.pack(side="top", fill="x")

        self.done_text = ttk.Label(root, text="", wraplength=980, justify="left")
        self.done_text.pack(side="bottom", fill="x", pady=(6, 0))
        buttons = ttk.Frame(root)
        buttons.pack(side="bottom", fill="x", pady=(10, 0))
        self.accept_button = None
        self.undo_button = None
        for text, cmd in (("← Previous", lambda: self.session and self.session.previous()),
                          ("Next →", lambda: self.session and self.session.next()),
                          ("Closed (C)", lambda: self.session and self.session.mark_state(mk.CLOSED)),
                          ("Not visible (N)", lambda: self.session and self.session.mark_state(mk.NOT_VISIBLE)),
                          ("Skip (S)", lambda: self.session and self.session.skip()),
                          ("Copy previous (K)", self._copy),
                          ("Take hint (A)", self._accept),
                          ("Undo", lambda: self.session and self.session.undo()),
                          ("Done", self._show_done)):
            b = ttk.Button(buttons, text=text, command=cmd)
            b.pack(side="left", padx=(0, 8))
            if text.startswith("Take"):
                self.accept_button = b
            elif text == "Undo":
                self.undo_button = b
        texts = ttk.Frame(root)
        texts.pack(side="bottom", fill="x", pady=(8, 0))
        self.tool_text = ttk.Label(texts, text="", font=("Segoe UI", 10, "bold"), wraplength=980, justify="left")
        self.frame_text = ttk.Label(texts, text="", wraplength=980, justify="left")
        self.mark_text = ttk.Label(texts, text="", wraplength=980, justify="left")
        self.hint_text = ttk.Label(texts, text="", wraplength=980, justify="left")
        for t in (self.tool_text, self.frame_text, self.mark_text, self.hint_text):
            t.pack(side="top", fill="x")

        self.canvas = tk.Canvas(root, width=VIEW_W, height=VIEW_H, bg="black", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(side="top", fill="both", expand=True, pady=(4, 0))
        self._canvas_item = self.canvas.create_image(0, 0, anchor="nw")
        c = self.canvas
        c.bind("<Configure>", lambda e: self.redraw())
        c.bind("<ButtonPress-1>", lambda e: (c.focus_set(), self.press_at(e.x, e.y)))
        c.bind("<B1-Motion>", lambda e: self.drag_to(e.x, e.y))
        c.bind("<ButtonRelease-1>", lambda e: self.release_at(e.x, e.y))
        for b in (2, 3):
            c.bind(f"<ButtonPress-{b}>", lambda e: self._start_pan(e.x, e.y))
            c.bind(f"<B{b}-Motion>", lambda e: self._pan_move(e.x, e.y))
            c.bind(f"<ButtonRelease-{b}>", lambda e: setattr(self, "_panning", False))
        c.bind("<MouseWheel>", lambda e: self.zoom_at(e.x, e.y, 1.25 if e.delta > 0 else 0.8))

    def _view_size(self):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if w <= 1 or h <= 1:
            return VIEW_W, VIEW_H
        return w, h

    # ------------------------------------------------------------ threads
    def _post(self, fn):
        self._q.put(fn)

    def pump(self):
        """Runs what the worker threads posted (the UI loop does this every 30 ms)."""
        while True:
            try:
                fn = self._q.get_nowait()
            except queue.Empty:
                return
            if not self._closed:
                fn()

    def _poll(self):
        if self._closed:
            return
        self.pump()
        self.after(30, self._poll)

    def _predict(self, frames):
        with self._model_lock:
            return self.model.predict(frames)

    def _load_model(self, factory):
        try:
            m = factory()
        except Exception as e:   # a broken model only loses the hints
            self.log(f"Mark your pupils: no model ({e}).")
            m = None
        self._post(lambda: self._on_model(m))
        self.model_loaded.set()

    def _on_model(self, m):
        self.model = m
        self.show_frame(True)
        if self.hardest_var.get():
            self._start_ranking()

    # ------------------------------------------------------------ recordings
    def _on_recording(self, _event=None):
        i = self.session_box.current()
        if 0 <= i < len(self._recordings):
            self.open_session(self._recordings[i])

    def open_session(self, folder):
        """Marks folder's frames (the picker over its labels.csv), from where the user left off."""
        self._stop_ranking()
        if self._images is not None:
            self._images.close()
        self._images = None
        self.session = None
        self._shown_item = None
        try:
            self._picked = mk.pick(mk.read_labels(folder))
            self._images = mk.SessionImages(folder)
        except OSError as e:
            self._picked = []
            self._status(f"Couldn't read this recording ({e}).")
            self.show_frame()
            return
        self.session = mk.MarkSession(folder, list(self._picked))
        self.session.changed.append(self.show_frame)
        self.done_text.config(text="")
        self._status(self.session.labels.load_error or
                     ("This recording has no fixation, pursuit, wink or closed prompts to mark." if not self._picked else None))
        if self.hardest_var.get():
            self._start_ranking()
        self.show_frame()

    def _status(self, text):
        self.status_text.config(text=text or "")

    # ------------------------------------------------------------ Hardest first
    def _on_hardest(self):
        if self.hardest_var.get():
            self._start_ranking()
        else:
            self._stop_ranking()
            if self.session is not None:
                self.session.reorder(self._picked, False)
            self._status(None)

    def _stop_ranking(self):
        if self._rank_cancel is not None:
            self._rank_cancel.set()
        self._rank_cancel = None
        self.ranking = None

    def _start_ranking(self):
        self._stop_ranking()
        if self.session is None or not self._picked:
            return
        if self.model is None or not getattr(self.model, "ready", False):
            self._status("Hardest first needs a model. Train one first." if self.model_loaded.is_set()
                         else "Hardest first starts once the model has loaded.")
            return
        cancel = self._rank_cancel = threading.Event()
        items, folder, total = list(self._picked), self.session.folder, len(self._picked)
        self._status(f"Finding the frames your model finds hardest… 0 of {total}")

        class _Locked:   # the model behind the window's lock
            predict = staticmethod(self._predict)

        def progress(done):
            if done % 8 == 0:
                self._post(lambda: cancel is self._rank_cancel and
                           self._status(f"Finding the frames your model finds hardest… {done} of {total}"))

        def work():
            imgs = mk.SessionImages(folder)
            try:
                order = mk.hardest_first(items, imgs.gray, _Locked, cancel, progress)
                err = None
            except mk.Cancelled:
                return
            except Exception as e:
                order, err = None, e
            finally:
                imgs.close()

            def done():
                if cancel is not self._rank_cancel:
                    return
                self._rank_cancel = None
                self.ranking = None
                if err is not None:
                    self._status(f"Couldn't order the frames ({err}).")
                    return
                self._status(None)
                if self.session is not None:
                    self.session.reorder(order, True)
            self._post(done)
        self.ranking = threading.Thread(target=work, daemon=True, name="marker-hardest")
        self.ranking.start()

    # ------------------------------------------------------------ the frame shown
    @property
    def tool(self):
        return self.tool_var.get()

    @tool.setter
    def tool(self, v):
        self.tool_var.set(v)
        self.show_frame()

    def _hint(self):
        """What A takes: the model's pupil when it is sure the pupil shows, else the image finder's guess."""
        return self.model_hint if self.model_hint.has and self.model_hint.confidence >= 0.5 else self.finder_hint

    def show_frame(self, reload=False):
        """The frame shown, its mark and the texts. The image and the hints are made again only for another frame (or reload)."""
        if self._closed:
            return
        s = self.session
        it = s.current if s is not None else None
        self.progress_text.config(text=s.progress_text if s is not None else "")
        self.undo_button.state(["!disabled"] if s is not None and s.can_undo else ["disabled"])
        if it is None:
            self._shown = self._shown_item = None
            self.frame_text.config(text="" if s is None else "No frames to mark in this recording.")
            for t in (self.tool_text, self.mark_text, self.hint_text):
                t.config(text="")
            self.accept_button.state(["disabled"])
            self.redraw()
            return
        f = it.frame
        right = f.eye == 1
        if reload or it is not self._shown_item:
            self._shown_item = it
            self._shown = self._images.gray(f) if self._images is not None else None
            if self._shown is not None:
                s.image_h, s.image_w = self._shown.shape
                self.viewport.set_image(s.image_w, s.image_h)
            self.finder_hint = mk.finder_hint(self._shown, right, self.model)
            self.model_hint = mk.NO_HINT
            self._hint_token += 1
            if self.model is not None and getattr(self.model, "ready", False) and self._shown is not None:
                self._start_model_hint(self._hint_token, self._shown, right)
            what = {mk.FIXATION: "dot", mk.PURSUIT: "moving dot", mk.WINK: "wink"}.get(it.kind, "eyes closed")
            dot = f" at {_deg(f.target_yaw)} {_deg(f.target_pitch)}" if it.kind in (mk.FIXATION, mk.PURSUIT) \
                and not math.isnan(f.target_yaw) and not math.isnan(f.target_pitch) else ""
            hard = "" if math.isnan(it.hardness) else " · the model saw no eye" if it.hardness > 1 \
                else f" · model off by {it.gaze_err_deg:.1f}°" if not math.isnan(it.gaze_err_deg) else ""
            self.frame_text.config(text=f"Frame {s.index + 1} of {len(s.items)} · {'right' if right else 'left'} eye · "
                                        f"prompt {f.step_index} ({f.phase}), {what}{dot}{hard}"
                                        + (" · the image couldn't be read" if self._shown is None else ""))
            self._update_hint_line()
        mark = s.current_mark
        self.hint_text.config(text=self._hint_line if self.hints_var.get() else "Hints off (H).")
        self.tool_text.config(text=mk.tool_status(mark, self.tool))
        self.mark_text.config(text=mk.mark_summary(mark) + (" " + s.save_error if s.save_error else ""))
        self.accept_button.state(["!disabled"] if self._hint().has else ["disabled"])
        if s.all_marked:
            self._show_done()
        self.redraw()

    def _update_hint_line(self):
        fh, mh, m = self.finder_hint, self.model_hint, self.model
        finder = f"image finder: the dashed circle ({fh.confidence:.2f} sure)" if fh.has else "image finder: nothing found"
        if mh.has:
            model = f"model: the cross ({mh.confidence:.2f} sure the pupil shows)"
        elif m is None:
            model = "no model yet" if self.model_loaded.is_set() else "model loading…"
        elif isinstance(getattr(m, "meta", None), dict) and not m.meta.get("pupil_output"):
            model = "the model has no pupil of its own yet (train again with your marks)"
        else:
            model = "model: no pupil"
        self._hint_line = f"Hints: {finder}; {model}."

    def _start_model_hint(self, token, gray, right):
        class _Locked:
            ready = True
            predict = staticmethod(self._predict)
            input_to_camera = staticmethod(self.model.input_to_camera)

        def work():
            try:
                h = mk.model_hint(gray, right, _Locked)
            except Exception as e:
                self.log(f"Mark your pupils: the model hint failed ({e}).")
                h = mk.NO_HINT

            def done():
                if token != self._hint_token:
                    return
                self.model_hint = h
                self._update_hint_line()
                self.show_frame()
            self._post(done)
        threading.Thread(target=work, daemon=True, name="marker-hint").start()

    def redraw(self):
        """Draws the canvas picture again (render_view) and shows it."""
        if self._closed:
            return
        w, h = self._view_size()
        s = self.session
        self.last_render = render_view(w, h, self._shown, self.viewport, s.current_mark if s is not None and self._shown is not None else None,
                                       self.finder_hint, self.model_hint, self.hints_var.get(), self.tool)
        self._photo = ImageTk.PhotoImage(self.last_render, master=self)
        self.canvas.itemconfigure(self._canvas_item, image=self._photo)

    def _show_done(self):
        s = self.session
        self.done_text.config(text=(s.progress_text + " in this recording. " if s is not None else "")
                              + "Your marks are saved with the recording. Train again to use your marks.")

    # ------------------------------------------------------------ marking (mouse and keys; public for the tests)
    def hit_point(self, sx, sy):
        """The current tool's point within HIT_PX screen pixels of a canvas point (the nearest), or -1."""
        pts = mk.points_of(self.session.current_mark if self.session else None, self.tool)
        best, best_d = -1, HIT_PX
        for i, p in enumerate(pts):
            x, y = self.viewport.to_screen(p[0], p[1])
            d = math.hypot(x - sx, y - sy)
            if d <= best_d:
                best, best_d = i, d
        return best

    def press_at(self, sx, sy):
        """A left press at a canvas point: on a point of the current tool picks it up to drag (a click without moving on the
        first point of an open outline closes it); elsewhere on the image the pupil there, or a new iris or outline point,
        which follows the mouse until the release. A closed outline takes no new points."""
        s = self.session
        if s is None or s.current is None or self._shown is None:
            return
        self.viewport.set_view(*self._view_size())
        px, py = self.viewport.to_image(sx, sy)
        tool = self.tool
        hit = self.hit_point(sx, sy)
        m = s.current_mark
        self._close_on_click = False
        if hit >= 0:
            self._close_on_click = tool == mk.LIDS and hit == 0 and s.can_close_outline
            s.begin_edit()
            self._drag_index, self._drag_tool = hit, tool
        else:
            if not self.viewport.inside(px, py) or (tool == mk.LIDS and m is not None and m.outline_closed):
                return
            s.begin_edit()
            self._drag_tool = tool
            self._drag_index = s.set_point(tool, 0 if tool == mk.PUPIL else -1, px, py)
        self._pressing, self._dragged, self._press = True, False, (sx, sy)

    def drag_to(self, sx, sy):
        """The mouse moved with the button down: past DRAG_START screen pixels the point follows it (kept on the image)."""
        if not self._pressing:
            return
        if not self._dragged and math.hypot(sx - self._press[0], sy - self._press[1]) < DRAG_START:
            return
        self._dragged = True
        px, py = self.viewport.to_image(sx, sy)
        vp = self.viewport
        self.session.set_point(self._drag_tool, self._drag_index, max(0, min(vp.image_w, px)), max(0, min(vp.image_h, py)))

    def release_at(self, sx, sy):
        if not self._pressing:
            return
        self.drag_to(sx, sy)
        self._pressing = False
        self.session.end_edit()
        if self._close_on_click and not self._dragged:
            self.session.close_outline()
        self._close_on_click = False

    def zoom_at(self, sx, sy, factor):
        self.viewport.zoom_at(sx, sy, factor)
        self.redraw()

    def pan_by(self, dx, dy):
        self.viewport.pan_by(dx, dy)
        self.redraw()

    def _start_pan(self, x, y):
        self._panning, self._pan_from = True, (x, y)

    def _pan_move(self, x, y):
        if self._panning:
            self.pan_by(x - self._pan_from[0], y - self._pan_from[1])
            self._pan_from = (x, y)

    def handle_key(self, key):
        """The marking keys (Tk keysyms): P, I, L the tool; C closed, N not visible, S skip, A take the hint, K copy the previous
        frame's iris and outline; BackSpace the tool's last point (else undo), Delete the tool's shape; Return closes an open
        outline (Lids), else next; Right next, Left previous; H hints, 0 or Home the whole image. True when it was one."""
        k = key.lower() if len(key) == 1 else key
        if k in ("p", "i", "l"):
            self.tool = {"p": mk.PUPIL, "i": mk.IRIS, "l": mk.LIDS}[k]
            return True
        if k == "h":
            self.hints_var.set(not self.hints_var.get())
            self.show_frame()
            return True
        if k in ("0", "Home", "KP_0", "KP_Home"):
            self.viewport.reset()
            self.redraw()
            return True
        s = self.session
        if s is None:
            return False
        if k == "c":
            s.mark_state(mk.CLOSED)
        elif k == "n":
            s.mark_state(mk.NOT_VISIBLE)
        elif k == "s":
            s.skip()
        elif k == "a":
            self._accept()
        elif k == "k":
            self._copy()
        elif k == "BackSpace":
            s.remove_last_point(self.tool)
        elif k == "Delete":
            s.clear_shape(self.tool)
        elif k in ("Return", "KP_Enter"):
            if not (self.tool == mk.LIDS and s.close_outline()):
                s.next()
        elif k == "Right":
            s.next()
        elif k == "Left":
            s.previous()
        else:
            return False
        return True

    def _on_key(self, e):
        if e.state & 0x4 or e.state & 0x20000 or self.focus_get() is self.session_box:
            return None
        return "break" if self.handle_key(e.keysym) else None

    def _accept(self):
        h = self._hint()
        if not h.has or self.session is None:
            return
        self.session.accept(h)
        if self.tool == mk.PUPIL:
            self.session.next()

    def _copy(self):
        if self.session is None:
            return
        src = self.session.copy_from_previous()
        self._status("No earlier frame of this eye has an iris or an outline to copy." if src is None else None)

    def destroy(self):
        global _current
        if not self._closed:
            self._closed = True
            self._stop_ranking()
            if self.session is not None:
                self.session.end_edit()
            if self._images is not None:
                self._images.close()
                self._images = None
            if _current is self:
                _current = None
        super().destroy()


def open_marker_window(root, sessions_dir, model_factory=None, log=print):
    """Mark your pupils: the window, or the open one brought to the front. model_factory() runs on a background thread and
    returns the current model (predict, meta, ready, input_to_camera) or None; pass None when there is no model."""
    global _current
    if _current is not None and not _current._closed and _current.winfo_exists():
        _current.deiconify()
        _current.lift()
        _current.focus_force()
        return _current
    _current = PupilMarkerWindow(root, sessions_dir, model_factory, log)
    return _current
