"""Checks the Recordings > Manage window: listing, deleting, busy blocking.

Ported from Facet's eye tracking (app/Views/EyeRecordingsWindow.xaml.cs, EyeTraining.DeleteRecordings).
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if sys.platform == "win32":   # so Tk's window coordinates match the screen grab's pixels
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        pass

import tkinter as tk  # noqa: E402

from eyetrack import recordings  # noqa: E402
from eyetrack.recordings_window import open_recordings_window  # noqa: E402


def make(root, name, meta):
    d = Path(root) / name
    d.mkdir()
    (d / "labels.csv").write_text("t\n1\n2\n", encoding="utf-8")
    if meta is not None:
        (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return d


def main():
    recordings.REMOVE_FOLDER = shutil.rmtree
    tmp = tempfile.mkdtemp()
    try:
        done = make(tmp, "2026-01-01_10-00-00", {"started": "2026-01-01T10:00:00", "ended": "2026-01-01T10:05:00",
                                                 "frames_saved": {"left": 100, "right": 100}})
        bad = make(tmp, "2026-01-02_10-00-00", {"started": "2026-01-02T10:00:00"})
        sec = make(tmp, "2026-01-03_10-00-00", {"started": "2026-01-03T10:00:00", "ended": "2026-01-03T10:00:30",
                                                "section": "winks"})
        root = tk.Tk()
        root.withdraw()
        changed, busy, asked = [], [None], []

        def confirm(parent, title, text):
            asked.append(text)
            return True

        w = open_recordings_window(root, tmp, on_changed=changed.append, is_busy=lambda: busy[0],
                                   log=lambda s: None, confirm=confirm)
        assert open_recordings_window(root, tmp) is w, "second call focuses the same window"
        root.update()
        texts = [w.tree.item(i, "text") for i in w.tree.get_children()]
        assert len(texts) == 3
        assert [r.folder for r in w.rows] == [sec, bad, done], "newest first"
        assert texts[0].endswith("Winks"), texts[0]
        assert texts[2].endswith("Full recording")
        assert "incomplete" in w.tree.item("1", "tags")
        assert "incomplete" in w.tree.item("1", "values")[0]
        assert not w.tree.item("0", "tags")

        w.select_incomplete()
        root.update()
        assert [r.folder for r in w.selected()] == [bad]
        assert str(w.delete_button.cget("text")) == "Delete 1…"

        busy[0] = "Training is running. Stop it first, then delete recordings."
        assert w.delete_selected() == busy[0]
        assert bad.exists() and not changed and not asked
        assert str(w.status.cget("text")) == busy[0]

        try:
            from PIL import ImageGrab
            import time
            w.attributes("-topmost", True)
            w.lift()
            end = time.time() + 1.0
            while time.time() < end:   # let it map and draw over whatever is on screen
                w.update()
                time.sleep(0.02)
            x, y = w.winfo_rootx(), w.winfo_rooty()
            out = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "dae-port" / "recordings-window.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            ImageGrab.grab((x, y, x + w.winfo_width(), y + w.winfo_height())).save(out)
            print("saved", out)
        except Exception as e:  # a grab needs a desktop
            print("no screenshot:", e)

        busy[0] = None
        text = w.delete_selected()
        assert asked and "Recycle Bin" in asked[0] and "starts fresh" in asked[0]
        assert not bad.exists()
        assert changed == [[bad]]
        assert text.startswith("Deleted 1 recording")
        assert [r.folder for r in w.rows] == [sec, done] and len(w.tree.get_children()) == 2
        assert str(w.status.cget("text")) == text
        assert w.delete_selected() is None, "nothing selected after refresh"
        w.close()
        root.destroy()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("ok")


if __name__ == "__main__":
    main()
