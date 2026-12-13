"""Recordings > Manage: the recordings and calibration sections, newest first, for deleting ones that went wrong.

Ported from Facet's eye tracking (app/Views/EyeRecordingsWindow.xaml(.cs) and EyeTraining.DeleteRecordings).

Deleted recordings go to the Recycle Bin (recordings.remove). After a delete the app's on_changed(removed) is called so
the next training starts fresh (Facet writes train_fresh.flag) and the counts refresh.
"""
import os
import subprocess
import tkinter.font as tkfont
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from eyetrack import recordings

INTRO = ("Your recordings and calibration sections, newest first. Select any that went wrong and delete them, "
         "then train again: the next training starts fresh and replaces the current model. "
         "Deleted recordings go to the Recycle Bin. Ones stopped before the end are never used for training.")

_current = None


def _ask(parent, title, text):
    return messagebox.askokcancel(title, text, icon=messagebox.WARNING, parent=parent)


class RecordingsWindow(tk.Toplevel):
    def __init__(self, root, sessions_dir, on_changed=None, is_busy=None, log=print, confirm=_ask):
        super().__init__(root)
        self.sessions_dir = Path(sessions_dir)
        self.on_changed, self.is_busy, self.log, self.confirm = on_changed, is_busy, log, confirm
        self.rows = []
        self.title("Recordings")
        self.geometry("880x560")
        self.minsize(460, 320)
        frame = ttk.Frame(self, padding=(20, 14, 20, 16))
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text=INTRO, wraplength=820, justify="left").pack(side="top", fill="x")

        bottom = ttk.Frame(frame)
        bottom.pack(side="bottom", fill="x")
        self.status = ttk.Label(bottom, text="", wraplength=820, justify="left")
        self.status.pack(side="top", fill="x", pady=(8, 0))
        buttons = ttk.Frame(bottom)
        buttons.pack(side="top", anchor="e", pady=(10, 0))
        ttk.Button(buttons, text="Close", command=self.close).pack(side="right")
        self.delete_button = ttk.Button(buttons, text="Delete selected…", command=self.delete_selected)
        self.delete_button.pack(side="right", padx=(0, 8))
        self.incomplete_button = ttk.Button(buttons, text="Select incomplete", command=self.select_incomplete)
        self.incomplete_button.pack(side="right", padx=(0, 8))
        ttk.Button(buttons, text="Open folder", command=self.open_folder).pack(side="right", padx=(0, 8))
        ttk.Button(buttons, text="Refresh", command=self.fill).pack(side="right", padx=(0, 8))

        body = ttk.Frame(frame)
        body.pack(side="top", fill="both", expand=True, pady=(12, 0))
        style = ttk.Style(self)
        style.configure("Recordings.Treeview", rowheight=int(tkfont.nametofont("TkDefaultFont").metrics("linespace") * 1.6))
        self.tree = ttk.Treeview(body, columns=("details",), selectmode="extended", style="Recordings.Treeview")
        self.tree.heading("#0", text="Recording")
        self.tree.heading("details", text="Details")
        self.tree.column("#0", width=290, stretch=False)
        self.tree.column("details", width=520, stretch=True)
        self.tree.tag_configure("incomplete", foreground="#a05000")
        scroll = ttk.Scrollbar(body, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", lambda e: self._update())
        self.tree.bind("<Delete>", lambda e: self.delete_selected())
        self.bind("<Escape>", lambda e: self.close())
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.fill()

    def fill(self):
        """The list as it is on disk now."""
        self.tree.delete(*self.tree.get_children())
        self.rows = recordings.list_recordings(self.sessions_dir)
        for i, r in enumerate(self.rows):
            self.tree.insert("", "end", iid=str(i), text=r.title, values=(r.details,),
                             tags=() if r.complete else ("incomplete",))
        self.status.configure(text="No recordings yet." if not self.rows else "")
        self._update()

    def selected(self):
        return [self.rows[int(i)] for i in self.tree.selection()]

    def _update(self):
        n = len(self.tree.selection())
        self.delete_button.configure(state="normal" if n else "disabled",
                                     text=f"Delete {n}…" if n else "Delete selected…")
        self.incomplete_button.configure(state="normal" if any(not r.complete for r in self.rows) else "disabled")

    def select_incomplete(self):
        self.tree.selection_set([str(i) for i, r in enumerate(self.rows) if not r.complete])

    def open_folder(self):
        sel = self.selected()
        target = sel[0].folder if len(sel) == 1 else self.sessions_dir
        if os.name == "nt":
            subprocess.Popen(["explorer", str(target)])

    def delete_selected(self, ask=True):
        """Deletes the selected recordings once the user agrees; what happened shows underneath. Returns that text."""
        sel = self.selected()
        if not sel:
            return None
        busy = self.is_busy() if self.is_busy else None
        if busy:
            self.status.configure(text=busy)
            return busy
        names = "\n".join("• " + r.title for r in sel[:8]) + (f"\n… and {len(sel) - 8} more" if len(sel) > 8 else "")
        question = "Delete this recording?" if len(sel) == 1 else f"Delete these {len(sel)} recordings?"
        if ask and not self.confirm(self, "Delete recordings", question + "\n\n" + names
                                    + "\n\nThey go to the Recycle Bin. Train again afterwards: "
                                      "the next training starts fresh and replaces the current model."):
            return None
        root = str(self.sessions_dir.resolve()).rstrip("\\/").lower() + os.sep
        gone, failed = [], []
        for r in sel:
            full = r.folder.resolve()
            if not str(full).lower().startswith(root) or not full.is_dir():
                continue
            why = recordings.remove(full)
            if why is None:
                gone.append(r.folder)
            else:
                failed.append(f"{r.folder.name} ({why})")
        n = len(gone)
        if not gone and not failed:
            text = "No recordings were deleted."
        else:
            text = (f"Deleted {n} {'recording' if n == 1 else 'recordings'} (in the Recycle Bin). Train again: the next "
                    f"training starts fresh and replaces the current model, which learned from "
                    f"{'it' if n == 1 else 'them'}." if gone else "")
            if failed:
                text += (" " if gone else "") + "Could not delete: " + ", ".join(failed) + "."
        self.log(text)
        if gone and self.on_changed:
            self.on_changed(gone)
        self.fill()
        self.status.configure(text=text)
        return text

    def close(self):
        global _current
        if _current is self:
            _current = None
        self.destroy()


def open_recordings_window(root, sessions_dir, on_changed=None, is_busy=None, log=print, confirm=_ask):
    """Opens the window, or refreshes and focuses the one that is open. Returns it."""
    global _current
    if _current is not None and _current.winfo_exists():
        _current.fill()
        _current.deiconify()
        _current.lift()
        _current.focus_force()
        return _current
    _current = RecordingsWindow(root, sessions_dir, on_changed, is_busy, log, confirm)
    return _current
