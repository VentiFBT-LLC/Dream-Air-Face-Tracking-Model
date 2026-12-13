"""The recordings in the sessions folder: which reached their end, listing them, and removing one.

Ported from Facet's eye tracking (app/Eye/EyeRecordings.cs).

A recording (or calibration section) that doesn't reach its end is incomplete: the recorder removes it
when it stops, and the trainer leaves out any that are left (facet_eye.data.Session.complete, the same rule).
"""
import json
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

# Facet's calibration section names (EyeSections.Name), for recordings made by a section
SECTION_NAMES = {"lids": "Eyes open and closed", "lid_levels": "In-between eyelids", "winks": "Winks",
                 "blink": "Blinks", "squint_wide": "Squint and wide", "gaze": "Looking around",
                 "recentre": "Recentre gaze", "neutral": "Set wide neutral"}


def _recycle(folder):
    """Sends a folder to the Recycle Bin (SHFileOperationW, undoable, no dialogs). Raises OSError when it can't."""
    if sys.platform != "win32":
        shutil.rmtree(folder)
        return
    import ctypes
    from ctypes import wintypes

    class SHFILEOPSTRUCTW(ctypes.Structure):
        _pack_ = 1 if ctypes.sizeof(ctypes.c_void_p) == 4 else 8
        _fields_ = [("hwnd", wintypes.HWND), ("wFunc", wintypes.UINT), ("pFrom", wintypes.LPCWSTR),
                    ("pTo", wintypes.LPCWSTR), ("fFlags", wintypes.WORD), ("fAnyOperationsAborted", wintypes.BOOL),
                    ("hNameMappings", ctypes.c_void_p), ("lpszProgressTitle", wintypes.LPCWSTR)]

    FO_DELETE = 3
    FOF_SILENT, FOF_NOCONFIRMATION, FOF_ALLOWUNDO, FOF_NOERRORUI = 0x4, 0x10, 0x40, 0x400
    op = SHFILEOPSTRUCTW()
    op.wFunc = FO_DELETE
    source = ctypes.create_unicode_buffer(os.path.abspath(folder) + "\0")   # a list: ends with a second NUL
    op.pFrom = ctypes.cast(source, wintypes.LPCWSTR)
    op.fFlags = FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI
    fn = ctypes.windll.shell32.SHFileOperationW
    fn.argtypes = [ctypes.POINTER(SHFILEOPSTRUCTW)]
    fn.restype = ctypes.c_int
    code = fn(ctypes.byref(op))
    if code:
        raise OSError(f"Windows error {code:#x}")
    if op.fAnyOperationsAborted:
        raise OSError("cancelled")


# How a recording folder goes: to the Recycle Bin. Tests replace it (e.g. with shutil.rmtree).
REMOVE_FOLDER = _recycle


def _meta(folder):
    try:
        with open(Path(folder) / "meta.json", encoding="utf-8") as f:
            m = json.load(f)
        return m if isinstance(m, dict) else None
    except (OSError, ValueError):
        return None


def _complete(m):
    return m is not None and isinstance(m.get("ended"), str) and len(m["ended"]) > 0 and m.get("aborted") is not True


def complete(folder) -> bool:
    """Reached its end: meta.json (written when it ends) says when, and not that it was stopped. Crashed ones have none."""
    return _complete(_meta(folder))


@dataclass
class RecordingInfo:
    folder: Path
    started: Optional[datetime]     # from the folder's name (its start time); None when the name isn't one
    what: str                       # "Full recording", "Top-up", "Short test recording" or the section's name
    frames: int                     # frames saved, both eyes
    seconds: Optional[float]        # from start to end in meta.json; None without one
    bytes: int
    complete: bool                  # only these are trained on

    @property
    def title(self):
        when = f"{self.started.day} {self.started:%b %Y, %H:%M}" if self.started else self.folder.name
        return f"{when} · {self.what}"

    @property
    def details(self):
        parts = []
        if self.seconds is not None:
            parts.append(f"{round(self.seconds / 60)} min" if self.seconds >= 90 else f"{round(self.seconds)} s")
        parts.append(f"{self.frames:,} frames")
        parts.append(f"{self.bytes / 1e6:.0f} MB")
        if not self.complete:
            parts.append("incomplete, not used for training")
        return " · ".join(parts)


def _what(m):
    if m is None:
        return "Recording"
    if isinstance(m.get("section"), str):
        return SECTION_NAMES.get(m["section"], m["section"])
    if m.get("quick") is True:
        return "Short test recording"
    if m.get("topup") is True or m.get("note") == "top-up":
        return "Top-up"
    return "Full recording"


def _frames(folder, m):
    fs = (m or {}).get("frames_saved")
    if isinstance(fs, dict):
        return int(sum(v for v in fs.values() if isinstance(v, (int, float))))
    try:
        with open(folder / "labels.csv", "rb") as f:
            return max(0, sum(1 for _ in f) - 1)
    except OSError:
        return 0


def _seconds(m):
    try:
        return (datetime.fromisoformat(m["ended"]) - datetime.fromisoformat(m["started"])).total_seconds()
    except (TypeError, KeyError, ValueError):
        return None


def _bytes(folder):
    total = 0
    for root, _, files in os.walk(folder):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def list_recordings(sessions_dir):
    """The recordings (folders with labels.csv) in sessions_dir, newest first."""
    root = Path(sessions_dir)
    if not root.is_dir():
        return []
    dirs = sorted((d for d in root.iterdir() if d.is_dir() and (d / "labels.csv").is_file()),
                  key=lambda d: d.name, reverse=True)
    out = []
    for d in dirs:
        m = _meta(d)
        try:
            started = datetime.strptime(d.name, "%Y-%m-%d_%H-%M-%S")
        except ValueError:
            started = None
        out.append(RecordingInfo(folder=d, started=started, what=_what(m), frames=_frames(d, m),
                                 seconds=_seconds(m) if m else None, bytes=_bytes(d), complete=_complete(m)))
    return out


def remove(folder):
    """Removes a recording folder (REMOVE_FOLDER); None when it is gone, else why not."""
    try:
        REMOVE_FOLDER(str(folder))
    except OSError as e:
        return str(e) or type(e).__name__
    return "it is still there" if Path(folder).exists() else None
