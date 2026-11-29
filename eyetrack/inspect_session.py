"""Summarises a recorded session and makes contact_sheet.jpg (one sample frame per phase)."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from .config import load_config, resolve_path
from .mjpeg import decode_gray


def read_frame(folder, eye, offset, length):
    with open(Path(folder) / f"{eye}.bin", "rb") as f:
        f.seek(offset)
        return decode_gray(f.read(length))


def newest_session():
    root = resolve_path(load_config()["recorder"]["data_dir"])
    sessions = sorted(p for p in root.glob("*") if p.is_dir()) if root.exists() else []
    return sessions[-1] if sessions else None


def summarize(folder, log=print):
    folder = Path(folder)
    with open(folder / "labels.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_eye = Counter(r["eye"] for r in rows)
    log(f"Frames saved: left {by_eye['left']}, right {by_eye['right']}")
    phases = Counter((r["phase"], r["eye"]) for r in rows if r["settle"] == "0")
    for phase in sorted({p for p, _ in phases}):
        log(f"  {phase:<16} L {phases[(phase, 'left')]:5d}   R {phases[(phase, 'right')]:5d}")

    groups = defaultdict(list)
    for r in rows:
        if r["settle"] == "0":
            groups[(r["phase"], r["eye"])].append(r)
    tiles = []
    for phase in sorted({p for p, _ in groups}):
        imgs = []
        for eye in ("left", "right"):
            items = groups.get((phase, eye))
            if not items:
                imgs.append(np.zeros((160, 160), np.uint8))
                continue
            r = items[len(items) // 2]
            img = read_frame(folder, eye, int(r["byte_offset"]), int(r["byte_len"]))
            imgs.append(cv2.resize(img, (int(img.shape[1] * 160 / img.shape[0]), 160)))
        w = max(i.shape[1] for i in imgs)
        imgs = [cv2.copyMakeBorder(i, 0, 0, 0, w - i.shape[1], cv2.BORDER_CONSTANT) for i in imgs]
        line = np.hstack(imgs)
        label = np.zeros((24, line.shape[1]), np.uint8)
        cv2.putText(label, phase, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, 255, 1, cv2.LINE_AA)
        tiles.append(np.vstack([label, line]))
    if tiles:
        w = max(t.shape[1] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, 0, 0, w - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
        out = folder / "contact_sheet.jpg"
        cv2.imwrite(str(out), np.vstack(tiles))
        log(f"Sample frames: {out}")
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("session", nargs="?", help="session folder (default: newest)")
    args = ap.parse_args(argv)
    folder = Path(args.session) if args.session else newest_session()
    if not folder:
        print("No sessions found.")
        return 1
    print(f"Session: {folder}")
    summarize(folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
