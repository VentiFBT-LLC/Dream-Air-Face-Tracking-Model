"""Checks SRanibro's eye camera stream and shows how fast our side handles it.

Usage (from the project folder, or via run_check_stream.bat):
    python -m eyetrack.check_stream              # preview window, press Q or Esc to quit
    python -m eyetrack.check_stream --no-window  # text only
    python -m eyetrack.check_stream --seconds 10 # stop after 10 s

What the numbers mean
    fps     frames per second arriving from SRanibro (XR5 can do up to 120)
    decode  time to turn one JPEG into an image (our side)
    age     how old the newest frame is when we use it (our side's lag)
    skip    frames dropped because a newer one was already waiting (normal; keeps lag low)
    L/R     time between the left and right frame arrivals
Camera exposure + USB + SRanibro time happen before we receive a frame and
can't be measured from here.
"""
import argparse
import time

import cv2
import numpy as np

from .config import load_config
from .mjpeg import decode_gray, open_eye_readers


class EyeStats:
    def __init__(self):
        self.last_seq = 0
        self.decode_ms = 0.0
        self.age_ms = 0.0
        self.image = None
        self.t_arrival = 0.0

    def update(self, reader):
        seq, t_arrival, jpeg = reader.get_latest()
        if jpeg is None or seq == self.last_seq:
            return False
        t0 = time.perf_counter()
        img = decode_gray(jpeg)
        t1 = time.perf_counter()
        self.decode_ms = 0.9 * self.decode_ms + 0.1 * (t1 - t0) * 1000 if self.last_seq else (t1 - t0) * 1000
        self.age_ms = (t1 - t_arrival) * 1000
        self.last_seq = seq
        self.image = img
        self.t_arrival = t_arrival
        return True


def status_line(name, reader, st):
    if not reader.connected and st.image is None:
        return f"{name}: not connected ({reader.last_error or 'waiting...'})"
    return (f"{name}: {reader.fps():5.1f} fps | decode {st.decode_ms:4.1f} ms | "
            f"age {st.age_ms:4.1f} ms | skip {reader.frames_skipped}")


def compose(left, right, lines, height=360):
    tiles = []
    for img in (left, right):
        if img is None:
            tiles.append(np.zeros((height, height), np.uint8))
        else:
            w = int(img.shape[1] * height / img.shape[0])
            tiles.append(cv2.resize(img, (w, height), interpolation=cv2.INTER_AREA))
    canvas = cv2.cvtColor(np.hstack(tiles), cv2.COLOR_GRAY2BGR)
    pad = np.zeros((22 * len(lines) + 10, canvas.shape[1], 3), np.uint8)
    for i, text in enumerate(lines):
        cv2.putText(pad, text, (8, 22 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 80), 1, cv2.LINE_AA)
    return np.vstack([canvas, pad])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="path to config.json (default: project config)")
    ap.add_argument("--no-window", action="store_true", help="print stats only, no preview window")
    ap.add_argument("--seconds", type=float, default=0, help="stop after N seconds (0 = run until closed)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    left_r, right_r = open_eye_readers(cfg)
    print(f"Left : {cfg['stream']['left_url']}")
    print(f"Right: {cfg['stream']['right_url']}")
    print("In SRanibro: Settings > Output > Eye image output > tick 'Enable HTTP output'.")
    print("Leave 'Camera streaming only' OFF unless you want SRanibro's own tracking stopped.\n")

    ls, rs = EyeStats(), EyeStats()
    t_start = time.perf_counter()
    t_print = t_start
    window = not args.no_window
    try:
        while True:
            ls.update(left_r)
            rs.update(right_r)
            now = time.perf_counter()
            skew = abs(ls.t_arrival - rs.t_arrival) * 1000 if ls.image is not None and rs.image is not None else 0.0
            lines = [status_line("L", left_r, ls), status_line("R", right_r, rs), f"L/R arrival gap {skew:4.1f} ms"]

            if now - t_print >= 1.0:
                print(" || ".join(lines), flush=True)
                t_print = now
            if window:
                cv2.imshow("Eye stream check (Q / Esc to quit)", compose(ls.image, rs.image, lines))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
            else:
                time.sleep(0.002)
            if args.seconds and now - t_start >= args.seconds:
                break
    except KeyboardInterrupt:
        pass
    finally:
        left_r.stop()
        right_r.stop()
        if window:
            cv2.destroyAllWindows()

    for name, r in (("left", left_r), ("right", right_r)):
        print(f"{name}: received {r.frames_received} frames, skipped {r.frames_skipped}")


if __name__ == "__main__":
    main()
