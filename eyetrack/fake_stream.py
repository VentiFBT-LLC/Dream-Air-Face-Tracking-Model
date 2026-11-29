"""Fake SRanibro eye stream for testing without the headset.

Serves synthetic eyes at http://127.0.0.1:<port>/left.mjpg and /right.mjpg
(the same addresses SRanibro uses). Don't run it while SRanibro's HTTP output
is on: they'd fight over the port.

    python -m eyetrack.fake_stream            # 120 fps on port 5556
"""
import argparse
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

BOUNDARY = b"frame"


def render_eye(t, mirror=False, size=(400, 400)):
    h, w = size
    img = np.full((h, w), 70, np.uint8)
    cx = w // 2 + int(70 * math.cos(t * 1.3)) * (-1 if mirror else 1)
    cy = h // 2 + int(45 * math.sin(t * 0.9))
    cv2.ellipse(img, (cx, cy), (95, 80), 0, 0, 360, 120, -1)   # iris
    cv2.ellipse(img, (cx, cy), (32, 28), 0, 0, 360, 15, -1)    # pupil
    cv2.circle(img, (cx + 20, cy - 18), 4, 255, -1)             # glint
    phase = t % 4.0
    if phase < 0.15:                                            # blink
        img[: int(h * phase / 0.15)] = 95
    return cv2.add(img, np.random.randint(0, 8, img.shape, dtype=np.uint8))


class _Frames:
    def __init__(self, fps):
        self.fps = fps
        self.cond = threading.Condition()
        self.jpegs = {"left": None, "right": None}
        self.seq = 0
        self.running = True

    def run(self):
        t0 = time.perf_counter()
        nxt = t0
        while self.running:
            t = time.perf_counter() - t0
            left = cv2.imencode(".jpg", render_eye(t), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            right = cv2.imencode(".jpg", render_eye(t, mirror=True), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
            with self.cond:
                self.jpegs["left"], self.jpegs["right"] = left, right
                self.seq += 1
                self.cond.notify_all()
            nxt += 1.0 / self.fps
            time.sleep(max(0.0, nxt - time.perf_counter()))


def _handler(frames):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            eye = {"/left.mjpg": "left", "/right.mjpg": "right"}.get(self.path)
            if eye is None:
                body = b'<html><body><img src="/left.mjpg"> <img src="/right.mjpg"></body></html>'
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=" + BOUNDARY.decode())
            self.end_headers()
            last = -1
            try:
                while frames.running:
                    with frames.cond:
                        frames.cond.wait_for(lambda: frames.seq != last, timeout=1.0)
                        last, jpeg = frames.seq, frames.jpegs[eye]
                    if jpeg is None:
                        continue
                    self.wfile.write(b"--" + BOUNDARY + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass

    return Handler


class FakeStreamServer:
    def __init__(self, port=5556, fps=120):
        self.frames = _Frames(fps)
        self.server = ThreadingHTTPServer(("127.0.0.1", port), _handler(self.frames))
        self.server.daemon_threads = True
        self.port = port

    def start(self):
        threading.Thread(target=self.frames.run, daemon=True).start()
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def stop(self):
        self.frames.running = False
        self.server.shutdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5556)
    ap.add_argument("--fps", type=float, default=120)
    args = ap.parse_args()
    FakeStreamServer(args.port, args.fps).start()
    print(f"Fake eye stream on http://127.0.0.1:{args.port}/  (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
