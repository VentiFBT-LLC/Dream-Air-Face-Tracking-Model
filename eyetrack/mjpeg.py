"""Low-latency MJPEG reader.

Keeps ONLY the newest frame from an HTTP MJPEG stream (SRanibro's
"Eye image output", e.g. http://127.0.0.1:5556/left.mjpg). Older frames that
arrive in the same network read are skipped instead of queued, so whoever
reads from it never falls behind.

Frames are kept as the raw JPEG bytes exactly as SRanibro sent them;
decoding happens only when someone asks for an image.
"""
import threading
import time
import urllib.request
from collections import deque

import cv2
import numpy as np

SOI = b"\xff\xd8"  # JPEG start-of-image marker
EOI = b"\xff\xd9"  # JPEG end-of-image marker


class LatestFrameReader:
    def __init__(self, url, name="", timeout_s=5.0, reconnect_delay_s=1.0):
        self.url = url
        self.name = name or url
        self.timeout_s = timeout_s
        self.reconnect_delay_s = reconnect_delay_s

        self._lock = threading.Lock()
        self._jpeg = None
        self._t_arrival = 0.0
        self._seq = 0
        self._arrivals = deque(maxlen=480)

        self.frames_received = 0
        self.frames_skipped = 0
        self.connected = False
        self.last_error = None

        self._stop = threading.Event()
        self._thread = None

    # ------------------------------------------------------------------ control
    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name=f"mjpeg-{self.name}", daemon=True)
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()

    # ------------------------------------------------------------------ access
    def get_latest(self):
        """Returns (seq, t_arrival, jpeg_bytes). seq is 0 until the first frame."""
        with self._lock:
            return self._seq, self._t_arrival, self._jpeg

    def get_latest_gray(self):
        """Returns (seq, t_arrival, grayscale numpy image or None)."""
        seq, t, jpeg = self.get_latest()
        if jpeg is None:
            return seq, t, None
        return seq, t, decode_gray(jpeg)

    def fps(self, window_s=1.0):
        now = time.perf_counter()
        with self._lock:
            recent = [t for t in self._arrivals if now - t <= window_s]
        if len(recent) < 2:
            return 0.0
        span = recent[-1] - recent[0]
        return (len(recent) - 1) / span if span > 0 else 0.0

    # ------------------------------------------------------------------ worker
    def _publish(self, jpeg, skipped):
        now = time.perf_counter()
        with self._lock:
            self._jpeg = jpeg
            self._t_arrival = now
            self._seq += 1
            self._arrivals.append(now)
        self.frames_received += 1 + skipped
        self.frames_skipped += skipped

    def _run(self):
        while not self._stop.is_set():
            try:
                req = urllib.request.Request(self.url, headers={"Cache-Control": "no-cache"})
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    self.connected = True
                    self.last_error = None
                    self._read_stream(resp)
            except Exception as exc:  # network errors, SRanibro not running, etc.
                self.last_error = f"{type(exc).__name__}: {exc}"
            self.connected = False
            if not self._stop.is_set():
                time.sleep(self.reconnect_delay_s)

    def _read_stream(self, resp):
        buf = bytearray()
        read = getattr(resp, "read1", None) or resp.read
        while not self._stop.is_set():
            chunk = read(65536)
            if not chunk:
                return  # stream closed; reconnect
            buf += chunk
            newest, count = extract_jpegs(buf)
            if newest is not None:
                self._publish(newest, skipped=count - 1)
            if len(buf) > 8 * 1024 * 1024:  # garbage guard
                buf.clear()


def extract_jpegs(buf):
    """Removes every complete JPEG from `buf` (in place).

    Returns (newest_jpeg_bytes_or_None, number_of_complete_jpegs_found).
    Leaves any incomplete trailing frame in `buf`.
    """
    newest = None
    count = 0
    while True:
        start = buf.find(SOI)
        if start < 0:
            # keep a trailing 0xFF in case a marker is split across reads
            if buf and buf[-1] == 0xFF:
                del buf[:-1]
            else:
                buf.clear()
            break
        end = buf.find(EOI, start + 2)
        if end < 0:
            if start > 0:
                del buf[:start]
            break
        newest = bytes(buf[start:end + 2])
        count += 1
        del buf[:end + 2]
    return newest, count


def decode_gray(jpeg_bytes):
    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)


def open_eye_readers(cfg):
    s = cfg["stream"]
    left = LatestFrameReader(s["left_url"], "left", s["timeout_s"], s["reconnect_delay_s"]).start()
    right = LatestFrameReader(s["right_url"], "right", s["timeout_s"], s["reconnect_delay_s"]).start()
    return left, right
