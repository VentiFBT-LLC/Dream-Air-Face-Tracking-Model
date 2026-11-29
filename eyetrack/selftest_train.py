"""Build-time check of the training tools: record fake eyes, train briefly, export, load, predict.

    python -m eyetrack.selftest_train
Prints PASS/FAIL (Build App.bat runs it and writes the output to build_log.txt).
"""
import copy
import sys
import tempfile
import time
from pathlib import Path


def main():
    from .config import DEFAULTS
    from .fake_stream import FakeStreamServer
    from .mjpeg import open_eye_readers
    from .overlay import NullDisplay
    from .recorder import run_session

    tmp = Path(tempfile.mkdtemp(prefix="eyetrack_trainTest_"))
    cfg = copy.deepcopy(DEFAULTS)
    port = 5597
    FakeStreamServer(port=port, fps=120).start()
    cfg["stream"]["left_url"] = f"http://127.0.0.1:{port}/left.mjpg"
    cfg["stream"]["right_url"] = f"http://127.0.0.1:{port}/right.mjpg"
    cfg["recorder"]["data_dir"] = str(tmp / "sessions")
    readers = open_eye_readers(cfg)
    try:
        folder = run_session(cfg, readers, lambda g: NullDisplay(), quick=True, max_seconds=35, log=lambda *_: None)
    finally:
        for r in readers:
            r.stop()
    if not folder:
        print("FAIL: could not record the fake session")
        return 1

    # a little fake "normal use" data so the background-learning path is tested too
    import cv2
    import numpy as np
    from .autocal import PlaySaver
    ps = PlaySaver(tmp / "play")
    for k in range(40):
        img = (np.random.rand(200, 200) * 255).astype(np.uint8)
        jpg = cv2.imencode(".jpg", img)[1].tobytes()
        ps.offer({"left": jpg, "right": jpg}, {"left": {"logvar": 0.0, "open": 1.0}}, k * 1.0)
    ps.close()

    import torch
    print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}"
          + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    from . import train
    t0 = time.perf_counter()
    rc = train.main(["--data", str(tmp / "sessions"), "--out", str(tmp / "models"), "--epochs", "2",
                     "--batch-size", "64", "--fresh",
                     "--play", str(tmp / "play"), "--consistency-min", "20"])
    if rc != 0 or not (tmp / "models" / "model.onnx").exists():
        print("FAIL: training did not produce model.onnx")
        return 1
    print(f"trained 2 rounds in {time.perf_counter() - t0:.1f}s")

    import numpy as np
    from .live import Predictor
    p = Predictor(tmp / "models", log=print)
    img = (np.random.rand(200, 200) * 255).astype(np.uint8)
    out = p.predict({"left": img, "right": img})
    if set(out) != {"left", "right"}:
        print("FAIL: model did not predict both eyes")
        return 1
    t0 = time.perf_counter()
    for _ in range(50):
        p.predict({"left": img, "right": img})
    ms = (time.perf_counter() - t0) / 50 * 1000
    print(f"live model speed: {ms:.1f} ms per frame pair")
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
