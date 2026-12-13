"""Trainer end to end: records a short session with the app's own recorder against the fake eye stream, trains one round
with facet_eye.train on the CPU, and checks the exported model (facet-eye v3 meta, ONNX outputs in the contract order).

    python tests/test_trainer.py
Also checks that facet_eye.data imports without torch (the built app excludes torch).
"""
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUTPUTS = ["gaze", "gaze_logvar", "openness", "squint", "wide", "brow_up", "brow_down"]


def cpu_env():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return env


def check_data_without_torch():
    code = ("import sys; sys.modules['torch'] = None; sys.modules['onnx'] = None; "
            "import facet_eye, facet_eye.data as d; assert d.prep_eye and d.to_input and d.PHASES; print('ok')")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=cpu_env(), capture_output=True, text=True)
    assert r.returncode == 0 and "ok" in r.stdout, "facet_eye.data needs torch or onnx:\n" + r.stderr


def record(tmp):
    from eyetrack.config import DEFAULTS
    from eyetrack.fake_stream import FakeStreamServer
    from eyetrack.mjpeg import open_eye_readers
    from eyetrack.overlay import NullDisplay
    from eyetrack.protocol import build_protocol
    from eyetrack.recorder import run_session

    cfg = copy.deepcopy(DEFAULTS)
    port = 5598
    FakeStreamServer(port=port, fps=120).start()
    cfg["stream"]["left_url"] = f"http://127.0.0.1:{port}/left.mjpg"
    cfg["stream"]["right_url"] = f"http://127.0.0.1:{port}/right.mjpg"
    cfg["recorder"]["data_dir"] = str(tmp / "sessions")
    # a short run that reaches its end: the quick protocol's dots, pursuit, closed eyes and done screen (the trainer wants
    # at least 2000 training images)
    quick = build_protocol(cfg["recorder"], quick=True)
    steps = [s for s in quick if s.phase in ("intro", "grid", "pursuit", "closed", "grid_check", "done")]
    readers = open_eye_readers(cfg)
    try:
        folder = run_session(cfg, readers, lambda g: NullDisplay(), quick=True, steps=steps, log=lambda *_: None)
    finally:
        for r in readers:
            r.stop()
    assert folder, "the recorder did not finish the fake session"
    folder = Path(folder)
    for name in ("labels.csv", "left.bin", "right.bin", "meta.json"):
        assert (folder / name).exists(), f"recording has no {name}"
    from facet_eye.data import Session
    assert Session(folder, 64.0).complete, "a finished recording must count as complete"


def train_and_check(tmp):
    models = tmp / "models"
    r = subprocess.run([sys.executable, "-u", "-m", "facet_eye.train", "--data", str(tmp / "sessions"),
                        "--out", str(models), "--epochs", "1", "--cpu"],
                       cwd=ROOT, env=cpu_env(), capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, f"training failed (exit {r.returncode}):\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    assert (models / "model.onnx").exists() and (models / "model_meta.json").exists(), "no model.onnx / model_meta.json"
    meta = json.loads((models / "model_meta.json").read_text(encoding="utf-8"))
    assert meta.get("format") == "facet-eye" and meta.get("version") == 3, meta.get("format")
    size = meta.get("input_size")
    assert size == 112, size
    assert set(meta.get("crop") or {}) >= {"left", "right"}, "meta has no crop per eye"
    status = json.loads((models / "train_status.json").read_text(encoding="utf-8"))
    assert status.get("state") == "done", status

    import numpy as np
    import onnxruntime as ort
    sess = ort.InferenceSession(str(models / "model.onnx"), providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    assert names[:len(OUTPUTS)] == OUTPUTS, names
    assert names[len(OUTPUTS):] in ([], ["pupil"]), names
    x = np.random.default_rng(0).standard_normal((2, 2, size, size)).astype(np.float32)
    x[0, 1], x[1, 1] = 0.0, 1.0   # eye id channel: left, right
    outs = sess.run(None, {"input": x})
    assert outs[0].shape == (2, 2) and outs[2].shape == (2, 1), [o.shape for o in outs]
    assert all(np.isfinite(o).all() for o in outs), "model output is not finite"


def main():
    check_data_without_torch()
    tmp = Path(tempfile.mkdtemp(prefix="eyetrack_trainer_test_"))
    try:
        record(tmp)
        train_and_check(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
