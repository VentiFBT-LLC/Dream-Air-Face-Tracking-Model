"""Settings: config.json next to the app (created with defaults on first run)."""
import copy
import json
import sys
from pathlib import Path

if getattr(sys, "frozen", False):          # running as EyeTracking.exe
    PROJECT_ROOT = Path(sys.executable).resolve().parent
else:                                       # running from source
    PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONFIG_PATH = PROJECT_ROOT / "config.json"

DEFAULTS = {
    "stream": {
        "left_url": "http://127.0.0.1:5556/left.mjpg",
        "right_url": "http://127.0.0.1:5556/right.mjpg",
        "timeout_s": 5.0,
        "reconnect_delay_s": 1.0,
    },
    "recorder": {
        "data_dir": "data/sessions",
        "save_fps_cap": 60,
        "overlay_distance_m": 1.0,
        "grid_yaw_deg": 25.0,
        "grid_pitch_deg": 20.0,
        "grid_cols": 7,
        "grid_rows": 5,
        "fixation_settle_s": 0.7,
        "fixation_record_s": 1.0,
        "pursuit_seconds": 20.0,
        "eyelid_settle_s": 1.0,
        "eyelid_step_s": 3.0,
        "blink_natural_s": 6.0,
        "texture_width_px": 800,
        "seed": None,
    },
}


def _merge(base, override):
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def ensure_config_file(path=None):
    path = Path(path) if path else CONFIG_PATH
    if not path.exists():
        try:
            path.write_text(json.dumps(DEFAULTS, indent=2), encoding="utf-8")
        except OSError:
            pass
    return path


def load_config(path=None):
    path = Path(path) if path else CONFIG_PATH
    user = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            user = json.load(f)
    return _merge(DEFAULTS, user)


def resolve_path(p):
    """Paths in config.json are relative to the app folder."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p
