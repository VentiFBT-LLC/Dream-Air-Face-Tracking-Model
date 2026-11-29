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

CONFIG_VERSION = 5
# settings whose defaults changed; an older config.json gets these reset to the new defaults
_UPGRADED = {2: [("recorder", "eyelid_settle_s"), ("recorder", "eyelid_step_s"), ("recorder", "ramp_seconds")],
             3: [("live", "lid_min_cutoff"), ("live", "lid_beta")],
             4: [("live", "auto_drift"), ("live", "background_training")],
             5: [("live", "save_play_frames")]}

DEFAULTS = {
    "config_version": CONFIG_VERSION,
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
        "eyelid_settle_s": 3.0,
        "eyelid_step_s": 3.5,
        "blink_natural_s": 6.0,
        "ramp_seconds": 8.0,
        "texture_width_px": 800,
        "voice": True,               # spoken prompts (Windows voice)
        "brow_prompts": False,       # eyebrow prompts in recordings (off: cameras barely see brows)
        "seed": None,
    },
    "model": {
        "models_dir": "models",
        "input_size": 112,
        "ipd_mm": 64.0,
    },
    "train": {
        "epochs": 40,
        "batch_size": 256,
        "lr": 0.002,
        "watch_export_every_s": 45,
    },
    "live": {
        "osc_host": "127.0.0.1",
        "osc_port": 8889,            # VRCFT EyeTrackVR module (ETVR V2 protocol)
        "osc_extra_port": 0,
        "module_port": 8890,         # our own "Dream Air Eye Tracking" VRCFT module
        "send_etvr": True,           # also send to the EyeTrackVR module (harmless if not installed)         # optional second receiver (0 = off), gets the same /v2/... messages
        "gaze_gain": 1.0,
        "pitch_offset_deg": 0.0,     # + moves the avatar's gaze up, - down
        "yaw_offset_deg": 0.0,       # + moves it right, - left            # >1 exaggerates eye movement on the avatar
        "max_gaze_deg": 45.0,        # avatar gaze at full deflection (EyeLeftX = 1)
        "gaze_min_cutoff": 1.2,      # One Euro filter: lower = smoother when still
        "gaze_beta": 0.04,           # One Euro filter: higher = less lag on fast moves
        "lid_min_cutoff": 6.0,
        "lid_beta": 1.0,
        "pupils": True,              # measure pupil size from the image -> PupilDilation
        "blink_close_below": 0.35,   # openness below this counts as closed (gaze is held)
        "wink_enabled": True,
        "lid_link": 0.65,
        "side_link_boost": 0.8,      # looking to the side: link eyelids/squint more (0 = off)            # how strongly both lids are pulled together (0 = independent)
        "fuse_eyes": True,           # combine both eyes into one confident gaze + vergence
        "invert_x": False,           # flip if the avatar looks left when you look right
        "invert_y": False,           # flip if the avatar looks down when you look up
        "expression_link": 0.75,     # squint/wide: 0 = each eye on its own, 1 = always the same
        "wide_lid_boost": 0.3,       # eye wide is sent as eyelid above 1 (EyeTrackVR module)
        "brow_link": 0.6,
        "brow_gain": 0.0,            # eyebrows off: the cameras barely see them
        "auto_eyelids": True,        # keep adapting the "fully open" level while playing
        "auto_drift": False,         # slowly keep average gaze where it was after calibration
        "drift_max_deg": 3.0,
        "slip_warn_px": 7.0,         # headset moved this much (camera pixels) -> ask for quick calibrate
        "save_play_frames": False,   # keep some camera frames from normal use for background training
        "play_dir": "data/play",
        "play_keep_frames": 60000,
        "background_training": False, # train gently in the background while live tracking runs (experimental)
        "squint_gain": 1.0,
        "wide_gain": 1.0,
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
        old = user.get("config_version", 1)
        if old < CONFIG_VERSION:
            for v in range(old + 1, CONFIG_VERSION + 1):
                for section, key in _UPGRADED.get(v, []):
                    user.get(section, {}).pop(key, None)
            merged = _merge(DEFAULTS, user)
            merged["config_version"] = CONFIG_VERSION
            try:
                path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
            except OSError:
                pass
            return merged
    return _merge(DEFAULTS, user)


def save_setting(section, key, value, path=None):
    """Changes one value in config.json, keeping everything else."""
    path = Path(path) if path else CONFIG_PATH
    data = {}
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
    data.setdefault(section, {})[key] = value
    try:
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        pass


def resolve_path(p):
    """Paths in config.json are relative to the app folder."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p
