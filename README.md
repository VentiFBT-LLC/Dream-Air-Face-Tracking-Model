# Dream Air Eye Tracking

A personal eye-tracking app for the Pimax Dream Air. SRanibro supplies the eye cameras; this app
records your eyes, trains **your own** model on your GPU, and sends tracking to VRCFaceTracking.

## Install / update

Double-click **`Build App.bat`**. It sets up everything in `build-tools\` (Python, and PyTorch for the
GPU, about 3 GB the first time), builds the app, tests it, and puts it in **`App\DreamAirEyeTracking.exe`**.
Run it again after every update. Your recordings, models and settings in `App\` are kept.
At the end it says whether **Training tools: OK**. If it says NOT working, send `build_log.txt` to Claude.

If Windows SmartScreen warns, click **More info → Run anyway**.

## One-time setup

1. **SRanibro**: Settings → Output → tick **Enable HTTP output** (it must keep running in the background).
   Close PimaxEVO (it blocks the cameras). Only one SRanibro window.
2. **VRCFaceTracking**:
   - The build installs our own **Dream Air Eye Tracking** module (gaze, eyelids, wide, squint, pupils,
     eyebrows). Close VRCFaceTracking before building, restart it after. If it doesn't appear, use
     Module Registry → Install Module from .zip → `App\DreamAirVRCFTModule.zip`.
   - Once it works, uninstall the EyeTrackVR (ETVR) module so they don't compete for the eyes.
   - The module also takes **Baballonia's mouth** (OSC port 8888), so disable/uninstall the Babble
     module; keep Baballonia itself running with its normal OSC output.
   - Remove/disable SRanibro's VRCFT module, so two things don't send eyes.
   - Mouth: keep using Baballonia with the Babble module as before.

## Use

The app has three tabs. The camera previews at the top must show your **eyes** (a red warning appears if not).

**1. Record** – press **Record session**, put the headset on, follow the prompts on the black panel
(about 3.5 minutes): dots, a moving dot, then eyelid prompts (close, close tight, half, winks, squint and
wide while looking in different directions, slow blink / squint / widen). When your eyes are closed,
**open them at the beep**. Record **3–5 sessions**, taking the headset off and on between them.

**2. Train** – press **Start training**. With **Keep training** ticked it keeps going and picks up new
recordings by itself, so you can record and train at the same time. Each round shows the gaze error in
degrees (lower is better; Quest Pro is roughly 1.5–2°) and how often open/closed is right.

**3. Live** – press **Start live tracking**, then **Quick calibrate** (15 s: five dots + close your eyes)
each time you put the headset on. Bars show eyelids, squint, wide and gaze. Tracking goes to VRCFT's
EyeTrackVR module on port 8889. If live is running while training, it switches to each better model automatically.

## Keeps improving by itself

- While **Live** runs it saves some camera frames from normal use (`App\data\play`, oldest deleted
  automatically) and trains **gently in the background** (low priority, about a third of the GPU).
  These frames have no answers; they teach the model to stay steady in your real conditions.
- It keeps adapting your "fully open" eyelid level, slowly corrects gaze drift (max 3°), and warns
  **HEADSET MOVED – press Quick calibrate** when the headset shifted on your face.
- **Record → Top-up session (about 2 min)** practises only what the model is currently worst at.

## Tuning (Settings → config.json, restart the app after)

`live` section:
- `gaze_min_cutoff` lower = steadier when still; `gaze_beta` higher = less lag on fast moves.
- `gaze_gain` / `max_gaze_deg`: how far the avatar's eyes move.
- `invert_x` / `invert_y`: if the avatar looks the wrong way.
- `lid_link`: 0 = eyelids fully independent, 1 = always together (winks still work if `wink_enabled`).
- `blink_close_below`: when an eye counts as closed (gaze is held during blinks).
- `squint_gain`, `wide_gain`.
- `model.ipd_mm`: your IPD (used for per-eye gaze labels).

## What's where

`App\data\sessions\` recordings (about 0.3 GB each) · `App\models\` model.onnx, calibration.json, checkpoint
· `App\app_log.txt` log.

## How it works

- Recording: frames are labelled with where the dot is relative to your head (SteamVR head pose),
  plus eyelid/squint/wide values from the prompts, including slow ramps for in-between values.
- Model: one small CNN for both eyes (right eye mirrored), predicting gaze + its own uncertainty,
  openness, squint and wide. Heavy augmentation simulates headset slip and lighting changes.
- Live: per-eye calibration → confidence-weighted blend of both eyes (an eye turned away from its camera
  counts less) with vergence → gaze held during blinks → One Euro smoothing → wink-aware eyelid linking.
