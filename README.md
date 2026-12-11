# Dream Air Eye Tracking

Eye tracking for the **Pimax Dream Air** that learns **your** eyes. SRanibro supplies the eye cameras;
this app records your eyes, trains your own model on your graphics card, and sends gaze, blinks,
squint, wide and pupils to VRChat through VRCFaceTracking (VRCFT).

Everyone trains their own model. A model trained on someone else's eyes won't work well for you.

> **Unofficial project.** Not affiliated with, endorsed by, or supported by Pimax. "Pimax" and "Dream Air" are
> trademarks of their owner and are used here only to say which headset this works with.

## What you need

- Windows 10 or 11 and an **NVIDIA graphics card** (RTX 30 series or newer recommended). Training runs on the GPU.
- **Pimax Dream Air** with **SRanibro** for the eye cameras, and **SteamVR**.
- **VRCFaceTracking** installed through Steam.
- About **10 GB** of free disk space and an internet connection for the first build (see below).

### What the 10 GB is for

| What | Size |
|---|---|
| **PyTorch with NVIDIA GPU support**: the training engine, and the biggest part | about 5–6 GB |
| Python, the other libraries, and .NET (to build the VRCFT module) | about 1 GB |
| The built app itself | about 0.5 GB |
| **Your recordings**: about 0.3 GB per session (5 sessions plus a few top-ups) | about 2 GB |
| Your trained model | a few MB |

Total: about **8–9 GB**. The tools are a one-time download kept in `build-tools\`, and later updates reuse them.
Only the recordings keep growing as you record more sessions. You can delete old ones in `App\data\sessions\`
if you need the space back.

## 1. Build the app

1. Unzip this folder somewhere with plenty of space (not inside OneDrive).
2. **Close VRCFaceTracking**, then double-click **`Build App.bat`**.
   The first time, it downloads everything it needs into `build-tools\` (Python, PyTorch, .NET; about 3–4 GB),
   so it takes a while. It builds the app, tests it and installs the VRCFT module.
3. At the end it should say:
   - **Training tools: OK**
   - **VRCFT module: installed**

   Your app is **`App\DreamAirEyeTracking.exe`**.

If Windows SmartScreen warns, click **More info → Run anyway**.
If anything says it failed, look in `build_log.txt` in the same folder (send it to whoever gave you the app).

Run `Build App.bat` again after every update. Your recordings, models and settings in `App\` are kept.

## 2. One-time setup

**SRanibro**
- Settings → Output → tick **Enable HTTP output**. Keep SRanibro running in the background.
- Close PimaxEVO (it blocks the cameras) and only run one SRanibro window.
- Turn off SRanibro's own VRCFT output/module, so two things aren't sending eyes.

**VRCFaceTracking**
- Start VRCFaceTracking again after the build. You should see the **Dream Air Eye Tracking** module.
  If not: Module Registry → **Install Module from .zip** → choose `App\DreamAirVRCFTModule.zip`.
- **Uninstall the EyeTrackVR (ETVR) module and the Babble module.** The Dream Air module handles the eyes and,
  if you use a Babble mouth tracker, the mouth too, so other modules would fight over the same data.
- **Mouth tracking (optional):** keep **Baballonia** running with its normal OSC output (port 8888).
  The Dream Air module picks the mouth up from there. You don't need the Babble module for it.

## 3. Use the app

Open `App\DreamAirEyeTracking.exe`. The camera previews at the top must show your **eyes**
(a red warning appears if they don't). The app has three tabs.

### Record
Press **Record session**, put the headset on and follow the voice and on-screen prompts (about 3.5 minutes):
look at dots, follow a moving dot, then close, half-close, squint and widen your eyes while looking around.
When your eyes are closed, **open them at the beep**.

Record **3–5 sessions** to start, taking the headset off and on between them so the model learns
small changes in how the headset sits.

### Train
Press **Start training**. Each round shows:
- **Gaze error in degrees**: lower is better. Quest Pro is roughly 1.5–2°, and a good model here gets around 2–2.5°.
- **Blink accuracy**: how often open/closed is right.

With **Keep training** ticked, it keeps improving and picks up new recordings automatically.
It only ever saves a model that's better than the last one.

### Live
Press **Start live tracking**, then **Quick calibrate (15 s)** (five dots, then close your eyes)
**every time you put the headset on**. The bars show eyelids, squint, wide and gaze, and tracking goes to
VRCFT's Dream Air module.

The **Adjust** sliders fine-tune it live and save automatically. For example, if your avatar seems to look
slightly up or down, move the gaze offset.

If you use mouth tracking, press **Mouth: learn neutral face (3 s)** with a relaxed face and your mouth closed.
This stops the avatar's mouth from sitting slightly open.

## Making it better over time

- **Record → Top-up session (about 2 min)** records extra practice on whatever the model is currently worst at,
  for example squinting while looking sideways. Record one, then let it train.
- More sessions (from different days and headset positions) generally means steadier tracking.

## Fine-tuning (Settings → config.json, restart the app after)

Under `live`:
- `gaze_min_cutoff`: lower = steadier when still. `gaze_beta`: higher = less lag on fast eye movements.
- `gaze_gain` / `max_gaze_deg`: how far the avatar's eyes move.
- `invert_x` / `invert_y`: if the avatar looks the wrong way.
- `lid_link`: 0 = eyelids fully independent, 1 = always together (winks still work if `wink_enabled`).
- `blink_close_below`: when an eye counts as closed.
- `squint_gain`, `wide_gain`: strength of squint and wide.

Under `model`: `ipd_mm` is your IPD in millimetres.

## Where things are

- `App\data\sessions\`: your recordings (about 0.3 GB each)
- `App\models\`: your trained model and calibration
- `App\app_log.txt`: the app's log

Your recordings and model are your own eye data. Don't share the `App\data` or `App\models` folders.

## How it works

- **Recording:** each camera frame is labelled with where the dot is relative to your head (SteamVR head pose),
  plus eyelid, squint and wide values from the prompts, including slow ramps for in-between values.
- **Model:** one small neural network for both eyes (the right eye is mirrored). It predicts gaze plus its own
  uncertainty, openness, squint and wide. Heavy augmentation simulates headset slip and lighting changes.
- **Live:** per-eye calibration → confidence-weighted blend of both eyes (an eye turned away from its camera
  counts less) → gaze held steady during blinks → One Euro smoothing → wink-aware eyelid linking →
  sent to the VRCFT module over UDP (127.0.0.1:8890).

## Contributing

Improvements are welcome! Fork the repo, make your changes, and open a **pull request**. Please describe
what you changed and how you tested it (gaze error and blink accuracy before and after help a lot).

Never commit recordings, trained models or `config.json`. They're personal eye data and are excluded
by `.gitignore`.

## Credits and third-party software

All code in this repository was written for this project. It doesn't contain code copied from SRanibro,
Baballonia, EyeTrackVR or VRCFaceTracking; it only talks to them (SRanibro's camera stream, Baballonia's
OSC output, and the VRCFaceTracking module interface).

The build downloads these libraries, each under its own license: PyTorch (BSD), ONNX and ONNX Runtime
(Apache 2.0 / MIT), OpenCV (Apache 2.0), NumPy (BSD), Pillow (MIT-CMU), OpenVR (BSD), PyInstaller
(GPL with an exception that allows building apps under any license) and Microsoft .NET (MIT).
The VRCFT module is built against the VRCFaceTracking files already installed on your PC; none are included here.

Smoothing uses the published "One Euro Filter" technique (Casiez, Roussel & Vogel, 2012).

## License

Copyright (C) 2026 Venti FBT LLC

This program is free software: you can redistribute it and/or modify it under the terms of the
**GNU General Public License version 3** (see [`LICENSE`](LICENSE)).

In short: anyone may use, study, change and share it. If you share a copy or a modified version,
it must stay under the same license with its full source code available for free.
It comes with **no warranty**.
