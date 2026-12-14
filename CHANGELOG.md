# Changelog

## Build 32 (app 0.6.0)

Steadier gaze when the headset shifts on your face, and no more dead zone around the centre. **After updating, record a
new session (or a top-up) and retrain.** Older models still load.

- **Follow headset slips** (on by default, next to Keep gaze aligned): when the headset slides on your face, live
  tracking moves the part of each camera picture the model reads to follow your eye. Before, a slip of a few pixels
  made the gaze scatter by several degrees; now it holds. The status line shows the slip, for example "following a
  headset slip: left 12 px right, 3 px down".
- Training lines your recordings up first, since the headset sits a little differently each time. A new model stores
  where your eyes sat, so following works straight away. With an older model the app takes its own picture 2 seconds
  after live tracking starts and after each Quick calibrate or Recentre gaze.
- HEADSET MOVED now shows only when the headset moved too far to follow, or the eye can't be found for 5 seconds.
- `slip_warn_px` is gone from config.json; `slip_follow` turns the new following on or off.
- **No more dead zone around the centre.** Small eye movements near straight ahead could stick to the centre. The
  recordings had almost no gaze 3–8° from the centre (the nearest dots were 8° and 10° out), while every eyelid,
  squint, wink and blink prompt sits on the centre dot, so the centre carried 41 % of what training learnt about gaze.
  - Training now limits how much any one spot of gaze counts, so the centre no longer outweighs everything else. The
    eyelid, squint and wide prompts still count in full for those.
  - The full session and top-ups add 16 dots 4° and 7° from the centre and a small moving dot through the centre (the
    full session is now about 8 minutes).
  - On real recordings, retrained: gaze error within 10° of the centre fell from 3.3° to 1.3°.
  - **Record a new session, or a top-up, and retrain.** Retraining on older recordings uses the new limit, but
    can't add the missing directions.

## Build 31 (app 0.5.0)

The eye tracking developed in Facet is now part of this app. **Retrain after updating:** older models still load,
but a new model is cropped around each eye, scores itself on a recording it didn't learn from, and can learn your
pupil position.

### Recording
- New session (about 7.5 minutes): dots in two halves, the outer dots again, a moving dot, eyelids closed, tight,
  three-quarters, half and a quarter open, winks, squint and wide at the centre and at the edges, slow ramps, normal
  blinking and check dots.
- In-between eyelids: a picture shows how far to close your eyes.
- Guided slow blink: a tone falls as you close and rises as you open.
- The prompts now move with your head, so a small head movement no longer spoils a recording.
- Fixed the flickering prompt panel in the headset.
- A recording stopped before the end is no longer kept. Only complete recordings are used for training.
- **Manage recordings...**: see your recordings and calibration sections, and delete the ones that went wrong
  (they go to the Recycle Bin). The next training then starts fresh.
- **Mark your pupils...**: click your pupil, or outline the iris and eyelids, in frames from your recordings, hardest
  first. The model learns where your pupil is from these marks.

### Training
- New trainer: an eye crop per eye, scoring on a held-out recording, and the current model kept when the new one
  scores worse. The training test in Build App.bat uses it.
- After a new model, the calibration is measured again from your calibration sections.
- Removed: "Keep training" and training in the background during live tracking.

### Live tracking
- Each eye is tracked on its own. Bad frames are caught before they reach your avatar, the other eye fills in during
  a glitch, a wink isn't taken for a blink, and the eyelids can't jitter shut while open.
- Five-point eyelid calibration (closed, a quarter, half, three-quarters and open).
- **Keep gaze aligned** (on by default) slowly corrects small headset shifts, up to 5°. It replaces the drift
  correction.
- The camera preview shows the model's pupil point once the model has learned it.

### Calibration sections (new tab)
- Eyes open and closed, In-between eyelids, Winks, Blinks, Squint and wide, and Looking around, plus Recentre gaze and
  Set wide neutral. Each one measures one thing in the headset and saves it into your calibration at once. Its frames
  are kept as a recording for training.

### VRCFaceTracking module
- Installed into its own folder, `CustomLibs\5f1d2c7e-0d3a-4c1e-9a43-6e2b8d7a1f01\`, with `module.json`, the same way
  VRCFT installs modules. An older loose `DreamAirModule.dll` is removed. Restart VRCFaceTracking after building, and
  keep only one eye tracking module turned on.

### Settings (config.json)
- New under `live`: `eye_mode` (`independent` or `fused`), `auto_align`, `align_max_deg`, `outlier_gate` and the
  bad-frame settings.
- Removed: `auto_drift`, `drift_max_deg`, `background_training`, `save_play_frames`, `play_dir`, `play_keep_frames`.
- Each dot is now held for 1.5 seconds (was 1.0). Existing settings files are updated when the app starts.

## Build 30 and earlier
See the [releases page](https://github.com/VentiFBT-LLC/Dream-Air-Face-Tracking-Model/releases).
