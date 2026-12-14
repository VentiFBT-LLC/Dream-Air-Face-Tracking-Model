# facet_eye: the eye-model trainer (developer notes)

This trains the Dream Air's per-user eye model from the user's own recordings. It writes model format `facet-eye` v3; with enough pupil marks it adds the v3.1 `pupil` output. It is the trainer developed in Facet's eye tracking (which built on this app's original trainer), ported back into Dream Air Eye Tracking under GPL-3.0. It replaces `eyetrack/train.py` and `eyetrack/selftest_train.py`.

Run it from the repo root (or the app folder holding `facet_eye\`):

```
python -u -m facet_eye.train --data <App>\data\sessions --out <App>\models --ipd <mm> [--extra-data <folder>]...
python -u -m facet_eye.selftest          # toolchain check: prints PASS or FAIL: <why>
```

| file | what it does |
|---|---|
| `data.py` | Reads the recordings and their labels (labelled recordings, with `label_version` in meta.json, state every label in the step; older ones such as build-30 recordings get two label rules: squint openness and the open eye during a wink), and the user's pupil marks (`labels_manual.json`), spread over the frames around each mark. Holds the live preprocessing reference (`crop_px`, `prep_eye`, `to_input`) and the automatic eye crop. The app imports it, so it never imports torch or onnx. |
| `model.py` | The network: a small residual CNN, one network for both eyes, with an optional pupil head. |
| `train.py` | Two passes. First a held-out pass (the newest complete recording is kept out, with an early stop on its error), then a final pass on everything. It also checks that the new model beats the current one. |
| `export.py` | Writes `model.onnx`, `model_meta.json` and `train_status.json`. |
| `selftest.py` | Synthetic recordings with pupil marks, a 2-round training run, export, and ONNX checks (with and without the pupil output). |

What it does differently from the original trainer:
- **Eye crop.** Each eye is cropped before resizing, so the eye covers more of the 112×112 input. The crop is found from the data: the square where the image follows the gaze.
- **Training from scratch.** Every run trains fresh (minutes on a GPU); it never continues an old checkpoint.
- **Other recordings stay out by default.** `--extra-data` adds them, but on the user's data they didn't improve held-out gaze, and they lowered held-out blink accuracy from 99.3% to 95.3%.
- **Honest scores.** The scores in `model_meta.json` come from a recording the model never trained on.
- **Prompts where the eye wasn't on the dot.** Before training, a short screening run (6 rounds) on every recording finds the prompts it can't fit: per prompt and eye, a mean gaze error over 5° and over 5× the median prompt's. Their labels disagree with their images (not ready yet, looking away), so their gaze labels are dropped for training and for every score; their eyelid labels stay. `model_meta.json` lists them under `left_out_prompts`. Found on the user's data: a recording stopped after 9 s whose first dots were 12–14° off, one of which had landed in the held-out prompts. `--screen off` turns this off.
- **Winks.** Labelled recordings give a wink 2 s to close and 4.5 s recorded. In older recordings the eye that stays open is labelled open from 1.5 s into a wink prompt, so a wink doesn't drag the other eye shut.
- **Squints.** A squint is labelled partly open, openness 0.6 at a full squint (the calibration's squint floor). Labelled recordings write that into the squint steps, with no gaze (a squinting eye's gaze is off by 4–19°); older recordings get the openness from a rule. This keeps a squint from reading as a blink.
- **Natural blinks.** The normal-blinking prompts carry no openness label (the blinks come whenever they come), so they are labelled from the images: per prompt and eye, each frame's eye crop is compared with the prompt's median frame (the open eye). A run of frames over the threshold, at most 0.6 s long, is a blink, labelled from 0 at the prompt's typical blink depth to 1, so a partial blink stays partly open. Frames well away from a blink are labelled open. Before this, a model learnt closed eyes only from held closures and missed fast blinks: on a held-out blinking recording it caught 0–2 of 24 blinks, and 12–24 of 24 with the labels (3 runs each), with no more open frames read as shut. `--blinks off` turns it off.
- **In-between eyelids.** Labelled recordings and the In-between eyelids section hold the lids three-quarters (`lid_75`), half (`half_closed`) and a quarter open (`lid_25`), matched to a picture in the headset, labelled with that openness; the slow blink follows a picture and a falling then rising tone. Without them the lids were seen almost only open or shut: an unguided slow blink stays open until about 70% of the way, then shuts in under a second, so its even labels were wrong in the middle.
- **Outer dots.** Labelled recordings show the grid's outer ring a second time (phase `grid_edge`), scored on its own so a top-up can ask for it.
- **Pupil marks.** The user can mark pupils by hand in the app; it writes them to `labels_manual.json` in the recording's folder (camera pixels of the unmirrored frame). The trainer only reads that file.
  - One mark on a fixation prompt (grid, grid check, outer ring, look up, look down) labels that eye's frames of the prompt after the settle time. Each frame's pupil is found again by matching the marked frame's eye patch, and frames where it moved more than 3 px (a saccade) or stopped matching (a blink) are left out.
  - On the pursuit, the position is interpolated between marks up to 1 s apart, then checked the same way. Marks every 0.5 s keep the spread labels within about 0.6 px of the image's own pupil.
  - A `closed` or `not_visible` mark labels only its frame; prompts that say the eye is shut already count as "no pupil".
  - With 100 or more labelled frames, the network learns a pupil head next to gaze and eyelids and the model gets the `pupil` output (contract v3.1): where the pupil is in the network input and whether it is visible. Without marks the trainer behaves exactly as before. `--pupil off` turns the head off.
  - About 200 marks on a full recording (one per fixation prompt and eye, the pursuit every 0.5 s) label about 14,000 of its 14,400 gaze frames.
  - Measured in Facet with stand-in marks (an image pupil finder at high confidence, not a person), held out, 6 runs each: held-out gaze error 2.35° with the head against 2.37° without, so no cost to gaze. Mapped back to the camera frame (200×200), the model's pupil was 1.8 px from the finder's on average on one held-out recording, and 3.1 px on a later fitting of the headset, where gaze is harder too. Real user marks are needed to confirm these numbers.
  - The iris and eye-outline shapes in `labels_manual.json` are read past for now; nothing trains on them yet.
- **Headset slip.** The headset sits a little differently each time it goes on, so the eye moves in the camera picture (the user's recordings sit up to 11 px apart). Before training, `slip.align_sessions` lines every recording up to one reference picture per eye (held-out recording included, the same way live tracking lines it up); each recording's offset moves its eye crop (`prep_eye(..., offset=)`), its blink-label crop and its pupil marks, and the automatic crop is found on the lined-up frames. Training also shifts the input by up to ±0.09 of its width, since the live follower is a few pixels off and lags while a slip happens. `model_meta.json` gets `slip_reference` (per eye: `format` `facet-slip-ref-1`, `width`, `height`, base64 `gray`) for the live follower (`eyetrack/live.py`), and `slip_offsets` (per recording and eye, `[dx, dy]` camera px) for information.
