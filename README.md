# Dream Air Eye Tracking

A personal eye-tracking app for the Pimax Dream Air. It uses SRanibro as the camera source
and trains on **your** eyes.

**Stage 1 (this version):** live camera check + recording training sessions.
**Coming next:** training your model, then live tracking into VRCFT.

## Install

**Build it on your PC (no GitHub minutes needed):** double-click **`Build App.bat`**.
It downloads its own build tools into `build-tools\`, builds the app, self-tests it, and puts it in
**`App\DreamAirEyeTracking.exe`**. Run it again after an update; your recordings and settings in `App\` are kept.

**Or download a build:** get **DreamAirEyeTracking-windows.zip** from the newest GitHub release (built
automatically when Actions minutes are available), extract it, and run **DreamAirEyeTracking.exe**.

If Windows SmartScreen warns, click **More info → Run anyway** (the app isn't code-signed).

## Use

1. Start **SteamVR** and **SRanibro**.
2. In SRanibro: **Settings → Output → tick "Enable HTTP output"**.
   Leave **"Camera streaming only" OFF**, so SRanibro keeps tracking normally.
3. Open the app. Both eyes should appear with their fps (about 120 on the Dream Air).
4. Click **Record session** and put the headset on. A panel in VR guides you through it (about 3 minutes):
   - **Dots**: look at each one and keep your head still. The ring shrinks onto the dot.
   - **Moving dot**: follow it with your eyes only.
   - **Eyelid prompts**: closed, half-closed, squint, wide, winks, looking down/up, normal blinks.
     When your eyes are closed, **open them at the beep**.
5. **Record 4–6 sessions, taking the headset off and back on between each.**

Options in the app:
- **Quick test**: a 1.5-minute session for checking that everything works.
- **Show prompts on the monitor instead of in VR**: for testing without the headset.
- **Open recordings folder / Open last sample frames**: see what was captured.
- **Settings**: opens `config.json` (restart the app after changing it).

## Where recordings go

`App\data\sessions\<date_time>\` (inside the app folder). Each session is roughly 0.2–0.5 GB.

## For development

Every push to `main` builds the app on GitHub (Windows), runs a self-test against a fake
eye stream, and publishes a new release with the zip.
Run from source: `pip install -r requirements.txt`, then `python app.py`.
