# AirPad

A touchless MIDI controller for Ableton Live 12, played with your hands in front of a webcam.
Inspired by the AKAI APC64. Design and roadmap: [ARCHITECTURE.md](ARCHITECTURE.md).

**Current state: Phase 3, MIDI.** 16 RGB pads overlaid on your webcam image; point and pinch to hit them with
either hand. Every hit is sent to Ableton Live as MIDI Note On / Note Off, and no note can stay stuck.

---

## Installation (Windows)

1. **Python 3.13, 64-bit** from python.org (tick "Add python.exe to PATH"). Check with `py -3.13 --version`.
   Use a fresh virtual environment rather than Anaconda's base environment.
2. In a terminal (PowerShell) inside this project folder (e.g. MIDICon):

   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

   macOS / Linux: `python3.13 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.

3. The hand model (`models/hand_landmarker.task`, 7.8 MB) downloads automatically on first run.
   If your network blocks it, download it from the URL in `config.py` (`TrackingConfig.model_url`) and save it in `models/`.

### Dependencies

| Package | Why |
|---|---|
| `mediapipe` (≥ 0.10.30) | Hand Landmarker (Tasks API) |
| `opencv-python` | webcam capture, image resize/colour conversion |
| `numpy` | landmark maths and smoothing |
| `pygame` | window, rendering, keyboard; later also the Windows MIDI fallback backend |
| `mido` | MIDI messages and ports |
| `pytest` | unit tests |

`python-rtmidi` is optional: it has no Python 3.13 wheel for Windows yet, so on Windows AirPad uses Mido's PortMidi
backend inside Pygame (no extra install), plus loopMIDI as the port Ableton sees. Details in ARCHITECTURE.md §1.

---

## Running

```powershell
python tools\verify_install.py   # self-check: imports, model, camera, fps, latency (hold your hands up)
python main.py                   # start AirPad
python main.py --list-cameras    # find your webcam index if 0 is not the right one
python main.py --camera 1        # use another webcam
python main.py --backend msmf    # try Media Foundation if DirectShow misbehaves
python main.py --write-config    # write config.json with every setting, then edit it
python main.py --list-midi       # list MIDI outputs and show which one AirPad will use
python main.py --midi-port "loopMIDI Port"   # prefer a specific output
python tools\midi_test.py        # send a test pattern to Ableton, no camera needed
```

Play: point your index finger at a pad (it lights up with a white outline), then **pinch thumb and index** to hit it.
Hold the pinch to hold the pad, open your fingers to release. Clicking a pad with the mouse also plays it.

Keys: **M** next MIDI output port · **P** MIDI panic (all notes off) · **C** webcam image on/off · **L** landmarks on/off · **D** debug stats · **H** swap Left/Right labels · **F** fullscreen · **Q / Esc** quit.

### Configuration

Every setting has a default in `config.py`. To change one, run `python main.py --write-config` and edit
`config.json` (only the keys you keep are applied). Useful ones:

| Key | Default | Meaning |
|---|---|---|
| `camera.index` / `backend` | 0 / auto | which webcam and capture API (auto = DirectShow on Windows) |
| `camera.width`, `height`, `fps` | 1280, 720, 60 | *requested* format; the actual one is shown in the debug overlay |
| `camera.fourcc` | MJPG | needed by most webcams for 60 fps; set `""` if your camera fails to open |
| `tracking.swap_handedness` | true | flips MediaPipe's Left/Right label (it comes out reversed on mirrored webcam input); toggle live with H |
| `smoothing.min_cutoff` | 1.2 | lower = steadier when still (more lag) |
| `smoothing.beta` | 12.0 | higher = less lag on fast moves (more jitter) |
| `interaction.region` | 0.15, 0.12, 0.85, 0.88 | orange "play area" mapped to the controller surface |
| `interaction.pinch_on` / `pinch_off` | 0.28 / 0.40 | pinch closes below `pinch_on`, opens above `pinch_off` (the two ticks on each hand's meter) |
| `interaction.pinch_refractory_s` | 0.08 | after a release, closing again this soon counts as a shaky release, not a new hit |
| `interaction.pinch_lookback_s` | 0.06 | a pinch hits the pad you pointed at this long before it closed |
| `interaction.hover_margin` | 0.12 | how far (fraction of a pad) you must cross into a neighbour before hover moves |
| `controller.rows` / `cols` | 4 / 4 | grid size (becomes 8×8 in Phase 4) |
| `controller.base_note` | 36 | bottom-left pad note (C1, Ableton Drum Rack layout) |
| `controller.notes` | [] | optional explicit note list, row by row from the top-left |
| `midi.output_names` | AirPad, loopMIDI, Loopback | output port used: first one whose name contains one of these |
| `midi.pad_channel` | 1 | MIDI channel of the pads (1-16) |
| `midi.backend` | auto | `rtmidi` if installed, else `pygame` (PortMidi) |
| `midi.note_off_mode` | note_off | or `velocity_zero` (Note On with velocity 0) |
| `ui.view_margin` | 0.06 | how much camera image is shown around the play area (smaller = bigger pads) |
| `ui.camera_brightness` | 130 | dims the webcam so the pads stay readable (255 = full brightness) |

---

## Tests

```powershell
python -m pytest
```

71 unit tests cover smoothing, geometry, configuration, hand identity, handedness voting, hand features,
the pinch state machine (flicker, shaky releases, hands entering already pinched, tracking dropouts, look-back
targeting), the pad grid (layout, sticky hover, press/release ownership) and an end-to-end engine run where one
synthetic pinch must produce exactly one Note On and one Note Off, plus the MIDI engine (port matching, retrigger,
stuck-note panic on exit, reconnect after the port disappears) with a fake port. No camera or MIDI device needed.

---

## Phase 1: what was built

* **`vision/camera.py`**: capture thread that keeps only the newest frame (no stale-buffer lag), mirrors it,
  requests resolution/fps/MJPG from config and reads back what the driver actually gives, and reconnects automatically if the camera is busy or unplugged.
* **`vision/hand_tracker.py`**: MediaPipe Tasks `HandLandmarker` in VIDEO mode, up to 2 hands, confidence thresholds,
  optional downscale before inference; returns plain NumPy arrays so nothing else depends on MediaPipe.
* **`vision/landmark_processor.py`**: stable hand IDs across frames, a One Euro filter per hand (jitter-free when still,
  low lag when moving), majority-vote handedness, and features: fingertips, palm centre and size, wrist angle,
  pinch ratio (scale-invariant), extended fingers, and the index-tip cursor in controller coordinates.
* **`engine.py`**: the real-time thread (camera → tracking → features), decoupled from rendering. MIDI will be sent from here in Phase 3.
* **`interface/`**: dark instrument UI: webcam stage with skeletons and play area, per-hand cards (pinch meter with
  thresholds, wrist angle, cursor, finger states), a controller-surface map showing where each fingertip lands on the upcoming 4×4 grid, and live performance stats.
* **`tools/verify_install.py`**: checks the environment and measures your camera fps, inference time and frame-to-hands latency.

## Phase 1: testing checklist

Run `python tools\verify_install.py` and then `python main.py`, and check:

1. The window opens, the top bar shows **CAMERA LIVE**, and the image behaves like a mirror (raise your right hand: it appears on the right and is labelled RIGHT, in pink).
2. Both hands are tracked at once with separate colours and IDs that do not swap while you move.
3. Holding still, the fingertip dots are steady (no visible shimmer). Moving fast, the skeleton keeps up.
4. Touch thumb and index: the pinch value drops below the first tick on the meter and the thumb-index line turns orange. Open hand reads roughly 0.6-1.0.
5. Fist shows 0/5 fingers up, open hand 5/5, pointing shows only I.
6. Moving your index finger around the orange play area moves the dot across the whole controller-surface map, corner to corner.
7. The debug overlay (bottom left) shows camera fps, inference ms and frame→hands ms.
8. C, L, D, F work; Q closes the app and the webcam light switches off immediately.
9. Optional: unplug a USB webcam while running; the app shows reconnecting and recovers when plugged back in.

Please send back the output of `verify_install.py` (fps, inference, latency) and anything that felt off
(jitter, lag, wrong handedness, pinch values that seem too high/low for you). Those numbers set the thresholds for Phase 2.

## Phase 2: what was built

* **`vision/gesture_recognition.py`**: pinch state machine per hand. Two thresholds (close below 0.28, open above
  0.40) so the pinch cannot flicker; a hand must be seen open before it can fire; closing again within 80 ms of a
  release counts as one shaky pinch, not two; a dropout under 120 ms keeps the pinch, a longer one releases it.
  The hit uses the cursor position from 60 ms *before* the pinch closed, because closing the pinch pulls the index tip
  down toward the thumb. Also a coarse pose label (point, open, fist, two, pinch) shown on the hand cards.
* **`controller/pad_grid.py`**: 4×4 grid with a distinct colour per pad, note numbers in Ableton Drum Rack layout
  (C1 = 36 bottom-left), sticky hover so the highlight does not jump around on pad borders, press/release per owner
  (each hand, plus the mouse) and an "all off" for shutdown. It produces `PadEvent`s, which Phase 3 turns into MIDI.
* **`engine.py`**: runs gestures and pad logic right after tracking on every camera frame, and sends pad events
  to listeners (the MIDI engine in Phase 3) with the time from frame arrival to event.
* **Interface**: the pad grid is now the main view (same shape as the orange play area, so movement maps evenly);
  camera with skeletons is a picture-in-picture; hand cards show pose and pinch meter; the event log shows each
  on/off with its note and latency, and the pinch counter lets you check one pinch = one hit.

## Phase 2: testing checklist

1. Point at each of the 16 pads in turn: the white outline follows your fingertip, and doesn't flicker between two pads when you rest on a border.
2. Pinch over a pad: it flashes and stays bright while you hold, and goes dark when you open. The event log shows `ON` then `off`.
3. Do 20 deliberate pinches: the `pinches` counter and the number of `ON` lines/pad hit counts should match (one hit per pinch, no doubles).
4. Pinch on pads in the top row and the bottom row: the hit lands on the pad you were pointing at, not the one below.
5. Hold a pinch and move your hand out of the camera view: the pad releases (an `off` appears) within about a tenth of a second.
6. Bring your hand into view already pinched: nothing fires until you open and pinch again.
7. Two hands: each has its own cursor and can hold a different pad at the same time.
8. Fast drumming: alternate quick pinches; note the latency numbers in the log (ms from frame arrival to event).
9. Mouse: clicking a pad plays it.

Please tell me how many of the 20 pinches registered correctly, whether any hit landed on the wrong pad, and what
pinch values the meter shows for your relaxed hand and for a light pinch. That decides whether we tune the thresholds before MIDI.

## Phase 3: MIDI into Ableton Live 12

### One-time setup (Windows)

1. **Install loopMIDI** (free, by Tobias Erichsen: tobias-erichsen.de > Software > loopMIDI). Start it, type
   `AirPad` in "New port-name" and click **+**. Leave loopMIDI running (it can start with Windows).
   *Alternative on Windows 11 with Windows MIDI Services:* its built-in loopback ports also work (AirPad matches "Loopback").
2. `pip install -r requirements.txt` (adds `mido`).
3. Check the port: `python main.py --list-midi` should say `AirPad would use: AirPad`.
4. **Ableton Live 12**: *Options > Settings > Link, Tempo & MIDI*. Under MIDI Ports, find **In: AirPad** and turn
   **Track** on (Remote too if you later want to MIDI-map things). Leave **Out: AirPad** off, so Ableton does not
   send MIDI back into the same port.
5. Create a MIDI track, drop a **Drum Rack** kit on it (e.g. *Core 808 Kit* from the browser's Drums), set
   *MIDI From* to **AirPad** (or All Ins) and *Monitor* to **In** (or arm the track).
6. *Settings > Audio*: driver type **ASIO** (your interface's driver, or ASIO4ALL) and a buffer of **128-256 samples**
   so the audio side adds only a few milliseconds.

### Test

1. `python tools\midi_test.py`: Ableton plays the 16 pad notes one by one and then two bars of beat. If this works,
   MIDI is set up correctly.
2. `python main.py`: the top bar shows a green **MIDI AIRPAD** pill. Pinch the pads: the Drum Rack pads light up in
   Ableton and play. Bottom-left pad = C1 (36) = first Drum Rack pad, matching Ableton's own layout.

### What was built

* **`midi/midi_engine.py`**: opens the output by name and keeps retrying every 2 s, so it does not matter whether
  loopMIDI/Ableton start before or after AirPad, or restart. Sends Note On/Off and CC immediately from the tracking
  thread (the event log's ms value is now frame arrival → MIDI sent). Every sounding note is tracked: re-hitting a
  sounding pad sends Note Off first, and on exit, port loss, **P** (panic) or a crash, held notes get Note Off and each
  used channel gets All Notes Off (CC 123).
* **`midi/midi_devices.py`**: picks the backend (python-rtmidi if installed, otherwise PortMidi via pygame), lists
  ports, matches them by name, and creates a virtual "AirPad" port on macOS/Linux.
* **`midi/midi_mapping.py`**: pad events → notes on the configured channel (grows into the full mapping system in Phase 4).
* **UI**: the pads are drawn over a larger, cropped webcam image, exactly on the play area. Top bar shows the MIDI port
  status; **M** switches to the next output port.
* **`tools/midi_test.py`**: camera-free MIDI check.

### Phase 3 testing checklist

1. `midi_test.py` plays in Ableton (notes, then the beat).
2. Each pinch plays exactly one drum hit; holding a pinch on a sustained sound (e.g. a Simpler sample in Gate/Classic
   mode) holds it, opening your fingers stops it.
3. Hold a pinch and pull your hand out of view: the sound stops.
4. Hold a pinch and press **Q**: AirPad closes and nothing keeps sounding in Ableton.
5. Close loopMIDI's port (or restart loopMIDI) while AirPad runs: the pill turns yellow/red, then green again after it comes back.
6. Read the ms values in the event log while drumming: that is camera-frame → MIDI latency. Tell me roughly what you see.

## Troubleshooting

* **MIDI NO PORT**: loopMIDI is not running or has no port; create one named `AirPad`. `python main.py --list-midi` shows what AirPad sees.
* **Ableton gets nothing**: in Settings, *In: AirPad* needs Track on; the track's MIDI From must be AirPad or All Ins, and the track must be armed or monitoring In.
* **Notes play twice / loopMIDI shows a red mute**: Ableton's *Out: AirPad* is on, which makes a feedback loop. Turn it off.

* **Pinch fires too easily / not at all**: watch the pinch value on your hand card. Set `interaction.pinch_on` a bit above what a light pinch reads and `pinch_off` a bit below your relaxed hand, in `config.json`.

* **Camera unavailable**: close other apps using it (Teams, Zoom, OBS, the Camera app); try `--list-cameras`, `--camera 1`, or `--backend msmf`.
* **Low fps (≈15)**: webcams lower their frame rate in dim light. Add light in front of you; try `"fourcc": ""` or a lower `width/height`.
* **`ImportError` / DLL errors for mediapipe**: make sure you use 64-bit Python 3.13 in the virtual environment, and install the latest Microsoft Visual C++ Redistributable (x64).
* **Hands flicker in and out**: lower `tracking.min_detection_confidence` to 0.5, improve lighting, keep hands inside the play area, avoid a busy background behind your hands.
