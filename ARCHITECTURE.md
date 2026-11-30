# AirPad: technical design

A webcam-based, touchless MIDI controller inspired by the AKAI APC64, built with
Python 3.13, OpenCV, MediaPipe Hand Landmarker, NumPy, Mido/python-rtmidi and
Pygame, targeting Ableton Live 12.

This document covers the requirements analysis, architecture, performance
bottlenecks, gesture and MIDI design, and the roadmap. Each phase's
implementation notes live in the README.

---

## 1. Requirements analysis

**What makes this hard is not the features, it is the feel.** A pad controller
is judged on three things a webcam fights against:

| Requirement | Why it is hard with a webcam | Our answer |
|---|---|---|
| Low latency (< 50 ms tracking-to-MIDI) | Camera exposure + USB + driver buffering already costs 30-70 ms before we see a frame; inference adds 10-25 ms | Latest-frame capture thread, 60 fps MJPG capture, inference on its own thread, MIDI sent from the tracking thread (never the render loop) |
| No false or double triggers | Landmarks jitter by 0.2-1 % of the image; a pinch "flickers" around any threshold | One Euro smoothing, hysteresis thresholds, per-gesture state machines, refractory periods |
| A pinch should hit the pad you were pointing at | Pinching moves the index tip toward the thumb | Pad is chosen from the cursor position just *before* the pinch began (cursor history) |
| Musical dynamics | There is no physical velocity | Velocity from pinch closing speed (Phase 6) |
| Never a stuck note | Hands leave the frame, tracking drops, app crashes | Central active-note registry; release on gesture end, hand loss, mode change, open palm and exit (incl. CC 123/120 "all notes off") |

Two platform facts (checked against PyPI for this machine, Windows x64 + Python 3.13) shape the plan:

1. **MediaPipe** current releases (0.10.30+ / 1.x) ship Python 3.13 Windows wheels but have **removed the legacy `mp.solutions` API**. We use the **Tasks API** (`HandLandmarker`), with the `hand_landmarker.task` model downloaded automatically on first run.
2. **python-rtmidi 1.5.8** (latest) has **no Python 3.13 Windows wheel**, and on Windows rtmidi cannot create virtual ports anyway (WinMM has no such concept). So on Windows:
   - Ableton sees AirPad through a loopback port: **loopMIDI** (free, Tobias Erichsen) or **Windows MIDI Services** loopback endpoints on Windows 11.
   - Mido talks to that port through **python-rtmidi if it is installed** (it can be built with the Visual Studio Build Tools), **otherwise Mido's PortMidi backend that ships inside Pygame** (`pygame.midi`), which already has a 3.13 wheel. No extra dependency, same Mido code.
   - On macOS/Linux, python-rtmidi creates a true virtual port named "AirPad" with no extra software.

---

## 2. Architecture

### 2.1 Threads and data flow

```
 ┌──────────────┐  latest Frame   ┌───────────────────────────────────────────┐  snapshot  ┌──────────────┐
 │ camera thread│ ───────────────▶│ engine thread (runs once per camera frame)│ ─────────▶ │ UI thread    │
 │ cv2 read()   │  (drops stale)  │ track → smooth → gestures → controller ──┐│ (immutable)│ Pygame 60 fps│
 └──────────────┘                 └──────────────────────────────────────────┼┘            └──────────────┘
                                                                              │ note on/off, CC
                                  ┌──────────────────┐                        ▼
                                  │ sequencer clock  │──────────────▶ ┌──────────────┐ ──▶ loopMIDI / virtual port ──▶ Ableton Live 12
                                  │ thread (Phase 5) │                │ MIDI engine  │
                                  └──────────────────┘                │ (thread-safe)│
                                                                      └──────────────┘
```

* **Camera thread** reads as fast as the camera delivers and keeps only the newest frame (OpenCV's internal buffer otherwise hands you frames that are several frames old).
* **Engine thread** waits for a new frame, runs MediaPipe (which releases the GIL), smooths landmarks, evaluates gestures, updates controller state and sends MIDI immediately. It is never blocked by rendering or vsync.
* **UI thread** (Pygame must own the main thread) draws the latest immutable `EngineSnapshot` at the display rate. UI input (mouse/keyboard) goes back to the engine through a small command queue.
* **Sequencer clock thread** (Phase 5) schedules steps with `perf_counter` deadlines, independent of the camera frame rate, so timing is musically tight even when tracking runs at 30 fps.
* **MIDI engine** is the only component that talks to the MIDI port; a lock makes it safe to call from the engine and sequencer threads, and it owns the active-note registry.

### 2.2 Modules

```
airpad/
├── main.py                 entry point: CLI, wiring, UI loop, orderly shutdown
├── config.py               typed dataclass config + JSON overrides (config.json)
├── engine.py               real-time engine thread + EngineSnapshot          (added: needed to decouple tracking/MIDI from rendering)
├── vision/
│   ├── camera.py           threaded latest-frame capture, reconnects, camera listing
│   ├── hand_tracker.py     MediaPipe Tasks HandLandmarker wrapper → RawHand (NumPy only)
│   ├── landmark_processor.py  hand identity, One Euro smoothing, handedness vote, features
│   └── gesture_recognition.py pinch/palm/point/two-finger/vertical/circular state machines (Phase 2+)
├── controller/
│   ├── pad_grid.py         grid geometry, hover/trigger, colours, note maps     (Phase 2/4)
│   ├── touch_strips.py     8 strips → CC values                                  (Phase 4)
│   ├── controller_modes.py Drum / Note (scales, octaves) / Sequencer modes       (Phase 4)
│   └── step_sequencer.py   8x8 step grid + clock thread                          (Phase 5)
├── midi/
│   ├── midi_engine.py      send note/CC, active-note registry, panic, backend select (Phase 3)
│   ├── midi_mapping.py     JSON-configurable note/CC/channel maps                (Phase 3/4)
│   └── midi_devices.py     list/open ports, virtual port where supported         (Phase 3)
├── interface/
│   ├── renderer.py         draws snapshots
│   ├── components.py       pads, meters, pills, glows
│   └── theme.py            colours, fonts, sizes
├── utils/
│   ├── smoothing.py        One Euro / EMA filters (vectorised)
│   ├── geometry.py         distances, angles, region mapping, aspect correction
│   └── calibration.py      pinch / reach calibration                             (Phase 6)
├── tools/verify_install.py environment + performance self-check
└── tests/                  pytest unit tests (synthetic hands, no camera needed)
```

Rules that keep it modular:
* Only `hand_tracker.py` imports MediaPipe; only `midi/` imports Mido; only `interface/` imports Pygame (plus `main.py` for the event loop).
* Modules receive their own config section, never global state.
* Gestures consume `Hand` objects; the controller consumes gesture *events*; MIDI consumes controller *actions*. Each layer is unit-testable with synthetic input.

### 2.3 Coordinate systems

1. **Image space**: MediaPipe output, x/width and y/height in [0, 1], on the mirrored image (so it behaves like a mirror, and MediaPipe's handedness is correct).
2. **Isotropic space**: x multiplied by the aspect ratio, so distances and angles are real. All gesture metrics are then divided by **palm size** (wrist → middle-finger MCP), which makes thresholds independent of resolution and distance from the camera.
3. **Interface space**: a configurable **play area** (default the central 70 × 76 % of the image) is mapped to [0, 1]², so you never have to reach the image edges where tracking is weakest. The pad grid and strips live in this space.

---

## 3. Performance bottlenecks and mitigations

| Bottleneck | Typical cost | Mitigation |
|---|---|---|
| Camera pipeline (exposure, USB, driver) | 30-70 ms, out of our control | Request 60 fps + MJPG; DirectShow on Windows; good lighting (low light makes webcams drop to 15 fps and adds motion blur) |
| Stale buffered frames | +33-130 ms | Latest-frame capture thread; `CAP_PROP_BUFFERSIZE=1` |
| MediaPipe inference | 8-25 ms on a laptop CPU (2 hands) | Own thread (GIL released); downscale to 640 px before inference; palm detection only re-runs when a hand is lost (tracking mode) |
| Render loop | 2-5 ms/frame | Never on the MIDI path; camera image resized with OpenCV before conversion; converted once per new frame; frame cap at 60 fps |
| Python overhead per frame | < 1 ms | Vectorised NumPy smoothing/features; no per-landmark Python objects after parsing |
| MIDI send | < 0.1 ms | Sent directly from the engine thread; no queue hops |
| Audio latency in Ableton | 3-12 ms | ASIO driver, 128-256 sample buffer (Preferences > Audio) |
| Sequencer jitter | | Dedicated clock thread with absolute deadlines (no drift); not tied to camera fps |

**Latency budget** (measured from frame arrival, which is what we control):
inference ~10-20 ms + smoothing/gestures < 1 ms + MIDI < 0.1 ms ≈ **12-22 ms** frame-to-MIDI.
The debug overlay shows this live ("frame→hands"), and `tools/verify_install.py` reports median and p95.
Glass-to-sound adds the camera's own latency and Ableton's buffer; a 60 fps camera is the single biggest improvement you can buy.

---

## 4. Gesture recognition design

All gestures are geometric rules on smoothed, palm-normalised landmarks, each driven by a small state machine with hysteresis, minimum hold times and cooldowns. No model training is needed.

| Gesture | Detection rule | State machine / anti-false-trigger | Used for |
|---|---|---|---|
| **Index pointing** | index extended, middle/ring/pinky curled | none (continuous) | cursor, pad hover |
| **Pinch** | `dist(thumb tip, index tip) / palm size` < `pinch_on` (0.28); released above `pinch_off` (0.40) | IDLE → PINCHED → IDLE with hysteresis; refractory 60-80 ms after release; target pad taken from cursor history ~2 frames before onset | pad trigger, step toggle, grabbing strips/knobs |
| **Open palm** | all 5 fingers extended and fingertips spread | must hold 150-250 ms; cooldown 1 s | release all notes of that hand / stop sequencer |
| **Two-finger (V)** | index + middle extended, ring + pinky curled, tips apart | hold 400 ms, cooldown 1 s, disabled while pinching | next controller mode |
| **Vertical movement** | while a strip is grabbed (pinch inside a strip), y of the pinch point maps to 0-127 | value only changes while grabbed; dead-band of 1 CC step | touch strips (volume, filter, ...) |
| **Circular movement** | while a knob is grabbed, angle of the index tip around the grab point (or wrist roll), unwrapped across ±180° | accumulated delta angle → value, sensitivity configurable | virtual knobs |

Extra details:
* **Finger extension**: tip-to-wrist distance > 1.15 × PIP-to-wrist distance (rotation-invariant); the thumb uses distance to the pinky base.
* **Velocity** (Phase 6): closing speed of the pinch ratio over the ~3 frames before onset, mapped through a configurable curve to 1-127 (fixed velocity until then).
* **Two hands**: each hand has its own identity, filter and gesture state machines, so both can play simultaneously; Phase 6 adds roles (e.g. left hand on strips/knobs, right on pads).
* **Confidence**: hands below the handedness/presence thresholds are ignored; a short dropout (< 250 ms) keeps the hand's state, a longer one releases its notes.

---

## 5. MIDI design

* **Transport**: Mido messages over python-rtmidi (virtual port "AirPad" on macOS/Linux) or, on Windows, an output to a loopMIDI / Windows MIDI Services loopback port; backend auto-selected (rtmidi → pygame/PortMidi).
* **Port selection**: by configurable name substring (e.g. "AirPad", "loopMIDI"), never a hardcoded index; a device list is shown in the UI and logs.
* **Messages**: Note On / Note Off (true Note Off, velocity 0 fallback configurable), Control Change for strips and knobs, optional MIDI Clock out for the sequencer.
* **Channels**: per mode (e.g. drums on channel 10 equivalent, notes on 1, CCs on 1) all configurable.
* **Mapping** (`midi_mapping.py`, JSON):
  * Drum mode: pad → note, default the Ableton Drum Rack layout (C1 = 36 upward, bottom-left pad first, 4 × 4 blocks).
  * Note mode: root, scale (major, minor, dorian, pentatonic, chromatic …), layout (diatonic rows in 4ths / chromatic), octave shift.
  * Strips: CC numbers per strip (defaults: 7 volume, 10 pan, 91 reverb, 94 delay/FX, 74 cutoff, 1 modulation, 11 expression, 16 user).
* **Stuck-note safety**: every Note On is registered (hand, pad, channel, note). It is released when: the pinch opens, the hand leaves (timeout), the mode changes, an open palm is shown, the port reconnects, or the app exits (`finally`, `atexit`, Ctrl+C), followed by CC 123 (All Notes Off) on every used channel.
* **Ableton setup**: Preferences > Link, Tempo & MIDI > enable *Track* (and *Remote* for MIDI-mapping strips) on the AirPad / loopMIDI input; arm a track with a Drum Rack or instrument, monitor *In*.

---

## 5b. Ableton Session View control (added in Phase 4)

Controlling Session View is the primary use, so AirPad ships its own **Ableton control-surface script**
(`ableton/AirPad/`, plain Live API, no framework):

```
AirPad ──"AirPad" port, ch 16 notes──▶ AirPad script in Live ──▶ clip_slot.fire() / clip.stop() / scene.fire() / stop / move box
AirPad ◀──"AirPad Return" port────────  script: slot state + clip colour (note + 3 CCs per pad, polled every 100 ms, diffed)
                                         Live:  MIDI clock, Start/Stop, Song Position (Sync on)
```

* Clip launches go through Live's own **Global Launch Quantization**, so clips (and loops) start on the next bar
  exactly as with hardware controllers, and follow Live's tempo and follow actions.
* The script draws the red **session box** (`set_session_highlight`) and moves it on command; AirPad shows an 8×8 clip
  grid plus a scene-launch column, a track-stop row and stop-all (a 9×9 surface).
* Feedback is plain notes/CCs (no SysEx) so it passes through loopMIDI and both MIDI backends unchanged.
* Drum mode's bar-quantized loop launching uses the same return port: AirPad follows Live's MIDI clock (24 PPQN) and
  fires queued pads on the tick that starts a bar; without the clock it runs an internal drift-free clock.

## 6. Roadmap

| Phase | Deliverable | You verify on your machine |
|---|---|---|
| **1. Hand tracking** ✓ | Camera thread, MediaPipe tracker, smoothing, hand features, instrument-style view, self-check tool, tests | Both hands tracked smoothly; measured fps and latency numbers |
| **2. Pad grid** ✓ | 4 × 4 grid, cursor → pad mapping, pinch state machine, hover + hit feedback | Pinch triggers exactly one hit per pinch, on the intended pad |
| **3. MIDI** ✓ | MIDI engine, port selection, Note On/Off, stuck-note safety, loopMIDI setup | A Drum Rack in Ableton plays from pinches; no stuck notes on exit or hand loss |
| **4. Full controller** ✓ | 8 × 8 RGB grid, 8 touch strips (CC), Drum + Note modes, scales/octaves, two-finger mode switch, mapping JSON | Play a melody in a scale; strips move mapped Ableton parameters |
| **5. Step sequencer** | 8 × 8 step grid, clock thread, tempo, play/stop/clear, playhead | Program a beat that stays in time against Ableton's metronome |
| **6. Advanced interaction** | Two-hand roles, velocity, virtual knobs (circular), open-palm release, calibration routine | Dynamics and knobs feel controllable; calibration improves accuracy |
| **7. Optimisation & polish** | Latency profiling, adaptive thresholds, UI polish, settings panel, end-to-end checklist | A full performance session in Ableton |

Each phase ends with you running it on your machine (webcam + Ableton) before the next one starts.
