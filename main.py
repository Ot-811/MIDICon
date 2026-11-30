"""
AirPad: webcam-based virtual MIDI controller.

Phase 1: webcam capture, MediaPipe hand tracking (2 hands, 21 landmarks),
smoothing, hand features and a Pygame instrument view.
Phase 2: 4x4 RGB pad grid, fingertip-to-pad mapping, pinch triggering,
hit feedback (mouse clicks also play pads).
Phase 3: MIDI Note On/Off to Ableton via a loopMIDI (Windows) or virtual
(macOS/Linux) port, with stuck-note protection.
Phase 4: Session (Ableton clip launching), Drum, Note and Strips modes on an
8x8 grid, tempo sync to Ableton's MIDI clock, bar-quantized loop launching.

Run from this folder:
    python main.py                 # start
    python main.py --list-cameras  # find your webcam index
    python main.py --camera 1      # use another webcam
    python main.py --write-config  # create an editable config.json
    python main.py --list-midi     # show MIDI outputs and which one AirPad will use
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time

# Silence TensorFlow-Lite / absl start-up chatter from MediaPipe.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

from config import DEFAULT_CONFIG_PATH, load_config, write_default_config  # noqa: E402

log = logging.getLogger("airpad")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AirPad webcam MIDI controller")
    p.add_argument("--config", help="path to a JSON config file (default: config.json if present)")
    p.add_argument("--camera", type=int, help="webcam index (overrides config)")
    p.add_argument("--width", type=int, help="requested capture width")
    p.add_argument("--height", type=int, help="requested capture height")
    p.add_argument("--fps", type=int, help="requested capture fps")
    p.add_argument("--backend", help="camera backend: auto, dshow, msmf, any, ...")
    p.add_argument("--no-camera-preview", action="store_true", help="start with the webcam image hidden")
    p.add_argument("--list-cameras", action="store_true", help="list working camera indices and exit")
    p.add_argument("--list-midi", action="store_true", help="list MIDI output ports and exit")
    p.add_argument("--midi-port", help="MIDI output port name (or part of it) to use first")
    p.add_argument("--no-midi", action="store_true", help="run without MIDI output")
    p.add_argument("--write-config", action="store_true", help=f"write the default config to {DEFAULT_CONFIG_PATH.name} and exit")
    p.add_argument("--log-level", help="DEBUG, INFO, WARNING, ERROR")
    return p.parse_args(argv)


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s.%(msecs)03d %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def main(argv=None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level or "INFO")

    if args.write_config:
        if DEFAULT_CONFIG_PATH.exists():
            log.error("%s already exists; delete or rename it first", DEFAULT_CONFIG_PATH)
            return 1
        print(f"Wrote {write_default_config(DEFAULT_CONFIG_PATH)}")
        return 0

    try:
        cfg = load_config(args.config)
    except (ValueError, FileNotFoundError) as exc:
        log.error("Configuration error: %s", exc)
        return 1
    logging.getLogger().setLevel(getattr(logging, (args.log_level or cfg.log_level).upper(), logging.INFO))

    # CLI overrides
    if args.camera is not None:
        cfg.camera.index = args.camera
    if args.width:
        cfg.camera.width = args.width
    if args.height:
        cfg.camera.height = args.height
    if args.fps:
        cfg.camera.fps = args.fps
    if args.backend:
        cfg.camera.backend = args.backend
    if args.no_camera_preview:
        cfg.ui.show_camera = False

    if args.midi_port:
        cfg.midi.output_names = (args.midi_port, *cfg.midi.output_names)

    if args.list_midi:
        from midi import midi_devices

        backend = midi_devices.select_backend(cfg.midi.backend)
        names = midi_devices.list_outputs()
        print(f"MIDI backend: {backend}")
        print("\n".join(f"  {n}" for n in names) if names else "  (no MIDI outputs found)")
        match = midi_devices.find_output(cfg.midi.output_names, names)
        print(f"AirPad would use: {match or 'none (create a loopMIDI port named AirPad)'}")
        midi_devices.shutdown(backend)
        return 0

    from vision.camera import Camera, list_cameras

    if args.list_cameras:
        cams = list_cameras(backend=cfg.camera.backend)
        if not cams:
            print("No working cameras found.")
            return 1
        for idx, w, h in cams:
            print(f"camera {idx}: {w}x{h} (default format)")
        return 0

    # Heavy imports after argument handling so --help/--list-cameras stay fast.
    import pygame

    from controller.controller_modes import Controller
    from engine import Engine
    from interface.renderer import Renderer
    from midi import session_protocol
    from midi.clock import Transport
    from midi.midi_engine import MidiEngine, NullMidi
    from vision.gesture_recognition import GestureRecognizer
    from vision.hand_tracker import HandTracker, ensure_model
    from vision.landmark_processor import LandmarkProcessor

    try:
        model = ensure_model(cfg.resolve_path(cfg.tracking.model_path), cfg.tracking.model_url)
        tracker = HandTracker(cfg.tracking, model)
    except Exception as exc:
        log.error("Could not start hand tracking: %s", exc)
        return 1

    # Ableton's return port carries both its MIDI clock and the session
    # feedback from the AirPad control-surface script.
    transport = Transport(cfg.clock)
    session = session_protocol.SessionState()

    def on_midi_input(msg, now):
        if not session.handle_midi(msg, now):
            transport.handle_midi(msg, now)

    midi = None
    if not args.no_midi:
        try:
            midi = MidiEngine(cfg.midi, input_names=cfg.clock.input_names, on_input=on_midi_input).start()
        except Exception as exc:  # e.g. bad backend name: run without MIDI rather than not at all
            log.error("MIDI disabled: %s", exc)
            midi = None

    try:
        controller = Controller(cfg, midi or NullMidi(), transport, session)
    except ValueError as exc:
        log.error("Controller configuration error: %s", exc)
        tracker.close()
        if midi:
            midi.stop()
        return 1

    camera = Camera(cfg.camera)
    processor = LandmarkProcessor(cfg.tracking, cfg.smoothing, cfg.interaction)
    gestures = GestureRecognizer(cfg.interaction)
    engine = Engine(camera, tracker, processor, gestures, controller)

    # Only the subsystems we need: skipping audio avoids driver delays and
    # keeps the audio device free for Ableton.
    pygame.display.init()
    pygame.font.init()
    exit_code = 0
    mode_keys = {pygame.K_1: "session", pygame.K_2: "drum", pygame.K_3: "note", pygame.K_4: "strips"}
    arrows = {pygame.K_LEFT: (-1, 0), pygame.K_RIGHT: (1, 0), pygame.K_UP: (0, -1), pygame.K_DOWN: (0, 1)}
    try:
        renderer = Renderer(cfg.ui, cfg.interaction, cfg.controller)
        transport.start()
        camera.start()
        engine.start()
        clock = pygame.time.Clock()
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    k, shift = event.key, bool(event.mod & pygame.KMOD_SHIFT)
                    mode = controller.mode.name
                    if k in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif k == pygame.K_TAB:
                        controller.next_mode()
                    elif k in mode_keys:
                        controller.set_mode(mode_keys[k])
                    elif k in arrows:
                        controller.arrow(*arrows[k], page=shift)
                    elif k == pygame.K_SPACE:
                        controller.session_command(session_protocol.PLAY_TOGGLE)
                    elif k == pygame.K_s and mode == "note":
                        controller.modes["note"].change(next_scale=True)
                    elif k == pygame.K_k and mode == "note":
                        controller.modes["note"].change(toggle_layout=True)
                    elif k == pygame.K_b and mode == "drum":
                        log.info("Drum launch quantize: %s", controller.modes["drum"].cycle_quantize())
                    elif k == pygame.K_t and mode == "drum":
                        log.info("Drum latch: %s", controller.modes["drum"].toggle_latch())
                    elif k in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                        transport.set_bpm(transport.internal_bpm + (10 if shift else 1))
                    elif k in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        transport.set_bpm(transport.internal_bpm - (10 if shift else 1))
                    elif k == pygame.K_c:
                        renderer.view.show_camera = not renderer.view.show_camera
                    elif k == pygame.K_l:
                        renderer.view.show_landmarks = not renderer.view.show_landmarks
                    elif k == pygame.K_d:
                        renderer.view.show_debug = not renderer.view.show_debug
                    elif k == pygame.K_f:
                        renderer.toggle_fullscreen()
                    elif k == pygame.K_m and midi:
                        log.info("MIDI output: %s", midi.next_port() or "none available")
                    elif k == pygame.K_p:
                        controller.panic()
                        log.info("Panic: all notes off")
                    elif k == pygame.K_h:
                        # The engine reads this flag on every frame; the
                        # per-hand vote settles on the new label within ~5 frames.
                        cfg.tracking.swap_handedness = not cfg.tracking.swap_handedness
                        log.info("Handedness swap %s (set tracking.swap_handedness in config.json to keep it)",
                                 "on" if cfg.tracking.swap_handedness else "off")
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    pos = renderer.surface_at_pixel(event.pos)
                    if pos is not None:
                        controller.hover("mouse", pos)
                        controller.press("mouse", pos)
                elif event.type == pygame.MOUSEMOTION and event.buttons[0]:
                    pos = renderer.surface_at_pixel(event.pos)
                    if pos is not None:
                        controller.drag("mouse", pos)
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    controller.release("mouse")
            midi_status = midi.status_text() if midi else ("off", "MIDI OFF")
            renderer.draw(engine.snapshot(), controller.view(), midi_status)
            clock.tick(cfg.ui.max_fps)
            renderer.render_fps = clock.get_fps()
    except KeyboardInterrupt:
        log.info("Interrupted")
    except Exception:
        log.exception("Fatal error")
        exit_code = 1
    finally:
        # Order matters: stop new input (engine, clock), silence every note,
        # close MIDI, then the camera, the model and the window.
        t0 = time.perf_counter()
        engine.stop()  # also ends any pinch still held
        transport.stop()
        controller.panic()  # Note Off for held/latched pads + All Notes Off
        if midi:
            midi.stop()
        camera.stop()
        tracker.close()
        pygame.quit()
        log.info("Shut down cleanly in %.0f ms", (time.perf_counter() - t0) * 1000)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
