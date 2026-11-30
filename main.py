"""
AirPad: webcam-based virtual MIDI controller.

Phase 1: webcam capture, MediaPipe hand tracking (2 hands, 21 landmarks),
smoothing, hand features and a Pygame instrument view.
Phase 2: 4x4 RGB pad grid, fingertip-to-pad mapping, pinch triggering,
hit feedback (mouse clicks also play pads).

Run from this folder:
    python main.py                 # start
    python main.py --list-cameras  # find your webcam index
    python main.py --camera 1      # use another webcam
    python main.py --write-config  # create an editable config.json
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

    from controller.pad_grid import PadGrid
    from engine import Engine
    from interface.renderer import Renderer
    from vision.gesture_recognition import GestureRecognizer
    from vision.hand_tracker import HandTracker, ensure_model
    from vision.landmark_processor import LandmarkProcessor

    try:
        model = ensure_model(cfg.resolve_path(cfg.tracking.model_path), cfg.tracking.model_url)
        tracker = HandTracker(cfg.tracking, model)
    except Exception as exc:
        log.error("Could not start hand tracking: %s", exc)
        return 1

    try:
        grid = PadGrid(cfg.controller)
    except ValueError as exc:
        log.error("Controller configuration error: %s", exc)
        tracker.close()
        return 1
    camera = Camera(cfg.camera)
    processor = LandmarkProcessor(cfg.tracking, cfg.smoothing, cfg.interaction)
    gestures = GestureRecognizer(cfg.interaction)
    engine = Engine(camera, tracker, processor, gestures, grid, cfg.interaction)
    engine.pad_listeners.append(lambda ev: log.debug("pad %s %d note %d owner %s vel %d", ev.kind, ev.pad, ev.note, ev.owner, ev.velocity))

    # Only the subsystems we need: skipping audio avoids driver delays and
    # keeps the audio device free for Ableton.
    pygame.display.init()
    pygame.font.init()
    exit_code = 0
    try:
        renderer = Renderer(cfg.ui, cfg.interaction, cfg.controller)
        camera.start()
        engine.start()
        clock = pygame.time.Clock()
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_ESCAPE, pygame.K_q):
                        running = False
                    elif event.key == pygame.K_c:
                        renderer.view.show_camera = not renderer.view.show_camera
                    elif event.key == pygame.K_l:
                        renderer.view.show_landmarks = not renderer.view.show_landmarks
                    elif event.key == pygame.K_d:
                        renderer.view.show_debug = not renderer.view.show_debug
                    elif event.key == pygame.K_f:
                        renderer.toggle_fullscreen()
                    elif event.key == pygame.K_h:
                        # The engine reads this flag on every frame; the
                        # per-hand vote settles on the new label within ~5 frames.
                        cfg.tracking.swap_handedness = not cfg.tracking.swap_handedness
                        log.info("Handedness swap %s (set tracking.swap_handedness in config.json to keep it)",
                                 "on" if cfg.tracking.swap_handedness else "off")
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    idx = renderer.pad_at_pixel(event.pos)
                    if idx is not None:
                        engine.mouse_press(idx)
                elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                    engine.mouse_release()
            renderer.draw(engine.snapshot(), engine.pad_views())
            clock.tick(cfg.ui.max_fps)
            renderer.render_fps = clock.get_fps()
    except KeyboardInterrupt:
        log.info("Interrupted")
    except Exception:
        log.exception("Fatal error")
        exit_code = 1
    finally:
        # Order matters: stop the consumer first, then the producer, then
        # release the model. (From Phase 3: all MIDI notes off before exit.)
        t0 = time.perf_counter()
        engine.stop()
        engine.release_everything()  # every held pad gets its "off" (MIDI notes off from Phase 3)
        camera.stop()
        tracker.close()
        pygame.quit()
        log.info("Shut down cleanly in %.0f ms", (time.perf_counter() - t0) * 1000)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
