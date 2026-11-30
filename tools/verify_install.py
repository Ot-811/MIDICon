"""
Phase 1 installation check. Run from the project folder:

    python tools/verify_install.py            # full check incl. webcam
    python tools/verify_install.py --no-camera

Prints PASS/FAIL per step and measures real camera fps and inference time on
your machine, so we know the latency budget before building on top of it.
"""

from __future__ import annotations

import argparse
import importlib
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RESULTS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{'  - ' + detail if detail else ''}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-camera", action="store_true")
    ap.add_argument("--camera", type=int)
    ap.add_argument("--seconds", type=float, default=5.0)
    args = ap.parse_args()

    print(f"Python {sys.version.split()[0]} on {platform.system()} {platform.release()} ({platform.machine()})")
    check("Python >= 3.11", sys.version_info >= (3, 11), sys.version.split()[0])

    for mod, attr in (("numpy", "__version__"), ("cv2", "__version__"), ("mediapipe", "__version__"), ("pygame", "version.ver")):
        try:
            m = importlib.import_module(mod)
            v = m
            for part in attr.split("."):
                v = getattr(v, part)
            check(f"import {mod}", True, str(v))
        except Exception as exc:  # noqa: BLE001
            check(f"import {mod}", False, repr(exc))

    if not all(ok for _, ok, _ in RESULTS):
        print("\nFix the failed imports first (see README > Installation).")
        return 1

    import numpy as np

    from config import load_config
    from vision.camera import Camera
    from vision.hand_tracker import HandTracker, ensure_model
    from vision.landmark_processor import LandmarkProcessor

    cfg = load_config()
    if args.camera is not None:
        cfg.camera.index = args.camera
    try:
        model = ensure_model(cfg.resolve_path(cfg.tracking.model_path), cfg.tracking.model_url)
        check("hand model present", True, str(model))
        tracker = HandTracker(cfg.tracking, model)
        check("MediaPipe HandLandmarker created", True)
    except Exception as exc:  # noqa: BLE001
        check("MediaPipe HandLandmarker created", False, str(exc))
        return 1

    from vision.camera import Frame

    blank = Frame(np.zeros((720, 1280, 3), np.uint8), time.perf_counter(), 1)
    res = tracker.process(blank)
    check("inference on blank frame", len(res.hands) == 0, f"{res.inference_ms:.1f} ms, 0 hands expected")

    if args.no_camera:
        tracker.close()
        return 0

    cam = Camera(cfg.camera).start()
    first = cam.wait_for_frame(0, timeout=15.0)
    if not check("camera opened", first is not None, f"index {cfg.camera.index}, backend {cfg.camera.backend}"):
        cam.stop()
        tracker.close()
        print("Try: python main.py --list-cameras, then --camera N or --backend msmf")
        return 1
    check("camera resolution", True, f"{first.width}x{first.height}")

    print(f"\nHold one or both hands in front of the camera for {args.seconds:.0f} s...")
    proc = LandmarkProcessor(cfg.tracking, cfg.smoothing, cfg.interaction)
    last, n, infer, pipe, hand_frames, max_hands = first.index - 1, 0, [], [], 0, 0
    t_end = time.perf_counter() + args.seconds
    while time.perf_counter() < t_end:
        f = cam.wait_for_frame(last, timeout=1.0)
        if f is None:
            continue
        last = f.index
        r = tracker.process(f)
        hands = proc.update(r)
        pipe.append((time.perf_counter() - f.timestamp) * 1000)
        infer.append(r.inference_ms)
        n += 1
        hand_frames += bool(hands)
        max_hands = max(max_hands, len(hands))
    cam_fps = cam.measured_fps
    cam.stop()
    tracker.close()

    check("camera fps", cam_fps >= 20, f"{cam_fps:.1f} fps (30+ recommended, 60 ideal)")
    if n:
        p50, p95 = np.percentile(infer, 50), np.percentile(infer, 95)
        check("inference time", p95 < 40, f"median {p50:.1f} ms, p95 {p95:.1f} ms")
        q50, q95 = np.percentile(pipe, 50), np.percentile(pipe, 95)
        check("frame-to-hands latency", q95 < 50, f"median {q50:.1f} ms, p95 {q95:.1f} ms")
        check("tracking rate", n / args.seconds >= 20, f"{n / args.seconds:.1f} processed fps")
        check("hands detected", hand_frames > 0, f"in {hand_frames}/{n} frames, up to {max_hands} at once")

    failed = [name for name, ok, _ in RESULTS if not ok]
    print("\nAll checks passed." if not failed else f"\n{len(failed)} check(s) failed: {', '.join(failed)}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
