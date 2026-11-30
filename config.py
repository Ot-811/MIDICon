"""
AirPad configuration.

Every tunable parameter lives here as a typed dataclass with a sensible default.
Users override any subset of values with a JSON file (default: ``config.json``
next to ``main.py``) without touching code, e.g.::

    {
      "camera": {"index": 1, "width": 1920, "height": 1080},
      "smoothing": {"beta": 15.0}
    }

Nothing device-specific (camera resolution, camera index, MIDI port names) is
hardcoded anywhere else in the codebase: modules receive their config section.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

APP_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = APP_DIR / "config.json"


@dataclass
class CameraConfig:
    index: int = 0
    # "auto" picks the best backend for the OS (DirectShow on Windows,
    # AVFoundation on macOS, V4L2 on Linux). Others: dshow, msmf, v4l2,
    # avfoundation, any.
    backend: str = "auto"
    # Requested capture format. The driver may pick something else; the actual
    # values are read back and shown in the UI. Nothing relies on these numbers.
    width: int = 1280
    height: int = 720
    fps: int = 60
    # MJPG lets most USB webcams deliver 720p at 60 fps. Use "" to keep the
    # driver default.
    fourcc: str = "MJPG"
    # Mirror the image so the screen behaves like a mirror (and so MediaPipe's
    # handedness labels are correct; it assumes a mirrored selfie image).
    mirror: bool = True
    reconnect_interval_s: float = 2.0
    # Consecutive failed reads before the camera is considered lost.
    max_failed_reads: int = 30


@dataclass
class TrackingConfig:
    model_path: str = "models/hand_landmarker.task"
    model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/latest/hand_landmarker.task"
    )
    num_hands: int = 2
    min_detection_confidence: float = 0.6
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    # Hands whose handedness score is below this are ignored.
    min_handedness_score: float = 0.5
    # MediaPipe's Left/Right label comes out reversed on mirrored webcam input
    # (confirmed on Windows). True swaps it so your right hand reads "Right".
    # Press H in the app to flip it live if your setup differs.
    swap_handedness: bool = True
    # Frames wider than this are downscaled before inference (0 = never).
    # The model works at 192-224 px internally, so this only saves copy time.
    inference_width: int = 640
    # Keep a hand's filter state through short dropouts (seconds).
    hand_lost_timeout_s: float = 0.25
    # Max wrist movement (normalized units) to treat a detection as the same
    # hand as in the previous frame.
    max_match_distance: float = 0.25


@dataclass
class SmoothingConfig:
    # "one_euro" (recommended: low jitter at rest, low lag when moving),
    # "ema" or "none".
    method: str = "one_euro"
    # One Euro filter: lower min_cutoff = less jitter at rest; higher beta =
    # less lag during fast movement.
    min_cutoff: float = 1.2
    beta: float = 12.0
    d_cutoff: float = 1.0
    # EMA weight of the newest sample (only for method "ema").
    ema_alpha: float = 0.5


@dataclass
class InteractionConfig:
    # Part of the camera image (normalized x0, y0, x1, y1) mapped to the full
    # controller surface, so you never have to reach the image edges where
    # tracking is weakest.
    region: tuple[float, float, float, float] = (0.15, 0.12, 0.85, 0.88)
    # Pinch = thumb-tip/index-tip distance divided by palm size. Hysteresis:
    # the pinch closes below `pinch_on` and opens above `pinch_off`.
    pinch_on: float = 0.28
    pinch_off: float = 0.40
    # After a pinch opens, ignore new pinches for this long (debounce).
    pinch_refractory_s: float = 0.08
    # A pinch hits the pad the cursor was on this long *before* the pinch
    # closed, because closing the pinch drags the index tip toward the thumb.
    pinch_lookback_s: float = 0.06
    # A newly appeared hand must be tracked this many frames, and must have
    # been seen with an open pinch, before it can trigger (no false hits when a
    # hand enters the frame already pinched).
    min_hand_age_frames: int = 3
    # Hover stickiness: the cursor must leave the current pad by this fraction
    # of a pad's size before the neighbouring pad takes over.
    hover_margin: float = 0.12
    # A pinch survives tracking dropouts shorter than this (seconds); longer
    # ones release it, so a note can never get stuck.
    lost_grace_s: float = 0.12
    # Two-finger "V" (index + middle up) held this long switches mode;
    # then no further switch for the cooldown.
    mode_switch_hold_s: float = 0.4
    mode_switch_cooldown_s: float = 1.2


@dataclass
class ControllerConfig:
    rows: int = 8
    cols: int = 8
    # Mode at start-up: "drum", "note" or "strips".
    start_mode: str = "session"
    default_velocity: int = 100
    hit_flash_s: float = 0.25


@dataclass
class DrumConfig:
    channel: int = 1  # 1-16
    # "quadrants": four 4x4 blocks like Push/APC (bottom-left block = the 16
    # pads Ableton's Drum Rack shows first, C1-D#2); "linear": rows of 8 from
    # the bottom-left; "custom": use `notes`.
    layout: str = "quadrants"
    base_note: int = 36
    notes: tuple[int, ...] = ()  # custom: rows*cols notes, row by row from the TOP-left
    # Launch quantization: "off", "1/16", "1/8", "1/4", "1/2" or "bar".
    # With "bar", a pinched pad starts on the next bar line (for loops).
    launch_quantize: str = "bar"
    # Latch: a pinch starts the pad and it keeps playing after you let go;
    # pinch it again to stop it (also on the next bar when quantized).
    # Off: the pad plays only while pinched (classic drum hits).
    latch: bool = True


@dataclass
class NoteConfig:
    channel: int = 2  # 1-16
    root: int = 0  # 0 = C, 1 = C#, ... 11 = B
    scale: str = "minor"
    octave: int = 2  # bottom-left pad = root in this octave (Ableton naming, C3 = 60)
    # "in_key": only scale notes, each row a 4th up (like Push/APC);
    # "chromatic": all 12 notes, each row 5 semitones up, out-of-key pads dimmed.
    layout: str = "in_key"


@dataclass
class StripsConfig:
    channel: int = 1  # 1-16
    names: tuple[str, ...] = ("Volume", "Pan", "Reverb", "Delay", "Filter", "Mod", "Expr", "User")
    ccs: tuple[int, ...] = (7, 10, 91, 92, 74, 1, 11, 16)
    initial: tuple[int, ...] = (100, 64, 0, 0, 127, 0, 127, 0)
    # "absolute": the value jumps to where you grab (like a touch strip);
    # "relative": it moves from its current value by how far you move.
    mode: str = "absolute"
    relative_sensitivity: float = 1.0


@dataclass
class ClockConfig:
    # "auto": follow Ableton's MIDI clock when it arrives, otherwise run the
    # internal clock at `bpm`. "external" / "internal" force one source.
    source: str = "auto"
    bpm: float = 120.0
    beats_per_bar: int = 4
    # Port Ableton sends to: its MIDI clock (Settings > MIDI: Out "AirPad
    # Return" > Sync on) and the AirPad control surface's session feedback.
    input_names: tuple[str, ...] = ("AirPad Return", "AirPad Sync")
    # External clock counts as lost after this long without a tick.
    external_timeout_s: float = 0.5


@dataclass
class MidiConfig:
    # "auto": python-rtmidi if installed, otherwise PortMidi via pygame.midi
    # (no extra install; the default on Windows + Python 3.13).
    backend: str = "auto"
    # Output port to use: the first available port whose name contains one of
    # these (case-insensitive). On Windows create a loopMIDI port named
    # "AirPad"; Windows MIDI Services loopback ports also match.
    output_names: tuple[str, ...] = ("AirPad", "loopMIDI", "Loopback")
    # macOS/Linux with python-rtmidi: create a virtual port with this name
    # when no matching port exists (Ableton then sees "AirPad" directly).
    virtual_port_name: str = "AirPad"
    use_virtual_port: bool = True
    # "note_off" sends real Note Off messages; "velocity_zero" sends Note On
    # with velocity 0 (some devices prefer it).
    note_off_mode: str = "note_off"
    reconnect_interval_s: float = 2.0


@dataclass
class UIConfig:
    window_width: int = 1280
    window_height: int = 760
    fullscreen: bool = False
    max_fps: int = 60
    show_camera: bool = True
    show_landmarks: bool = True
    show_debug: bool = True
    # 0-255; dims the webcam image so the pads overlaid on it stay readable.
    camera_brightness: int = 130
    # How much of the camera image around the play area is shown (normalized
    # units). Smaller = bigger pads and camera; 0 = only the play area.
    view_margin: float = 0.06


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    interaction: InteractionConfig = field(default_factory=InteractionConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    drum: DrumConfig = field(default_factory=DrumConfig)
    note: NoteConfig = field(default_factory=NoteConfig)
    strips: StripsConfig = field(default_factory=StripsConfig)
    clock: ClockConfig = field(default_factory=ClockConfig)
    midi: MidiConfig = field(default_factory=MidiConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    log_level: str = "INFO"

    def resolve_path(self, p: str) -> Path:
        """Resolve a config path relative to the application directory."""
        path = Path(p)
        return path if path.is_absolute() else APP_DIR / path

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _apply_overrides(target: Any, overrides: dict[str, Any], prefix: str = "") -> None:
    """Recursively copy JSON values onto a dataclass, with type coercion."""
    known = {f.name: f for f in fields(target)}
    for key, value in overrides.items():
        name = f"{prefix}{key}"
        if key not in known:
            log.warning("Unknown config key ignored: %s", name)
            continue
        current = getattr(target, key)
        if is_dataclass(current):
            if not isinstance(value, dict):
                raise ValueError(f"Config section '{name}' must be an object")
            _apply_overrides(current, value, prefix=f"{name}.")
        elif isinstance(current, tuple):
            if not isinstance(value, (list, tuple)):
                raise ValueError(f"Config '{name}' must be a list")
            if not current:  # variable-length list (e.g. note maps): ints
                setattr(target, key, tuple(int(v) for v in value))
            elif isinstance(current[0], str):  # variable-length list of names
                setattr(target, key, tuple(str(v) for v in value))
            elif len(value) != len(current):
                raise ValueError(f"Config '{name}' must be a list of {len(current)} values")
            else:
                setattr(target, key, tuple(type(c)(v) for c, v in zip(current, value)))
        elif isinstance(current, bool):
            setattr(target, key, bool(value))
        elif isinstance(current, (int, float, str)):
            setattr(target, key, type(current)(value))
        else:
            setattr(target, key, value)


def load_config(path: Path | str | None = None) -> AppConfig:
    """Load defaults, then apply overrides from a JSON file if it exists."""
    cfg = AppConfig()
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if cfg_path.exists():
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON in {cfg_path}: {exc}") from exc
        _apply_overrides(cfg, data)
        log.info("Loaded configuration overrides from %s", cfg_path)
    elif path:
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    return cfg


def write_default_config(path: Path | str) -> Path:
    """Write the full default configuration as an editable JSON template."""
    out = Path(path)
    out.write_text(json.dumps(AppConfig().to_dict(), indent=2), encoding="utf-8")
    return out
