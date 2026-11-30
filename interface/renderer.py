"""
Pygame renderer.

Draws one `EngineSnapshot` (plus live pad states) per display frame. It never
blocks the engine: it reads the latest snapshot, converts the camera frame only
when a new one has arrived (resized with OpenCV first, which is far cheaper
than scaling a full-resolution Pygame surface), and draws vector graphics.

Layout:
    ┌ top bar: logo · camera / hands / MIDI status · mode ─────────────────────┐
    │ stage: webcam (cropped around the play     │ side: hand cards · event   │
    │ area) with the RGB pads overlaid exactly   │ log · performance stats    │
    │ on the play area, skeletons + cursors      │                            │
    └ bottom bar: keyboard shortcuts ──────────────────────────────────────────┘
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pygame

from controller.pad_grid import PadView, note_name
from engine import EngineSnapshot
from interface import components as ui
from interface import theme
from utils.geometry import fit_rect
from vision.gesture_recognition import classify_pose
from vision.landmark_processor import FINGERS, FINGERTIPS, HAND_CONNECTIONS, INDEX_TIP, THUMB_TIP, Hand

@dataclass
class ViewState:
    show_camera: bool = True
    show_landmarks: bool = True
    show_debug: bool = True


def _scale(color, k: float) -> tuple[int, int, int]:
    return tuple(max(0, min(255, int(c * k))) for c in color)


def _mix(a, b, k: float) -> tuple[int, int, int]:
    return tuple(int(x + (y - x) * k) for x, y in zip(a, b))


class Renderer:
    def __init__(self, ui_cfg, interaction_cfg, controller_cfg):
        self.cfg = ui_cfg
        self.icfg = interaction_cfg
        self.ccfg = controller_cfg
        flags = pygame.FULLSCREEN if ui_cfg.fullscreen else pygame.RESIZABLE
        self.screen = pygame.display.set_mode((ui_cfg.window_width, ui_cfg.window_height), flags)
        pygame.display.set_caption("AirPad · webcam MIDI controller")
        self.fonts = theme.Fonts()
        self.view = ViewState(ui_cfg.show_camera, ui_cfg.show_landmarks, ui_cfg.show_debug)
        self._cam_surface: pygame.Surface | None = None
        self._cam_key: tuple | None = None
        self._cam_buf: np.ndarray | None = None
        self.grid_rect = pygame.Rect(0, 0, 0, 0)
        self.render_fps = 0.0

    # -- public --------------------------------------------------------------
    def toggle_fullscreen(self) -> None:
        pygame.display.toggle_fullscreen()

    def pad_at_pixel(self, pos) -> int | None:
        """Pad index under a mouse position (for the mouse fallback)."""
        g = self.grid_rect
        if g.w <= 0 or not g.collidepoint(pos):
            return None
        rows, cols = self.ccfg.rows, self.ccfg.cols
        col = min(int((pos[0] - g.x) / g.w * cols), cols - 1)
        row = min(int((pos[1] - g.y) / g.h * rows), rows - 1)
        return row * cols + col

    def draw(self, snap: EngineSnapshot, pads: tuple[PadView, ...], midi_status: tuple[str, str] = ("off", "MIDI OFF")) -> None:
        s = self.screen
        s.fill(theme.BG)
        W, H = s.get_size()
        side_w = theme.SIDE_W + 20 if W >= 900 else 0
        stage = pygame.Rect(
            theme.PAD,
            theme.TOP_BAR_H + theme.PAD // 2,
            W - side_w - theme.PAD * (3 if side_w else 2),
            H - theme.TOP_BAR_H - theme.BOTTOM_BAR_H - theme.PAD,
        )
        self._draw_top_bar(snap, W, midi_status)
        self._draw_grid(snap, pads, stage)
        if side_w:
            self._draw_side(snap, pygame.Rect(stage.right + theme.PAD, stage.y, side_w, stage.h))
        self._draw_bottom_bar(W, H)
        pygame.display.flip()

    # -- top / bottom ----------------------------------------------------------
    def _draw_top_bar(self, snap: EngineSnapshot, W: int, midi_status: tuple[str, str]) -> None:
        f = self.fonts
        ui.text(self.screen, f.title, "AIRPAD", (theme.PAD, theme.TOP_BAR_H // 2), theme.ACCENT, anchor="midleft")
        x = theme.PAD + 100
        status_color = {"live": theme.OK, "connecting": theme.WARN, "reconnecting": theme.WARN}.get(snap.camera_status, theme.ERROR)
        r = ui.pill(self.screen, f.label, f"CAMERA {snap.camera_status.upper()}", (x, 12), status_color)
        n = len(snap.hands)
        r = ui.pill(self.screen, f.label, f"{n} HAND{'S' if n != 1 else ''}", (r.right + 8, 12), theme.OK if n else theme.TEXT_FAINT)
        state, label = midi_status
        mcol = {"ok": theme.OK, "warn": theme.WARN, "error": theme.ERROR}.get(state, theme.TEXT_FAINT)
        ui.pill(self.screen, f.label, label.upper()[:40], (r.right + 8, 12), mcol)
        mode = f"MODE  PADS {self.ccfg.rows}×{self.ccfg.cols}"
        ui.text(self.screen, f.label, mode, (W - theme.PAD, theme.TOP_BAR_H // 2), theme.TEXT_DIM, anchor="midright")

    def _draw_bottom_bar(self, W: int, H: int) -> None:
        hints = "Pinch to hit · C camera  L landmarks  D stats  H swap L/R  M next MIDI port  P panic  F fullscreen  Q quit · mouse plays pads"
        ui.text(self.screen, self.fonts.label, hints, (theme.PAD, H - theme.BOTTOM_BAR_H // 2), theme.TEXT_FAINT, anchor="midleft")

    # -- stage: camera + pad overlay ------------------------------------------------
    def _view_crop(self) -> tuple[float, float, float, float]:
        """Part of the camera image shown on stage: the play area plus a margin."""
        x0, y0, x1, y1 = self.icfg.region
        m = self.cfg.view_margin
        return max(0.0, x0 - m), max(0.0, y0 - m), min(1.0, x1 + m), min(1.0, y1 + m)

    def _draw_grid(self, snap: EngineSnapshot, pads: tuple[PadView, ...], stage: pygame.Rect) -> None:
        s = self.screen
        pygame.draw.rect(s, theme.STAGE, stage, border_radius=theme.RADIUS)
        frame = snap.frame
        fw, fh = (frame.width, frame.height) if frame else (1280, 720)
        cx0, cy0, cx1, cy1 = self._view_crop()
        vw, vh = (cx1 - cx0) * fw, (cy1 - cy0) * fh
        inner = stage.inflate(-12, -12)
        ix, iy, iw, ih = fit_rect(int(vw), int(vh), inner.w, inner.h)
        view = pygame.Rect(inner.x + ix, inner.y + iy, iw, ih)

        def to_px(nx, ny):
            return (view.x + (nx - cx0) / (cx1 - cx0) * view.w, view.y + (ny - cy0) / (cy1 - cy0) * view.h)

        # 1. Camera image (cropped to the view), full size behind the pads.
        if frame is not None and self.view.show_camera:
            s.blit(self._camera_surface(frame, (cx0, cy0, cx1, cy1), view.w, view.h), view)
        elif frame is None:
            msg = "Waiting for camera…" if snap.camera_status in ("starting", "connecting") else "Camera unavailable, retrying…"
            ui.text(s, self.fonts.big, msg, (view.centerx, view.y + 30), theme.TEXT_DIM, anchor="midtop")

        # 2. Pad grid exactly over the play area, so a pad sits where your hand is.
        x0, y0, x1, y1 = self.icfg.region
        gx0, gy0 = to_px(x0, y0)
        gx1, gy1 = to_px(x1, y1)
        grid = pygame.Rect(int(gx0), int(gy0), int(gx1 - gx0), int(gy1 - gy0))
        self.grid_rect = grid
        self._draw_pads(pads, grid, overlay=self.view.show_camera and frame is not None)

        # 3. Hands on top.
        prev_clip = s.get_clip()
        s.set_clip(view)
        if self.view.show_landmarks:
            for hand in snap.hands:
                self._draw_skeleton(hand, to_px, snap.pinched)
        for hand in snap.hands:
            c = theme.HAND_COLORS.get(hand.handedness, theme.HAND_COLORS["Unknown"])
            pos = (grid.x + hand.cursor[0] * grid.w, grid.y + hand.cursor[1] * grid.h)
            if hand.id in snap.pinched:
                ui.glow_circle(s, pos, 11, theme.ACCENT)
            else:
                pygame.draw.circle(s, c, pos, 14, 3)
                pygame.draw.circle(s, c, pos, 4)
        s.set_clip(prev_clip)

    def _draw_pads(self, pads: tuple[PadView, ...], grid: pygame.Rect, overlay: bool) -> None:
        s = self.screen
        rows, cols = self.ccfg.rows, self.ccfg.cols
        cw, ch = grid.w / cols, grid.h / rows
        gap = max(4, int(min(cw, ch) * 0.07))
        flash = max(self.ccfg.hit_flash_s, 1e-3)
        layer = pygame.Surface(grid.size, pygame.SRCALPHA)
        for p in pads:
            rect = pygame.Rect(int(p.col * cw + gap / 2), int(p.row * ch + gap / 2), int(cw - gap), int(ch - gap))
            k_flash = max(0.0, 1.0 - p.hit_age / flash)
            if p.held:
                body, alpha = p.color, 235
            elif p.hovered:
                body, alpha = _scale(p.color, 0.8), 150
            else:
                body, alpha = _scale(p.color, 0.45 if overlay else 0.2), 70 if overlay else 255
            body = _mix(body, (255, 255, 255), 0.55 * k_flash)
            alpha = int(alpha + (255 - alpha) * k_flash)
            pygame.draw.rect(layer, (*body, alpha), rect, border_radius=10)
            edge_a = 255 if p.hovered else (110 if overlay else 0)
            if edge_a:
                pygame.draw.rect(layer, (*(_mix(p.color, (255, 255, 255), 0.6) if p.hovered else p.color), edge_a), rect,
                                 width=2, border_radius=10)
        s.blit(layer, grid.topleft)
        for p in pads:
            rect = pygame.Rect(int(grid.x + p.col * cw + gap / 2), int(grid.y + p.row * ch + gap / 2), int(cw - gap), int(ch - gap))
            k_flash = max(0.0, 1.0 - p.hit_age / flash)
            bright = p.held or k_flash > 0.3
            label_col = theme.BG if bright else (theme.TEXT if overlay else _scale(p.color, 0.75))
            ui.text(s, self.fonts.label, f"{note_name(p.note)}  {p.note}", (rect.x + 9, rect.bottom - 7), label_col, anchor="bottomleft")
            if self.view.show_debug and p.hits:
                ui.text(s, self.fonts.mono, str(p.hits), (rect.right - 8, rect.y + 5), label_col, anchor="topright")

    # -- side panel --------------------------------------------------------------
    def _draw_side(self, snap: EngineSnapshot, rect: pygame.Rect) -> None:
        y = rect.y
        # Hand cards
        hands: dict[str, Hand] = {}
        for h in snap.hands:  # two hands with the same label still get a card each
            side = h.handedness if h.handedness in ("Left", "Right") and h.handedness not in hands else None
            side = side or ("Left" if "Left" not in hands else "Right")
            hands.setdefault(side, h)
        card_h = 96
        for side in ("Left", "Right"):
            card = pygame.Rect(rect.x, y, rect.w, card_h)
            self._hand_card(side, hands.get(side), snap, card)
            y += card_h + 10

        # Hit log + stats
        log_card = pygame.Rect(rect.x, y, rect.w, rect.bottom - y)
        if log_card.h > 60:
            self._hit_log(snap, log_card)

    def _draw_skeleton(self, hand: Hand, to_px, pinched: frozenset) -> None:
        s = self.screen
        pts = np.array([to_px(x, y) for x, y in hand.landmarks[:, :2]]).astype(int)
        color = theme.HAND_COLORS.get(hand.handedness, theme.HAND_COLORS["Unknown"])
        for a, b in HAND_CONNECTIONS:
            pygame.draw.line(s, color, pts[a], pts[b], 3)
        for i, p in enumerate(pts):
            if i not in FINGERTIPS.values():
                pygame.draw.circle(s, theme.BONE, p, 3)
        for finger in FINGERS:
            p = pts[FINGERTIPS[finger]]
            on = hand.fingers_extended[finger]
            pygame.draw.circle(s, theme.FINGER_COLORS[finger], p, 7 if on else 6, 0 if on else 2)
        on = hand.id in pinched
        pygame.draw.line(s, theme.ACCENT if on else theme.TEXT_FAINT, pts[THUMB_TIP], pts[INDEX_TIP], 4 if on else 1)
        ui.text(s, self.fonts.label, hand.handedness.upper(), (pts[0][0], pts[0][1] + 12), color, anchor="midtop")

    def _hand_card(self, side: str, hand: Hand | None, snap: EngineSnapshot, card: pygame.Rect) -> None:
        f, s = self.fonts, self.screen
        ui.panel(s, card)
        color = theme.HAND_COLORS[side]
        x = card.x + 14
        if hand is None:
            ui.text(s, f.label, f"{side.upper()} HAND", (x, card.y + 12), color)
            ui.text(s, f.body, "not detected", (x, card.y + 40), theme.TEXT_FAINT)
            return
        pose = "PINCH" if hand.id in snap.pinched else classify_pose(hand, self.icfg.pinch_on).upper()
        ui.text(s, f.label, f"{side.upper()} HAND · {pose}", (x, card.y + 12), color)
        ui.text(s, f.mono, f"{hand.score:.2f} #{hand.id}", (card.right - 14, card.y + 12), theme.TEXT_DIM, anchor="topright")
        ui.text(s, f.body, f"Pinch {hand.pinch_ratio:.2f}", (x, card.y + 36), theme.TEXT)
        scale = 1.2
        pinched = hand.id in snap.pinched
        ui.meter(
            s, pygame.Rect(x + 96, card.y + 43, card.w - 124, 8), 1 - hand.pinch_ratio / scale,
            theme.ACCENT if pinched else theme.TEXT_DIM,
            marks=(1 - self.icfg.pinch_on / scale, 1 - self.icfg.pinch_off / scale),
        )
        fx = x
        for finger in FINGERS:
            on = hand.fingers_extended[finger]
            pygame.draw.circle(s, theme.FINGER_COLORS[finger], (fx + 7, card.y + 74), 7, 0 if on else 2)
            fx += 26
        ui.text(s, f.mono, f"wrist {hand.wrist_angle_deg:+4.0f}°", (card.right - 14, card.y + 66), theme.TEXT_DIM, anchor="topright")

    def _hit_log(self, snap: EngineSnapshot, card: pygame.Rect) -> None:
        f, s = self.fonts, self.screen
        ui.panel(s, card)
        ui.text(s, f.label, "PAD EVENTS", (card.x + 14, card.y + 12), theme.TEXT_DIM)
        ui.text(s, f.mono, f"pinches {snap.pinch_count}", (card.right - 14, card.y + 12), theme.TEXT_DIM, anchor="topright")
        y = card.y + 36
        stats_h = 58 if self.view.show_debug else 0
        for ev, latency in snap.recent_events:
            if y + 18 > card.bottom - stats_h - 6:
                break
            who = "mouse" if ev.owner == "mouse" else (f"hand #{ev.owner}" if ev.owner is not None else "all")
            if ev.kind == "on":
                lat = f"{latency:4.0f} ms" if ev.owner != "mouse" else ""
                line = f"ON  {note_name(ev.note):>4} {ev.note:3d} v{ev.velocity:<3d} {who:<8} {lat}"
                col = theme.TEXT
            else:
                line = f"off {note_name(ev.note):>4} {ev.note:3d}      {who}"
                col = theme.TEXT_FAINT
            ui.text(s, f.mono, line, (card.x + 14, y), col)
            y += 18
        if not snap.recent_events:
            ui.text(s, f.body, "pinch over a pad to hit it", (card.x + 14, y), theme.TEXT_FAINT)
        if self.view.show_debug:
            fr = snap.frame
            lines = [
                f"cam {fr.width if fr else 0}x{fr.height if fr else 0} {snap.camera_fps:4.1f}fps  track {snap.tracking_fps:4.1f}fps",
                f"inference {snap.inference_ms:4.1f}ms  frame→hands {snap.pipeline_ms:4.1f}ms",
                f"render {self.render_fps:4.1f}fps" + (f"  errors {snap.errors}" if snap.errors else ""),
            ]
            for i, line in enumerate(lines):
                ui.text(s, f.mono, line, (card.x + 14, card.bottom - stats_h + i * 17), theme.TEXT_DIM)

    # -- helpers -------------------------------------------------------------------
    def _camera_surface(self, frame, crop, w: int, h: int) -> pygame.Surface:
        key = (frame.index, crop, w, h, self.cfg.camera_brightness)
        if self._cam_key != key or self._cam_surface is None:
            fh, fw = frame.image.shape[:2]
            x0, y0, x1, y1 = (int(crop[0] * fw), int(crop[1] * fh), int(crop[2] * fw), int(crop[3] * fh))
            img = cv2.resize(frame.image[y0:y1, x0:x1], (w, h), interpolation=cv2.INTER_LINEAR)
            if self.cfg.camera_brightness < 255:
                img = cv2.convertScaleAbs(img, alpha=self.cfg.camera_brightness / 255.0)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            # frombuffer shares memory with the array, so keep it referenced.
            self._cam_buf = rgb
            self._cam_surface = pygame.image.frombuffer(rgb.data, (w, h), "RGB")
            self._cam_key = key
        return self._cam_surface
