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

import colorsys
import time
from dataclasses import dataclass

import cv2
import numpy as np
import pygame

from controller.controller_modes import ControllerView
from controller.pad_grid import PadView
from controller.touch_strips import StripView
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
        self._t0 = time.perf_counter()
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

    def surface_at_pixel(self, pos) -> tuple[float, float] | None:
        """Mouse position -> controller-surface coords [0,1]^2 (None outside)."""
        g = self.grid_rect
        if g.w <= 0 or not g.collidepoint(pos):
            return None
        return ((pos[0] - g.x) / g.w, (pos[1] - g.y) / g.h)

    def draw(self, snap: EngineSnapshot, cv: ControllerView, midi_status: tuple[str, str] = ("off", "MIDI OFF")) -> None:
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
        self._draw_top_bar(snap, cv, W, midi_status)
        self._draw_grid(snap, cv, stage)
        if side_w:
            self._draw_side(snap, cv, pygame.Rect(stage.right + theme.PAD, stage.y, side_w, stage.h))
        self._draw_bottom_bar(cv, W, H)
        pygame.display.flip()

    # -- top / bottom ----------------------------------------------------------
    def _draw_top_bar(self, snap: EngineSnapshot, cv: ControllerView, W: int, midi_status: tuple[str, str]) -> None:
        f = self.fonts
        ui.text(self.screen, f.title, "AIRPAD", (theme.PAD, theme.TOP_BAR_H // 2), theme.ACCENT, anchor="midleft")
        x = theme.PAD + 100
        status_color = {"live": theme.OK, "connecting": theme.WARN, "reconnecting": theme.WARN}.get(snap.camera_status, theme.ERROR)
        r = ui.pill(self.screen, f.label, "CAM" if snap.camera_status == "live" else f"CAM {snap.camera_status.upper()}",
                    (x, 12), status_color)
        n = len(snap.hands)
        r = ui.pill(self.screen, f.label, f"{n} HAND{'S' if n != 1 else ''}", (r.right + 8, 12), theme.OK if n else theme.TEXT_FAINT)
        state, label = midi_status
        mcol = {"ok": theme.OK, "warn": theme.WARN, "error": theme.ERROR}.get(state, theme.TEXT_FAINT)
        r = ui.pill(self.screen, f.label, label.upper()[:28], (r.right + 8, 12), mcol)
        if cv.mode == "session":
            r = ui.pill(self.screen, f.label, "LIVE SET" if cv.session_connected else "NO LIVE SET", (r.right + 8, 12),
                        theme.OK if cv.session_connected else theme.WARN)
        # Transport: tempo, source and bar.beat.16th with a beat light.
        bar, beat, six = cv.position
        tr = f"{cv.bpm:5.1f} BPM  {'EXT' if cv.clock_source == 'external' else 'INT'}  {bar}.{beat}.{six}"
        tr_rect = ui.text(self.screen, f.mono, tr, (W - theme.PAD, theme.TOP_BAR_H // 2), theme.TEXT_DIM, anchor="midright")
        lit = cv.beat_phase < 0.25
        pygame.draw.circle(self.screen, (theme.ACCENT if beat == 1 else theme.TEXT) if lit else theme.PANEL_EDGE,
                           (tr_rect.x - 12, tr_rect.centery), 5)

    def _draw_bottom_bar(self, cv: ControllerView, W: int, H: int) -> None:
        mode_keys = {
            "session": "←→↑↓ move box (Shift = page)  Space play/stop",
            "drum": "B launch quantize  T latch",
            "note": "↑↓ octave  ←→ key  S scale  K layout",
            "strips": "pinch a strip, move up/down",
        }[cv.mode]
        hints = f"V-sign / Tab / 1-4 mode · {mode_keys} · P panic  M port  C cam  L hands  D stats  F full  Q quit"
        ui.text(self.screen, self.fonts.label, hints, (theme.PAD, H - theme.BOTTOM_BAR_H // 2), theme.TEXT_FAINT, anchor="midleft")

    # -- stage: camera + pad overlay ------------------------------------------------
    def _view_crop(self) -> tuple[float, float, float, float]:
        """Part of the camera image shown on stage: the play area plus a margin."""
        x0, y0, x1, y1 = self.icfg.region
        m = self.cfg.view_margin
        return max(0.0, x0 - m), max(0.0, y0 - m), min(1.0, x1 + m), min(1.0, y1 + m)

    def _draw_grid(self, snap: EngineSnapshot, cv: ControllerView, stage: pygame.Rect) -> None:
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
        overlay = self.view.show_camera and frame is not None
        if cv.mode == "strips":
            self._draw_strips(cv.strips, grid, overlay)
        else:
            self._draw_pads(cv.pads, cv.rows, cv.cols, grid, overlay, cv.beat_phase)
        # Mode banner above the surface
        ui.text(s, self.fonts.title, cv.mode.upper(), (grid.x, grid.y - 8), theme.ACCENT, anchor="bottomleft")
        ui.text(s, self.fonts.body, cv.info, (grid.x + 110, grid.y - 9), theme.TEXT, anchor="bottomleft")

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

    def _draw_pads(self, pads: tuple[PadView, ...], rows: int, cols: int, grid: pygame.Rect, overlay: bool,
                   beat_phase: float) -> None:
        s = self.screen
        cw, ch = grid.w / cols, grid.h / rows
        gap = max(3, int(min(cw, ch) * 0.08))
        radius = max(4, int(min(cw, ch) * 0.14))
        flash = max(self.ccfg.hit_flash_s, 1e-3)
        blink = beat_phase < 0.5  # queued pads blink with the beat
        pulse = 0.75 + 0.25 * np.cos(beat_phase * 2 * np.pi)  # playing pads breathe with the beat
        layer = pygame.Surface(grid.size, pygame.SRCALPHA)
        rects = []
        for p in pads:
            rect = pygame.Rect(int(p.col * cw + gap / 2), int(p.row * ch + gap / 2), int(cw - gap), int(ch - gap))
            rects.append(rect)
            k_flash = max(0.0, 1.0 - p.hit_age / flash)
            if p.held or p.playing:
                body, alpha = _scale(p.color, pulse if p.playing and not p.held else 1.0), 235
            elif p.queued:
                body, alpha = (_scale(p.color, 1.0), 220) if blink else (_scale(p.color, 0.35), 120)
            elif p.hovered:
                body, alpha = _scale(p.color, 0.8), 160
            else:
                body, alpha = _scale(p.color, 0.5 if overlay else 0.3), 80 if overlay else 255
            body = _mix(body, (255, 255, 255), 0.5 * k_flash)
            alpha = int(alpha + (255 - alpha) * k_flash)
            pygame.draw.rect(layer, (*body, alpha), rect, border_radius=radius)
            if p.hovered:
                pygame.draw.rect(layer, (245, 247, 252, 255), rect, width=2, border_radius=radius)
            elif p.queued == "stop" and blink:
                pygame.draw.rect(layer, (255, 80, 80, 255), rect, width=2, border_radius=radius)
            elif overlay:
                pygame.draw.rect(layer, (*p.color, 110), rect, width=1, border_radius=radius)
        s.blit(layer, grid.topleft)
        small = min(cw, ch) < 56
        font = self.fonts.mono if small else self.fonts.label
        for p, rect in zip(pads, rects):
            if not p.label:
                continue
            bright = p.held or p.playing or (p.queued and blink)
            col = theme.BG if bright and sum(p.color) > 300 else theme.TEXT
            ui.text(s, font, p.label, (grid.x + rect.x + 6, grid.y + rect.bottom - 4), col, anchor="bottomleft")

    def _draw_strips(self, strips: tuple[StripView, ...], grid: pygame.Rect, overlay: bool) -> None:
        s = self.screen
        n = max(1, len(strips))
        cw = grid.w / n
        gap = max(6, int(cw * 0.18))
        layer = pygame.Surface(grid.size, pygame.SRCALPHA)
        for st in strips:
            hue = (st.index / n * 0.8 + 0.55) % 1.0
            color = tuple(int(c * 255) for c in colorsys.hsv_to_rgb(hue, 0.7, 1.0))
            rect = pygame.Rect(int(st.index * cw + gap / 2), 26, int(cw - gap), grid.h - 66)
            pygame.draw.rect(layer, (20, 22, 28, 150 if overlay else 255), rect, border_radius=10)
            fill_h = int(rect.h * st.value / 127)
            fill = pygame.Rect(rect.x, rect.bottom - fill_h, rect.w, fill_h)
            pygame.draw.rect(layer, (*color, 235 if st.grabbed else 160), fill, border_radius=10)
            pygame.draw.rect(layer, (*((245, 247, 252) if st.grabbed else color), 255), rect, width=2 if st.grabbed else 1,
                             border_radius=10)
        s.blit(layer, grid.topleft)
        narrow = cw < 78
        for st in strips:
            cx = grid.x + int(st.index * cw + cw / 2)
            name = st.name.upper()[:4] if narrow else st.name.upper()
            ui.text(s, self.fonts.label, name, (cx, grid.y + 4), theme.TEXT, anchor="midtop")
            ui.text(s, self.fonts.mono, f"{st.value}", (cx, grid.bottom - 36), theme.TEXT, anchor="midtop")
            ui.text(s, self.fonts.mono, f"CC{st.cc}", (cx, grid.bottom - 2), theme.TEXT_DIM, anchor="midbottom")

    # -- side panel --------------------------------------------------------------
    def _draw_side(self, snap: EngineSnapshot, cv: ControllerView, rect: pygame.Rect) -> None:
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
            self._hit_log(snap, cv, log_card)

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

    def _hit_log(self, snap: EngineSnapshot, cv: ControllerView, card: pygame.Rect) -> None:
        f, s = self.fonts, self.screen
        ui.panel(s, card)
        ui.text(s, f.label, "MIDI EVENTS", (card.x + 14, card.y + 12), theme.TEXT_DIM)
        ui.text(s, f.mono, f"pinches {snap.pinch_count}", (card.right - 14, card.y + 12), theme.TEXT_DIM, anchor="topright")
        y = card.y + 36
        stats_h = 58 if self.view.show_debug else 0
        colors = {"on": theme.TEXT, "off": theme.TEXT_FAINT, "cc": theme.TEXT, "info": theme.ACCENT}
        for entry in cv.log:
            if y + 18 > card.bottom - stats_h - 6:
                break
            ui.text(s, f.mono, entry.text[:30], (card.x + 14, y), colors.get(entry.kind, theme.TEXT))
            if entry.latency_ms is not None:
                ui.text(s, f.mono, f"{entry.latency_ms:3.0f} ms", (card.right - 14, y), theme.TEXT_DIM, anchor="topright")
            y += 18
        if not cv.log:
            ui.text(s, f.body, "pinch a pad to play", (card.x + 14, y), theme.TEXT_FAINT)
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
