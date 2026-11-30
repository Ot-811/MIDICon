"""Visual theme: colours, sizes and fonts in one place."""

from __future__ import annotations

import pygame

# Surfaces
BG = (12, 13, 16)
PANEL = (22, 24, 29)
PANEL_EDGE = (38, 41, 49)
STAGE = (8, 9, 11)

# Text
TEXT = (226, 229, 236)
TEXT_DIM = (128, 134, 148)
TEXT_FAINT = (78, 83, 95)

# Status
OK = (52, 211, 120)
WARN = (250, 190, 60)
ERROR = (240, 80, 80)
ACCENT = (255, 120, 40)  # APC-style orange

# Hands: one colour per hand so two hands are never confused.
HAND_COLORS = {"Left": (64, 170, 255), "Right": (255, 96, 160), "Unknown": (200, 200, 200)}
FINGER_COLORS = {
    "thumb": (255, 196, 64),
    "index": (64, 230, 160),
    "middle": (80, 190, 255),
    "ring": (180, 120, 255),
    "pinky": (255, 110, 150),
}
BONE = (210, 214, 224)

RADIUS = 8
PAD = 16
TOP_BAR_H = 48
BOTTOM_BAR_H = 30
SIDE_W = 300

_FONT_NAMES = "segoeui,helveticaneue,helvetica,arial,dejavusans"
_MONO_NAMES = "consolas,menlo,dejavusansmono,couriernew"


class Fonts:
    """Lazily created fonts (pygame.font must be initialised first)."""

    def __init__(self) -> None:
        self.title = pygame.font.SysFont(_FONT_NAMES, 20, bold=True)
        self.label = pygame.font.SysFont(_FONT_NAMES, 13, bold=True)
        self.body = pygame.font.SysFont(_FONT_NAMES, 15)
        self.big = pygame.font.SysFont(_FONT_NAMES, 26, bold=True)
        self.mono = pygame.font.SysFont(_MONO_NAMES, 14)
