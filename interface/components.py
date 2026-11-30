"""Reusable drawing primitives for the instrument UI."""

from __future__ import annotations

import pygame

from interface import theme


def text(surf: pygame.Surface, font: pygame.font.Font, s: str, pos, color=theme.TEXT, anchor: str = "topleft") -> pygame.Rect:
    img = font.render(s, True, color)
    rect = img.get_rect(**{anchor: pos})
    surf.blit(img, rect)
    return rect


def panel(surf: pygame.Surface, rect: pygame.Rect, color=theme.PANEL, edge=theme.PANEL_EDGE, radius: int = theme.RADIUS) -> None:
    pygame.draw.rect(surf, color, rect, border_radius=radius)
    pygame.draw.rect(surf, edge, rect, width=1, border_radius=radius)


def pill(surf: pygame.Surface, font, label: str, pos, color, filled: bool = False) -> pygame.Rect:
    """Status pill with a coloured dot, e.g. '● CAMERA LIVE'."""
    img = font.render(label, True, theme.TEXT if not filled else theme.BG)
    w, h = img.get_width() + 30, img.get_height() + 10
    rect = pygame.Rect(pos[0], pos[1], w, h)
    pygame.draw.rect(surf, color if filled else theme.PANEL, rect, border_radius=h // 2)
    if not filled:
        pygame.draw.rect(surf, theme.PANEL_EDGE, rect, width=1, border_radius=h // 2)
    pygame.draw.circle(surf, theme.BG if filled else color, (rect.x + 12, rect.centery), 4)
    surf.blit(img, (rect.x + 22, rect.y + 5))
    return rect


def meter(surf: pygame.Surface, rect: pygame.Rect, value: float, color, marks: tuple[float, ...] = ()) -> None:
    """Horizontal bar meter for a 0..1 value, with optional threshold marks."""
    pygame.draw.rect(surf, theme.STAGE, rect, border_radius=3)
    v = max(0.0, min(1.0, value))
    if v > 0:
        pygame.draw.rect(surf, color, (rect.x, rect.y, max(2, int(rect.w * v)), rect.h), border_radius=3)
    for m in marks:
        x = rect.x + int(rect.w * max(0.0, min(1.0, m)))
        pygame.draw.line(surf, theme.TEXT_DIM, (x, rect.y - 2), (x, rect.bottom + 1), 1)


def glow_circle(surf: pygame.Surface, center, radius: int, color, layers: int = 3) -> None:
    """Soft glow: concentric translucent circles drawn on an alpha surface."""
    size = radius * 4
    g = pygame.Surface((size, size), pygame.SRCALPHA)
    c = size // 2
    for i in range(layers, 0, -1):
        alpha = int(60 / i)
        pygame.draw.circle(g, (*color, alpha), (c, c), int(radius * (1 + i * 0.45)))
    pygame.draw.circle(g, (*color, 255), (c, c), radius)
    surf.blit(g, (int(center[0]) - c, int(center[1]) - c))
