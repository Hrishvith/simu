"""Victim entity for the search-and-rescue simulation.

The victim model only describes emitted signals and rendering. It contains no
navigation, planning, or algorithm logic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

from config import DEFAULT_CONFIG

try:
    import pygame
except ImportError:  # pragma: no cover - allows headless imports
    pygame = None  # type: ignore[assignment]


Vector2 = Tuple[float, float]


@dataclass
class Victim:
    """Static victim with emissions used by the environment and agents."""

    position: Sequence[float] = (0.0, 0.0)
    heat: float = 1.0
    voc: float = 1.0
    detection_radius: float = field(default_factory=lambda: float(DEFAULT_CONFIG.sensor_ranges["victim_detection"]))
    rescued: bool = False
    visible: bool = True
    animation_time: float = 0.0

    def __post_init__(self) -> None:
        self.position = self._vector(self.position)
        self.heat = float(self.heat)
        self.voc = float(self.voc)
        self.detection_radius = float(self.detection_radius)
        self.animation_time = float(self.animation_time)

    def update(self, dt: float) -> None:
        """Advance the idle animation clock."""
        self.animation_time = (self.animation_time + float(dt)) % (2.0 * math.pi)

    def emit_heat(self) -> float:
        """Return the current heat emission level."""
        return 0.0 if self.rescued else self.heat

    def emit_voc(self) -> float:
        """Return the current VOC emission level."""
        return 0.0 if self.rescued else self.voc

    def detection_profile(self) -> Dict[str, float]:
        """Return the victim detection signature for sensors."""
        if self.rescued:
            return {"heat": 0.0, "voc": 0.0, "radius": 0.0}
        return {
            "heat": self.emit_heat(),
            "voc": self.emit_voc(),
            "radius": self.detection_radius,
        }

    def rescue(self) -> None:
        """Mark the victim as rescued."""
        self.rescued = True

    def draw(self, surface: object, color: Optional[Tuple[int, int, int]] = None) -> None:
        """Render a pulsing victim marker if pygame is available."""
        if pygame is None:
            return

        if color is None:
            color = DEFAULT_CONFIG.colors["victim"]

        x, y = self.position
        center = (int(round(x)), int(round(y)))

        pulse = 0.5 + 0.5 * math.sin(self.animation_time * 4.0)
        outer_radius = max(4, int(round(self.detection_radius * 0.08 + pulse * 3.0)))
        inner_radius = max(2, outer_radius - 2)

        ring_color = DEFAULT_CONFIG.colors["warning"] if self.rescued else color
        alpha = 140 if not self.rescued else 70

        overlay = pygame.Surface((outer_radius * 2 + 4, outer_radius * 2 + 4), pygame.SRCALPHA)
        overlay_center = (outer_radius + 2, outer_radius + 2)
        pygame.draw.circle(overlay, (*ring_color, alpha), overlay_center, outer_radius)
        pygame.draw.circle(overlay, (*DEFAULT_CONFIG.colors["selected"], 210), overlay_center, inner_radius, 2)
        surface.blit(overlay, (center[0] - overlay.get_width() // 2, center[1] - overlay.get_height() // 2))

    @staticmethod
    def _vector(value: Sequence[float]) -> Vector2:
        x, y = value
        return float(x), float(y)


__all__ = ["Victim"]