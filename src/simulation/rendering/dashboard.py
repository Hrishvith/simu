"""On-screen simulation dashboard for search-and-rescue runs.

The dashboard only renders and stores presentation state. It does not depend on
any agent or control algorithm implementation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from config import DEFAULT_CONFIG

try:
    import pygame
except ImportError:  # pragma: no cover - allows headless imports
    pygame = None  # type: ignore[assignment]


Color = Tuple[int, int, int]


@dataclass
class DashboardState:
    fps: float = 0.0
    coverage: float = 0.0
    victims_found: int = 0
    battery: float = 0.0
    current_algorithm: str = "Unassigned"
    simulation_time: float = 0.0
    messages: int = 0
    distance_travelled: float = 0.0


@dataclass
class Dashboard:
    """Render a fixed HUD panel with the core simulation metrics."""

    position: Tuple[int, int] = (16, 16)
    size: Tuple[int, int] = (300, 230)
    padding: int = 14
    title: str = "Simulation Dashboard"
    background_color: Color = field(default_factory=lambda: (26, 29, 36))
    border_color: Color = field(default_factory=lambda: DEFAULT_CONFIG.colors["selected"])
    text_color: Color = field(default_factory=lambda: DEFAULT_CONFIG.colors["text"])
    accent_color: Color = field(default_factory=lambda: DEFAULT_CONFIG.colors["base_station"])
    state: DashboardState = field(default_factory=DashboardState)

    def update(
        self,
        *,
        fps: Optional[float] = None,
        coverage: Optional[float] = None,
        victims_found: Optional[int] = None,
        battery: Optional[float] = None,
        current_algorithm: Optional[str] = None,
        simulation_time: Optional[float] = None,
        messages: Optional[int] = None,
        distance_travelled: Optional[float] = None,
    ) -> None:
        """Update any subset of dashboard metrics."""

        if fps is not None:
            self.state.fps = float(fps)
        if coverage is not None:
            self.state.coverage = float(coverage)
        if victims_found is not None:
            self.state.victims_found = int(victims_found)
        if battery is not None:
            self.state.battery = float(battery)
        if current_algorithm is not None:
            self.state.current_algorithm = str(current_algorithm)
        if simulation_time is not None:
            self.state.simulation_time = float(simulation_time)
        if messages is not None:
            self.state.messages = int(messages)
        if distance_travelled is not None:
            self.state.distance_travelled = float(distance_travelled)

    def draw(self, surface: object) -> None:
        """Draw the dashboard if pygame is available."""

        if pygame is None:
            return

        panel = pygame.Rect(self.position[0], self.position[1], self.size[0], self.size[1])
        pygame.draw.rect(surface, self.background_color, panel, border_radius=12)
        pygame.draw.rect(surface, self.border_color, panel, width=2, border_radius=12)

        font_title = pygame.font.SysFont("arial", 18, bold=True)
        font_body = pygame.font.SysFont("arial", 16)

        x = self.position[0] + self.padding
        y = self.position[1] + self.padding

        title_surface = font_title.render(self.title, True, self.accent_color)
        surface.blit(title_surface, (x, y))
        y += 30

        rows = [
            ("FPS", f"{self.state.fps:.1f}"),
            ("Coverage", f"{self._format_percent(self.state.coverage)}"),
            ("Victims found", f"{self.state.victims_found}"),
            ("Battery", f"{self.state.battery:.1f}%"),
            ("Current Algorithm", self.state.current_algorithm),
            ("Simulation Time", self._format_time(self.state.simulation_time)),
            ("Messages", f"{self.state.messages}"),
            ("Distance travelled", f"{self.state.distance_travelled:.1f}"),
        ]

        label_width = 0
        rendered_rows = []
        for label, value in rows:
            label_surface = font_body.render(f"{label}:", True, self.text_color)
            value_surface = font_body.render(value, True, self._value_color(label))
            label_width = max(label_width, label_surface.get_width())
            rendered_rows.append((label_surface, value_surface))

        row_height = 22
        for label_surface, value_surface in rendered_rows:
            surface.blit(label_surface, (x, y))
            surface.blit(value_surface, (x + label_width + 14, y))
            y += row_height

    def snapshot(self) -> Dict[str, object]:
        """Return a plain dictionary for logging or testing."""

        return {
            "fps": self.state.fps,
            "coverage": self.state.coverage,
            "victims_found": self.state.victims_found,
            "battery": self.state.battery,
            "current_algorithm": self.state.current_algorithm,
            "simulation_time": self.state.simulation_time,
            "messages": self.state.messages,
            "distance_travelled": self.state.distance_travelled,
        }

    @staticmethod
    def _format_percent(value: float) -> str:
        if value <= 1.0:
            return f"{value * 100.0:.1f}%"
        return f"{value:.1f}%"

    @staticmethod
    def _format_time(seconds: float) -> str:
        total_seconds = max(0.0, float(seconds))
        minutes = int(total_seconds // 60)
        remaining_seconds = total_seconds - minutes * 60
        return f"{minutes:02d}:{remaining_seconds:05.2f}"

    def _value_color(self, label: str) -> Color:
        if label == "Battery" and self.state.battery <= 20.0:
            return DEFAULT_CONFIG.colors["warning"]
        if label == "Victims found" and self.state.victims_found > 0:
            return DEFAULT_CONFIG.colors["victim"]
        return self.text_color


__all__ = ["Dashboard", "DashboardState"]