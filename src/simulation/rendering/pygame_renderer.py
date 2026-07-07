"""Pygame renderer for the rescue simulation."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

from config import DEFAULT_CONFIG

from ..environment.world import World
from .camera import Camera
from .dashboard import Dashboard

try:
    import pygame
except ImportError:  # pragma: no cover - allows headless imports
    pygame = None  # type: ignore[assignment]


@dataclass
class PygameRenderer:
    """Render the simulation world using pygame."""

    size: tuple[int, int] = (1280, 720)
    camera: Camera = field(default_factory=Camera)
    dashboard: Dashboard = field(default_factory=Dashboard)
    background_color: tuple[int, int, int] = field(
        default_factory=lambda: DEFAULT_CONFIG.colors["background"]
    )
    screen: Any = None

    def _ensure_screen(self) -> Any:
        """Create the pygame window if it does not already exist."""
        if pygame is None:
            return None

        if self.screen is None:
            os.environ.setdefault("SDL_VIDEO_CENTERED", "1")
            pygame.init()
            self.screen = pygame.display.set_mode(self.size)
            pygame.display.set_caption("AI-Based Cyborg Cockroach Swarm for Search and Rescue")

        return self.screen

    def draw(self, world: World) -> Any:
        """Render one frame of the simulation world."""
        if pygame is None:
            return None

        screen = self._ensure_screen()
        if screen is None:
            return None

        screen.fill(self.background_color)

        summary = world.summary()
        state = self._get_world_state(world)

        self._draw_grid(screen, state)
        self._draw_obstacles(screen, world)
        self._draw_victims(screen, world)
        self._draw_agents(screen, world)

        self.dashboard.update(
            coverage=summary.get("coverage", 0.0),
            victims_found=int(summary.get("victims_found", 0)),
            battery=summary.get("battery", 0.0),
            simulation_time=summary.get("time", 0.0),
            messages=int(summary.get("messages", 0)),
            distance_travelled=summary.get("distance", 0.0),
        )
        self.dashboard.draw(screen)

        pygame.display.flip()
        return screen

    def _get_world_state(self, world: World) -> dict[str, Any]:
        """Safely fetch the environment observation used for terrain rendering."""
        environment = getattr(world, "environment", None)
        if environment is not None and hasattr(environment, "get_observation"):
            observation = environment.get_observation()
            if isinstance(observation, dict):
                return observation
        return {}

    def _draw_agents(self, screen: Any, world: World) -> None:
        """Draw all agents if they provide a draw() method."""
        for agent in getattr(world, "agents", []):
            if hasattr(agent, "draw"):
                agent.draw(screen)

    def _draw_victims(self, screen: Any, world: World) -> None:
        """Draw all victims if present."""
        for victim in getattr(world, "victims", []):
            if hasattr(victim, "draw"):
                victim.draw(screen)

    def _draw_obstacles(self, screen: Any, world: World) -> None:
        """Draw all obstacles if present."""
        obstacle_field = getattr(world, "obstacle_field", None)
        if obstacle_field is not None and hasattr(obstacle_field, "draw"):
            obstacle_field.draw(screen)

    def _draw_grid(self, screen: Any, state: dict[str, Any]) -> None:
        """Draw the terrain grid from the observation state."""
        if pygame is None:
            return

        terrain = state.get("terrain")
        if terrain is None:
            return
        if not terrain:
            return

        height = len(terrain)
        width = len(terrain[0]) if height else 0
        if width == 0:
            return

        cell_size = max(
            4,
            min(
                self.size[0] // max(1, width),
                self.size[1] // max(1, height),
            ),
        )

        colors = DEFAULT_CONFIG.colors

        for y, row in enumerate(terrain):
            for x, cell in enumerate(row):
                color = colors["background"]

                if cell == 1:
                    color = colors["rubble"]
                elif cell == 2:
                    color = colors["building"]
                elif cell == 3:
                    color = colors["wall"]
                elif cell == 4:
                    color = colors["heat_source"]
                elif cell == 5:
                    color = colors["gas_source"]
                elif cell == 6:
                    color = colors["victim"]
                elif cell == 7:
                    color = colors["base_station"]

                pygame.draw.rect(
                    screen,
                    color,
                    pygame.Rect(x * cell_size, y * cell_size, cell_size, cell_size),
                )

    def close(self) -> None:
        """Close the pygame window cleanly."""
        if pygame is not None and self.screen is not None:
            pygame.quit()
            self.screen = None


__all__ = ["PygameRenderer"]