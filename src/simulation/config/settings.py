"""Central simulation configuration used by agents, algorithms, and analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


Color = Tuple[int, int, int]
WindowSize = Tuple[int, int]


@dataclass(frozen=True)
class SimulationSettings:
    """Shared configuration for the rescue simulation."""

    window_size: WindowSize = (1280, 720)
    maximum_speed: float = 4.0
    battery_capacity: float = 100.0
    max_agents: int = 10

    sensor_ranges: Dict[str, float] = field(
        default_factory=lambda: {
            "thermal": 120.0,
            "gas": 100.0,
            "proximity": 40.0,
            "victim_detection": 60.0,
            "communication": 180.0,
        }
    )

    colors: Dict[str, Color] = field(
        default_factory=lambda: {
            "background": (18, 18, 24),
            "grid": (32, 32, 40),
            "wall": (90, 90, 100),
            "building": (120, 100, 90),
            "rubble": (150, 140, 120),
            "victim": (220, 70, 70),
            "survivor": (220, 70, 70),
            "agent": (80, 200, 120),
            "selected": (80, 160, 255),
            "warning": (255, 180, 60),
            "text": (235, 235, 235),
            "base": (100, 220, 255),
            "trail": (180, 120, 255),
        }
    )

    simulation_constants: Dict[str, float] = field(
        default_factory=lambda: {
            "time_step": 1.0 / 30.0,
            "coverage_cell_size": 20.0,
            "collision_penalty": 1.5,
            "message_reward": 0.05,
            "coverage_reward_scale": 0.1,
            "victim_reward": 10.0,
            "energy_penalty_scale": 0.02,
        }
    )


DEFAULT_SETTINGS = SimulationSettings()

# Backward compatibility for older files already using DEFAULT_CONFIG
DEFAULT_CONFIG = DEFAULT_SETTINGS

WINDOW_SIZE = DEFAULT_SETTINGS.window_size
COLORS = DEFAULT_SETTINGS.colors
SENSOR_RANGES = DEFAULT_SETTINGS.sensor_ranges
MAXIMUM_SPEED = DEFAULT_SETTINGS.maximum_speed
SIMULATION_CONSTANTS = DEFAULT_SETTINGS.simulation_constants


def get_settings() -> SimulationSettings:
    """Return the shared immutable simulation settings."""
    return DEFAULT_SETTINGS


__all__ = [
    "COLORS",
    "DEFAULT_CONFIG",
    "DEFAULT_SETTINGS",
    "MAXIMUM_SPEED",
    "SENSOR_RANGES",
    "SIMULATION_CONSTANTS",
    "SimulationSettings",
    "WindowSize",
    "Color",
    "WINDOW_SIZE",
    "get_settings",
]