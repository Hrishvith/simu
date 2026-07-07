"""Central configuration for the search-and-rescue simulation.

This module stores only simulation constants and grouped settings:
- Window size
- Colors
- Sensor ranges
- Battery capacity
- Communication range
- Maximum speed
- Simulation constants
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


WindowSize = Tuple[int, int]
Color = Tuple[int, int, int]


@dataclass(frozen=True)
class SimulationConfig:
    window_size: WindowSize = (1280, 720)

    colors: Dict[str, Color] = None  # type: ignore[assignment]

    sensor_ranges: Dict[str, float] = None  # type: ignore[assignment]

    battery_capacity: float = 100.0
    communication_range: float = 180.0
    maximum_speed: float = 4.0

    simulation_constants: Dict[str, float] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "colors",
            {
                "background": (18, 20, 24),
                "grid": (45, 50, 60),
                "wall": (88, 92, 110),
                "building": (108, 114, 128),
                "rubble": (146, 104, 72),
                "heat_source": (255, 107, 53),
                "gas_source": (126, 214, 90),
                "victim": (235, 94, 126),
                "base_station": (75, 193, 255),
                "cockroach": (236, 201, 75),
                "selected": (255, 255, 255),
                "text": (235, 238, 242),
                "warning": (255, 80, 80),
            },
        )

        object.__setattr__(
            self,
            "sensor_ranges",
            {
                "thermal": 220.0,
                "gas": 180.0,
                "visual": 260.0,
                "proximity": 35.0,
                "victim_detection": 120.0,
            },
        )

        object.__setattr__(
            self,
            "simulation_constants",
            {
                "time_step": 0.1,
                "max_steps": 2500.0,
                "rubble_density": 0.08,
                "building_density": 0.03,
                "wall_density": 0.02,
                "heat_source_density": 0.01,
                "gas_source_density": 0.01,
                "victim_density": 0.005,
                "base_station_size": 3.0,
                "collision_penalty": -1.0,
                "victim_rescue_reward": 10.0,
                "step_penalty": -0.01,
                "exploration_bonus": 0.5,
            },
        )


DEFAULT_CONFIG = SimulationConfig()


__all__ = ["DEFAULT_CONFIG", "SimulationConfig", "WindowSize", "Color"]