"""Shared disaster environment for a search-and-rescue simulation.

This module is intentionally self-contained so it can be imported and run
without any agent implementation. It generates a disaster map containing
random rubble, buildings, walls, heat sources, gas sources, victims, and a
base station.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover - fallback for environments without NumPy
    np = None  # type: ignore[assignment]


Position = Tuple[int, int]


class Terrain:
    EMPTY = 0
    RUBBLE = 1
    BUILDING = 2
    WALL = 3
    HEAT = 4
    GAS = 5
    VICTIM = 6
    BASE = 7


@dataclass(frozen=True)
class EnvironmentConfig:
    width: int = 96
    height: int = 72
    seed: Optional[int] = 13
    max_steps: int = 1000
    rubble_count: int = 160
    building_count: int = 12
    wall_segments: int = 6
    heat_source_count: int = 5
    gas_source_count: int = 4
    victim_count: int = 8
    base_size: int = 3
    min_building_size: int = 4
    max_building_size: int = 10


@dataclass
class EnvironmentState:
    terrain: object
    rubble: object
    buildings: object
    walls: object
    heat_sources: object
    gas_sources: object
    victims: object
    base_station: object
    step_count: int
    rescued_victims: int
    done: bool


def _make_grid(height: int, width: int, fill_value: int = 0) -> object:
    if np is not None:
        return np.full((height, width), fill_value, dtype=np.int16)
    return [[fill_value for _ in range(width)] for _ in range(height)]


def _copy_grid(grid: object) -> object:
    if np is not None:
        return grid.copy()
    return [row[:] for row in grid]


def _iter_positions(height: int, width: int) -> Iterable[Position]:
    for y in range(height):
        for x in range(width):
            yield y, x


def _clamp(value: int, lower: int, upper: int) -> int:
    return max(lower, min(upper, value))


def _to_int(value: object) -> int:
    return int(value) if value is not None else 0


class DisasterEnvironment:
    """Generate and manage a shared disaster map.

    The environment owns the map layout and special terrain features, but it
    does not require or define any agent code. Future algorithms can use the
    returned state snapshot to decide how to move their own agents.
    """

    def __init__(self, config: Optional[EnvironmentConfig] = None, seed: Optional[int] = None) -> None:
        self.config = config or EnvironmentConfig()
        self._seed = self.config.seed if seed is None else seed
        self._rng = None

        self.terrain = None
        self.rubble = None
        self.buildings = None
        self.walls = None
        self.heat_sources = None
        self.gas_sources = None
        self.victims = None
        self.base_station = None

        self.step_count = 0
        self.rescued_victims = 0
        self._victim_positions: List[Position] = []
        self._base_position: Position = (0, 0)

        self.reset(seed=self._seed)

    def reset(self, seed: Optional[int] = None) -> EnvironmentState:
        """Reset the map and regenerate all features."""

        if seed is not None:
            self._seed = seed

        if np is not None:
            self._rng = np.random.default_rng(self._seed)
        else:  # pragma: no cover - fallback for environments without NumPy
            import random

            self._rng = random.Random(self._seed)

        self.step_count = 0
        self.rescued_victims = 0

        self.terrain = _make_grid(self.config.height, self.config.width, Terrain.EMPTY)
        self.rubble = _make_grid(self.config.height, self.config.width, 0)
        self.buildings = _make_grid(self.config.height, self.config.width, 0)
        self.walls = _make_grid(self.config.height, self.config.width, 0)
        self.heat_sources = _make_grid(self.config.height, self.config.width, 0)
        self.gas_sources = _make_grid(self.config.height, self.config.width, 0)
        self.victims = _make_grid(self.config.height, self.config.width, 0)
        self.base_station = _make_grid(self.config.height, self.config.width, 0)

        self._victim_positions = []
        self._base_position = self._place_base_station()
        self._place_boundary_walls()
        self._place_buildings()
        self._place_rubble()
        self._place_heat_sources()
        self._place_gas_sources()
        self._place_victims()

        return self.get_state()

    def step(self, actions: Optional[Dict[object, object]] = None) -> Tuple[EnvironmentState, float, bool, Dict[str, object]]:
        """Advance the environment clock.

        The environment module does not define agents, so actions are optional
        and currently ignored. The method is still provided so algorithms can
        integrate against a stable simulation API.
        """

        del actions
        if self.is_done():
            return self.get_state(), 0.0, True, {"reason": "episode_complete"}

        self.step_count += 1
        done = self.is_done()
        reward = self._compute_reward()
        info = {
            "rescued_victims": self.rescued_victims,
            "remaining_victims": len(self._victim_positions),
            "step_count": self.step_count,
        }
        return self.get_state(), reward, done, info

    def is_done(self) -> bool:
        return self.step_count >= self.config.max_steps or len(self._victim_positions) == 0

    def get_state(self) -> EnvironmentState:
        return EnvironmentState(
            terrain=_copy_grid(self.terrain),
            rubble=_copy_grid(self.rubble),
            buildings=_copy_grid(self.buildings),
            walls=_copy_grid(self.walls),
            heat_sources=_copy_grid(self.heat_sources),
            gas_sources=_copy_grid(self.gas_sources),
            victims=_copy_grid(self.victims),
            base_station=_copy_grid(self.base_station),
            step_count=self.step_count,
            rescued_victims=self.rescued_victims,
            done=self.is_done(),
        )

    def get_observation(self) -> Dict[str, object]:
        return {
            "terrain": _copy_grid(self.terrain),
            "rubble": _copy_grid(self.rubble),
            "buildings": _copy_grid(self.buildings),
            "walls": _copy_grid(self.walls),
            "heat_sources": _copy_grid(self.heat_sources),
            "gas_sources": _copy_grid(self.gas_sources),
            "victims": _copy_grid(self.victims),
            "base_station": _copy_grid(self.base_station),
            "step": self.step_count,
            "rescued_victims": self.rescued_victims,
            "remaining_victims": len(self._victim_positions),
            "base_position": self._base_position,
        }

    def rescue_victim_at(self, position: Position) -> bool:
        """Mark a victim as rescued when a caller reaches its cell."""

        y, x = position
        if not self._in_bounds(y, x):
            return False
        if self._cell_value(self.victims, y, x) == 0:
            return False

        self._set_cell(self.victims, y, x, 0)
        self._set_cell(self.terrain, y, x, Terrain.EMPTY)
        self._victim_positions = [candidate for candidate in self._victim_positions if candidate != position]
        self.rescued_victims += 1
        return True

    def cell_kind(self, position: Position) -> int:
        y, x = position
        if not self._in_bounds(y, x):
            raise IndexError("position is outside the map")
        return _to_int(self._cell_value(self.terrain, y, x))

    def summary(self) -> Dict[str, int]:
        return {
            "width": self.config.width,
            "height": self.config.height,
            "rubble_cells": self._count_grid(self.rubble),
            "building_cells": self._count_grid(self.buildings),
            "wall_cells": self._count_grid(self.walls),
            "heat_sources": self._count_grid(self.heat_sources),
            "gas_sources": self._count_grid(self.gas_sources),
            "victims": self._count_grid(self.victims),
            "base_cells": self._count_grid(self.base_station),
            "rescued_victims": self.rescued_victims,
            "remaining_victims": len(self._victim_positions),
        }

    def _compute_reward(self) -> float:
        return float(self.rescued_victims)

    def _place_base_station(self) -> Position:
        size = _clamp(self.config.base_size, 1, min(self.config.width, self.config.height))
        x0 = 1
        y0 = self.config.height - size - 1
        y0 = _clamp(y0, 0, self.config.height - size)
        x0 = _clamp(x0, 0, self.config.width - size)

        for y in range(y0, y0 + size):
            for x in range(x0, x0 + size):
                self._set_cell(self.base_station, y, x, 1)
                self._set_cell(self.terrain, y, x, Terrain.BASE)
        return y0, x0

    def _place_boundary_walls(self) -> None:
        for x in range(self.config.width):
            self._set_wall(0, x)
            self._set_wall(self.config.height - 1, x)
        for y in range(self.config.height):
            self._set_wall(y, 0)
            self._set_wall(y, self.config.width - 1)

        for _ in range(self.config.wall_segments):
            horizontal = self._randint(0, 1) == 1
            length = self._randint(max(4, self.config.width // 10), max(6, self.config.width // 4))
            if horizontal:
                y = self._randint(2, self.config.height - 3)
                x = self._randint(2, self.config.width - length - 2)
                for dx in range(length):
                    self._set_wall(y, x + dx)
            else:
                x = self._randint(2, self.config.width - 3)
                y = self._randint(2, self.config.height - length - 2)
                for dy in range(length):
                    self._set_wall(y + dy, x)

    def _place_buildings(self) -> None:
        attempts = 0
        placed = 0
        while placed < self.config.building_count and attempts < self.config.building_count * 20:
            attempts += 1
            building_height = self._randint(self.config.min_building_size, self.config.max_building_size)
            building_width = self._randint(self.config.min_building_size, self.config.max_building_size)
            y = self._randint(1, self.config.height - building_height - 1)
            x = self._randint(1, self.config.width - building_width - 1)
            if self._region_is_free(y, x, building_height, building_width):
                for yy in range(y, y + building_height):
                    for xx in range(x, x + building_width):
                        self._set_cell(self.buildings, yy, xx, 1)
                        self._set_cell(self.terrain, yy, xx, Terrain.BUILDING)
                placed += 1

    def _place_rubble(self) -> None:
        placed = 0
        attempts = 0
        while placed < self.config.rubble_count and attempts < self.config.rubble_count * 20:
            attempts += 1
            y = self._randint(1, self.config.height - 2)
            x = self._randint(1, self.config.width - 2)
            if self._is_empty_cell(y, x):
                self._set_cell(self.rubble, y, x, 1)
                self._set_cell(self.terrain, y, x, Terrain.RUBBLE)
                placed += 1

    def _place_heat_sources(self) -> None:
        for _ in range(self.config.heat_source_count):
            y, x = self._find_open_cell()
            self._set_cell(self.heat_sources, y, x, 1)
            self._set_cell(self.terrain, y, x, Terrain.HEAT)

    def _place_gas_sources(self) -> None:
        for _ in range(self.config.gas_source_count):
            y, x = self._find_open_cell()
            self._set_cell(self.gas_sources, y, x, 1)
            self._set_cell(self.terrain, y, x, Terrain.GAS)

    def _place_victims(self) -> None:
        for _ in range(self.config.victim_count):
            y, x = self._find_open_cell(avoid_base=True)
            self._set_cell(self.victims, y, x, 1)
            self._set_cell(self.terrain, y, x, Terrain.VICTIM)
            self._victim_positions.append((y, x))

    def _find_open_cell(self, avoid_base: bool = False) -> Position:
        candidates = list(_iter_positions(self.config.height, self.config.width))
        self._shuffle(candidates)
        for y, x in candidates:
            if avoid_base and self._cell_value(self.base_station, y, x) == 1:
                continue
            if self._is_empty_cell(y, x):
                return y, x
        raise RuntimeError("could not find an empty cell for placement")

    def _region_is_free(self, y: int, x: int, height: int, width: int) -> bool:
        for yy in range(y, y + height):
            for xx in range(x, x + width):
                if not self._in_bounds(yy, xx):
                    return False
                if not self._is_empty_cell(yy, xx):
                    return False
        return True

    def _is_empty_cell(self, y: int, x: int) -> bool:
        if not self._in_bounds(y, x):
            return False
        return (
            self._cell_value(self.terrain, y, x) == Terrain.EMPTY
            and self._cell_value(self.rubble, y, x) == 0
            and self._cell_value(self.buildings, y, x) == 0
            and self._cell_value(self.walls, y, x) == 0
            and self._cell_value(self.heat_sources, y, x) == 0
            and self._cell_value(self.gas_sources, y, x) == 0
            and self._cell_value(self.victims, y, x) == 0
            and self._cell_value(self.base_station, y, x) == 0
        )

    def _set_wall(self, y: int, x: int) -> None:
        if not self._in_bounds(y, x):
            return
        if self._cell_value(self.base_station, y, x) == 1:
            return
        self._set_cell(self.walls, y, x, 1)
        self._set_cell(self.terrain, y, x, Terrain.WALL)

    def _set_cell(self, grid: object, y: int, x: int, value: int) -> None:
        if np is not None:
            grid[y, x] = value
        else:
            grid[y][x] = value

    def _cell_value(self, grid: object, y: int, x: int) -> int:
        return _to_int(grid[y, x] if np is not None else grid[y][x])

    def _count_grid(self, grid: object) -> int:
        if np is not None:
            return int(np.count_nonzero(grid))
        return sum(1 for row in grid for value in row if value)

    def _randint(self, low: int, high: int) -> int:
        high = max(low, high)
        if np is not None:
            return int(self._rng.integers(low, high + 1))
        return int(self._rng.randint(low, high))

    def _shuffle(self, values: List[Position]) -> None:
        self._rng.shuffle(values)

    def _in_bounds(self, y: int, x: int) -> bool:
        return 0 <= y < self.config.height and 0 <= x < self.config.width


__all__ = [
    "DisasterEnvironment",
    "EnvironmentConfig",
    "EnvironmentState",
    "Terrain",
]