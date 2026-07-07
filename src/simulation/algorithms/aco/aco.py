"""
aco.py

Ant Colony Optimization controller for cockroach swarm navigation.

This implementation maintains a pheromone grid and generates steering
forces that combine:
1. pheromone trail following
2. target attraction
3. exploration bias

It is designed to work with the simulator runtime where each cockroach
receives a force vector every simulation step.
"""

from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]


Vector2 = Tuple[float, float]


def _vector(value: Sequence[float]) -> Vector2:
    return float(value[0]), float(value[1])


def _add(a: Vector2, b: Vector2) -> Vector2:
    return a[0] + b[0], a[1] + b[1]


def _sub(a: Vector2, b: Vector2) -> Vector2:
    return a[0] - b[0], a[1] - b[1]


def _mul(v: Vector2, s: float) -> Vector2:
    return v[0] * s, v[1] * s


def _length(v: Vector2) -> float:
    return math.hypot(v[0], v[1])


def _normalize(v: Vector2) -> Vector2:
    mag = _length(v)
    if mag <= 1e-12:
        return 0.0, 0.0
    return v[0] / mag, v[1] / mag


def _limit(v: Vector2, max_magnitude: float) -> Vector2:
    mag = _length(v)
    if mag <= max_magnitude or mag <= 1e-12:
        return v
    scale = max_magnitude / mag
    return v[0] * scale, v[1] * scale


class NavigationAlgorithm(ABC):
    """Base class for algorithms that return steering forces."""

    @abstractmethod
    def steering_force(self, *args, **kwargs) -> Vector2:
        raise NotImplementedError


@dataclass
class ACO(NavigationAlgorithm):
    """
    Ant Colony Optimization controller.

    The pheromone field acts as a shared memory of explored routes.
    Agents can:
    - deposit pheromone
    - follow strong trails
    - move toward visible targets
    - explore when no trail exists
    """

    grid_width: int = 128
    grid_height: int = 72

    pheromone_decay: float = 0.02
    pheromone_deposit_amount: float = 1.0
    deposit_radius: int = 2

    trail_weight: float = 1.4
    target_weight: float = 1.2
    exploration_weight: float = 0.35

    max_force: float = 1.0
    max_speed: float = 4.0

    rng_seed: Optional[int] = None
    pheromone_grid: object = field(init=False)

    def __post_init__(self) -> None:
        if np is not None:
            self.pheromone_grid = np.zeros(
                (self.grid_height, self.grid_width),
                dtype=float,
            )
            self._rng = np.random.default_rng(self.rng_seed)
        else:
            self.pheromone_grid = [
                [0.0 for _ in range(self.grid_width)]
                for _ in range(self.grid_height)
            ]
            self._rng = random.Random(self.rng_seed)
    #################################################################
    # Pheromone Evaporation
    #################################################################

    def evaporate(
        self,
        amount: Optional[float] = None,
    ) -> None:
        """
        Decay pheromone values over time.
        """

        decay = self.pheromone_decay if amount is None else float(amount)
        decay = max(0.0, min(1.0, decay))

        if np is not None:
            self.pheromone_grid *= (1.0 - decay)
        else:
            for y in range(self.grid_height):
                for x in range(self.grid_width):
                    self.pheromone_grid[y][x] *= (1.0 - decay)

    #################################################################
    # Pheromone Deposit
    #################################################################

    def deposit(
        self,
        path: Iterable[Sequence[float]],
        amount: Optional[float] = None,
    ) -> None:
        """
        Deposit pheromone along a set of positions.
        """

        deposit_amount = (
            self.pheromone_deposit_amount
            if amount is None
            else float(amount)
        )

        for point in path:
            gx, gy = self._to_grid(point)
            self._add_pheromone_blob(
                gx,
                gy,
                deposit_amount,
            )

    #################################################################
    # Deposit Local Pheromone Blob
    #################################################################

    def _add_pheromone_blob(
        self,
        gx: int,
        gy: int,
        amount: float,
    ) -> None:
        """
        Deposit a small pheromone blob around a grid cell.
        """

        radius = max(0, int(self.deposit_radius))

        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):

                px = gx + dx
                py = gy + dy

                if not (0 <= px < self.grid_width and 0 <= py < self.grid_height):
                    continue

                distance = math.hypot(dx, dy)

                influence = max(
                    0.0,
                    1.0 - distance / (radius + 1.0),
                )

                if influence <= 0.0:
                    continue

                current = self._pheromone_at(px, py)

                self._set_pheromone(
                    px,
                    py,
                    current + amount * influence,
                )

    #################################################################
    # Grid Conversion
    #################################################################

    def _to_grid(
        self,
        position: Sequence[float],
    ) -> Tuple[int, int]:
        """
        Convert world position to pheromone grid indices.
        """

        x, y = _vector(position)

        gx = max(
            0,
            min(self.grid_width - 1, int(round(x))),
        )

        gy = max(
            0,
            min(self.grid_height - 1, int(round(y))),
        )

        return gx, gy

    #################################################################
    # Read Pheromone
    #################################################################

    def _pheromone_at(
        self,
        x: int,
        y: int,
    ) -> float:

        if np is not None:
            return float(self.pheromone_grid[y, x])

        return float(self.pheromone_grid[y][x])

    #################################################################
    # Write Pheromone
    #################################################################

    def _set_pheromone(
        self,
        x: int,
        y: int,
        value: float,
    ) -> None:

        if np is not None:
            self.pheromone_grid[y, x] = float(value)
        else:
            self.pheromone_grid[y][x] = float(value)
    def steering_force(
        self,
        position: Sequence[float],
        velocity: Sequence[float] = (0.0, 0.0),
        path: Optional[Iterable[Sequence[float]]] = None,
    ) -> Vector2:
        """
        Return the combined ACO steering force.
        External world/controller applies this force to the cockroach.
        """

        self.evaporate()

        if path is not None:
            self.deposit(path)

        trail_force = self.trail_following(position)
        exploration_force = self._exploration_bias(position, velocity)

        combined = _add(trail_force, exploration_force)
        combined = self._limit_with_velocity(combined, velocity)

        return _limit(combined, self.max_force)

    def reset(self) -> None:
        """Clear the pheromone grid."""
        if np is not None:
            self.pheromone_grid.fill(0.0)
        else:
            for y in range(self.grid_height):
                for x in range(self.grid_width):
                    self.pheromone_grid[y][x] = 0.0

    def pheromone_snapshot(self) -> object:
        """Return a copy of the pheromone grid."""
        if np is not None:
            return self.pheromone_grid.copy()
        return [row[:] for row in self.pheromone_grid]
    def _add_pheromone_blob(self, x: int, y: int, amount: float) -> None:
        radius = max(0, int(self.deposit_radius))

        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                distance = math.hypot(dx, dy)
                influence = max(0.0, 1.0 - distance / (radius + 1.0))

                if influence <= 0.0:
                    continue

                px = x + dx
                py = y + dy

                if 0 <= px < self.grid_width and 0 <= py < self.grid_height:
                    current = self._pheromone_at(px, py)
                    self._set_pheromone(px, py, current + amount * influence)

    def _pheromone_gradient(self, x: int, y: int) -> Vector2:
        left = self._pheromone_at(x - 1, y) if x > 0 else self._pheromone_at(x, y)
        right = self._pheromone_at(x + 1, y) if x < self.grid_width - 1 else self._pheromone_at(x, y)
        up = self._pheromone_at(x, y - 1) if y > 0 else self._pheromone_at(x, y)
        down = self._pheromone_at(x, y + 1) if y < self.grid_height - 1 else self._pheromone_at(x, y)

        return right - left, down - up

    def _exploration_bias(
        self,
        position: Sequence[float],
        velocity: Sequence[float],
    ) -> Vector2:
        current_velocity = _vector(velocity)

        if current_velocity == (0.0, 0.0):
            angle = float(self._rng.uniform(0.0, 2.0 * math.pi))
            return (
                math.cos(angle) * self.exploration_weight,
                math.sin(angle) * self.exploration_weight,
            )

        perp = (-current_velocity[1], current_velocity[0])
        return _limit(
            _mul(_normalize(perp), self.exploration_weight),
            self.max_force,
        )

    def _limit_with_velocity(
        self,
        steering: Vector2,
        velocity: Sequence[float],
    ) -> Vector2:
        combined = _add(_vector(velocity), steering)
        combined = _limit(combined, self.max_speed)
        return _sub(combined, _vector(velocity))

    def _to_grid(self, position: Sequence[float]) -> Tuple[int, int]:
        x, y = _vector(position)
        gx = max(0, min(self.grid_width - 1, int(round(x))))
        gy = max(0, min(self.grid_height - 1, int(round(y))))
        return gx, gy

    def _pheromone_at(self, x: int, y: int) -> float:
        if np is not None:
            return float(self.pheromone_grid[y, x])
        return float(self.pheromone_grid[y][x])

    def _set_pheromone(self, x: int, y: int, value: float) -> None:
        if np is not None:
            self.pheromone_grid[y, x] = value
        else:
            self.pheromone_grid[y][x] = value

    def summary(self) -> dict:
        """Return compact pheromone statistics."""
        if np is not None:
            total = float(np.sum(self.pheromone_grid))
            maximum = float(np.max(self.pheromone_grid))
        else:
            total = sum(sum(row) for row in self.pheromone_grid)
            maximum = max(max(row) for row in self.pheromone_grid) if self.pheromone_grid else 0.0

        return {
            "total": total,
            "maximum": maximum,
            "width": self.grid_width,
            "height": self.grid_height,
        }