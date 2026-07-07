"""Policy wrapper for the MARL inference controller."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .marl import MARL


@dataclass
class SharedPolicy:
    controller: MARL = field(default_factory=MARL)

    def select_forces(
        self,
        positions: Sequence[Sequence[float]],
        velocities: Sequence[Sequence[float]],
        tasks: Sequence[Sequence[float]] = (),
        shared_reward: float | None = None,
    ):
        return self.controller.steering_force(
            positions,
            velocities,
            tasks=tasks,
            shared_reward=shared_reward,
        )


__all__ = ["SharedPolicy"]