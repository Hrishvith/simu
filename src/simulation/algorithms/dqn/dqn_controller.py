"""Compatibility wrapper around the DQN inference policy."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Sequence, Tuple

from .dqn import DQNInference

Vector2 = Tuple[float, float]


@dataclass
class DQNController:
    """High-level wrapper around the inference-only DQN model."""

    model: DQNInference = field(default_factory=DQNInference)

    def predict(
        self,
        thermal: float,
        gas: float,
        battery: float,
        obstacle_distance: float,
    ) -> Vector2:
        return self.model.predict(thermal, gas, battery, obstacle_distance)

    def steering_force(self, inputs: Sequence[float]) -> Vector2:
        return self.model.steering_force(inputs)

    def set_weights(self, weights: Dict[str, object]) -> None:
        self.model.set_weights(weights)

    def load_weights(self, path: str) -> None:
        self.model.load_weights(path)

    def save_weights(self, path: str) -> None:
        self.model.save_weights(path)

    def reset(self) -> None:
        """Kept for compatibility with other controllers."""
        return None

    def snapshot(self) -> Dict[str, object]:
        return self.model.snapshot()


__all__ = ["DQNController"]