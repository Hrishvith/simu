"""Inference-only Deep Q Network controller.

This module does not implement training. It exposes a small feed-forward model
with placeholder weights that can be replaced later, and it returns a 2D
steering force from the inputs:
- thermal
- gas
- battery
- obstacle distance
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from config import DEFAULT_CONFIG


Vector2 = Tuple[float, float]


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _vector(value: Sequence[float]) -> Vector2:
    x, y = value
    return float(x), float(y)


def _tanh(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)


def _normalize_features(thermal: float, gas: float, battery: float, obstacle_distance: float) -> np.ndarray:
    thermal_range = float(DEFAULT_CONFIG.sensor_ranges["thermal"])
    gas_range = float(DEFAULT_CONFIG.sensor_ranges["gas"])
    proximity_range = float(DEFAULT_CONFIG.sensor_ranges["proximity"])
    battery_capacity = float(DEFAULT_CONFIG.battery_capacity)

    thermal_norm = _clamp(float(thermal) / thermal_range, 0.0, 1.0)
    gas_norm = _clamp(float(gas) / gas_range, 0.0, 1.0)
    battery_norm = _clamp(float(battery) / battery_capacity, 0.0, 1.0)
    obstacle_norm = _clamp(float(obstacle_distance) / proximity_range, 0.0, 1.0)
    return np.asarray([thermal_norm, gas_norm, battery_norm, obstacle_norm], dtype=float)


@dataclass
class DQNInference:
    """Inference-only DQN policy with replaceable placeholder weights."""

    input_size: int = 4
    hidden_size: int = 8
    output_size: int = 2
    max_force: float = float(DEFAULT_CONFIG.maximum_speed)
    weights: Dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.weights:
            self.weights = self._create_placeholder_weights()
        self._validate_weights(self.weights)

    def _create_placeholder_weights(self) -> Dict[str, np.ndarray]:
        """Create deterministic placeholder weights that can be replaced later."""

        layer1 = np.array(
            [
                [0.90, -0.35, -0.10, -0.25],
                [-0.25, 0.85, -0.10, -0.15],
                [0.35, 0.25, 0.70, -0.40],
                [-0.10, -0.15, 0.20, 0.75],
                [0.40, 0.15, 0.10, -0.20],
                [-0.30, 0.20, 0.35, 0.15],
                [0.15, -0.10, 0.25, 0.55],
                [-0.20, 0.30, -0.15, 0.45],
            ],
            dtype=float,
        )
        bias1 = np.array([0.05, -0.02, 0.03, 0.01, 0.00, 0.04, -0.01, 0.02], dtype=float)
        layer2 = np.array(
            [
                [0.65, -0.15, 0.20, -0.30, 0.40, 0.10, -0.25, 0.15],
                [-0.20, 0.60, 0.35, 0.10, -0.15, 0.25, 0.20, -0.30],
            ],
            dtype=float,
        )
        bias2 = np.array([0.0, 0.0], dtype=float)
        return {"layer1": layer1, "bias1": bias1, "layer2": layer2, "bias2": bias2}

    def _validate_weights(self, weights: Dict[str, np.ndarray]) -> None:
        expected_shapes = {
            "layer1": (self.hidden_size, self.input_size),
            "bias1": (self.hidden_size,),
            "layer2": (self.output_size, self.hidden_size),
            "bias2": (self.output_size,),
        }
        for name, shape in expected_shapes.items():
            if name not in weights:
                raise ValueError(f"missing weight array: {name}")
            if tuple(weights[name].shape) != shape:
                raise ValueError(f"invalid shape for {name}: expected {shape}, got {weights[name].shape}")

    def set_weights(self, weights: Dict[str, Sequence[Sequence[float]] | Sequence[float]]) -> None:
        """Replace the placeholder weights with externally supplied values."""

        converted = {name: np.asarray(value, dtype=float) for name, value in weights.items()}
        self._validate_weights(converted)
        self.weights = converted

    def load_weights(self, path: str | Path) -> None:
        """Load weights from a NumPy ``.npz`` file."""

        data = np.load(Path(path), allow_pickle=False)
        loaded = {key: data[key] for key in data.files}
        self._validate_weights(loaded)
        self.weights = loaded

    def save_weights(self, path: str | Path) -> None:
        """Persist the current weights to a NumPy ``.npz`` file."""

        np.savez(Path(path), **self.weights)

    def predict(self, thermal: float, gas: float, battery: float, obstacle_distance: float) -> Vector2:
        """Run inference and return a steering-force vector."""

        features = _normalize_features(thermal, gas, battery, obstacle_distance)
        hidden = _tanh(self.weights["layer1"] @ features + self.weights["bias1"])
        output = self.weights["layer2"] @ hidden + self.weights["bias2"]
        output = np.tanh(output)
        force = output * self.max_force
        return float(force[0]), float(force[1])

    def steering_force(self, inputs: Sequence[float]) -> Vector2:
        """Convenience wrapper that accepts a 4-value input sequence."""

        thermal, gas, battery, obstacle_distance = inputs
        return self.predict(thermal, gas, battery, obstacle_distance)

    def snapshot(self) -> Dict[str, object]:
        """Return metadata about the inference model."""

        return {
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "output_size": self.output_size,
            "max_force": self.max_force,
            "weights": {name: array.copy() for name, array in self.weights.items()},
        }


__all__ = ["DQNInference"]