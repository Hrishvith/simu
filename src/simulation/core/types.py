"""Shared type aliases and lightweight data records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple


Vector2 = Tuple[float, float]
Observation = Dict[str, object]
ActionMap = Dict[str, Vector2]


@dataclass(slots=True)
class AgentSnapshot:
    agent_id: str
    position: Vector2 = (0.0, 0.0)
    velocity: Vector2 = (0.0, 0.0)
    heading: float = 0.0
    battery: float = 100.0
    rescued: bool = False


@dataclass(slots=True)
class SimulationStep:
    time: float
    reward: float = 0.0
    done: bool = False
    info: Dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class EpisodeMetrics:
    coverage: List[float] = field(default_factory=list)
    victims_found: List[int] = field(default_factory=list)
    battery: List[float] = field(default_factory=list)
    distance: List[float] = field(default_factory=list)
    messages: List[int] = field(default_factory=list)

    def snapshot(self) -> Dict[str, float]:
        return {
            "coverage": self.coverage[-1] if self.coverage else 0.0,
            "victims_found": float(self.victims_found[-1]) if self.victims_found else 0.0,
            "battery": self.battery[-1] if self.battery else 0.0,
            "distance": self.distance[-1] if self.distance else 0.0,
            "messages": float(self.messages[-1]) if self.messages else 0.0,
        }


def zero_vector() -> Vector2:
    return 0.0, 0.0


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def distance(left: Sequence[float], right: Sequence[float]) -> float:
    dx = float(left[0]) - float(right[0])
    dy = float(left[1]) - float(right[1])
    return (dx * dx + dy * dy) ** 0.5


__all__ = [
    "ActionMap",
    "AgentSnapshot",
    "EpisodeMetrics",
    "Observation",
    "SimulationStep",
    "Vector2",
    "clamp",
    "distance",
    "zero_vector",
]