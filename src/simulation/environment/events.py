"""Event records emitted by the simulation world."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


Vector2 = Tuple[float, float]


@dataclass(slots=True, frozen=True)
class StepEvent:
	time: float
	kind: str = "step"
	payload: Dict[str, object] = None  # type: ignore[assignment]


@dataclass(slots=True, frozen=True)
class RescueEvent:
	agent_id: str
	position: Vector2
	time: float
	kind: str = "rescue"


@dataclass(slots=True, frozen=True)
class CollisionEvent:
	agent_id: str
	position: Vector2
	time: float
	obstacle_kind: str = "obstacle"
	kind: str = "collision"


@dataclass(slots=True, frozen=True)
class CommunicationEvent:
	source_id: str
	target_id: str
	time: float
	message: str = ""
	kind: str = "communication"


__all__ = ["CommunicationEvent", "CollisionEvent", "RescueEvent", "StepEvent"]
