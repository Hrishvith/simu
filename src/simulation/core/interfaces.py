"""Shared interfaces for environments, algorithms, and renderers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Mapping, Protocol

from .types import ActionMap, Observation, Vector2


class EnvironmentInterface(Protocol):
    def reset(self, seed: int | None = None) -> Any: ...
    def step(self, actions: Mapping[str, Vector2] | None = None) -> Any: ...
    def get_observation(self) -> Observation: ...
    def is_done(self) -> bool: ...


class NavigationInterface(ABC):
    @abstractmethod
    def steering_force(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


class RendererInterface(Protocol):
    def draw(self, world: Any) -> Any: ...


__all__ = [
    "ActionMap",
    "EnvironmentInterface",
    "NavigationInterface",
    "Observation",
    "RendererInterface",
    "Vector2",
]