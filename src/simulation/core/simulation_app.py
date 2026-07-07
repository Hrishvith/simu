"""High-level simulation orchestration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from ..analysis.metrics import MetricTracker
from ..environment.world import World
from .types import EpisodeMetrics


@dataclass
class SimulationApp:
    world: World = field(default_factory=World)
    metrics: MetricTracker = field(default_factory=MetricTracker)
    algorithm_name: str = "Boids"
    steps_run: int = 0

    def reset(self, seed: int | None = None, agent_count: int = 10) -> Any:
        self.steps_run = 0
        self.metrics.reset()
        return self.world.reset(seed=seed, agent_count=agent_count)

    def step(self, actions: Mapping[str, tuple[float, float]] | None = None) -> Any:
        state, reward, done, info = self.world.step(actions or {})
        self.steps_run += 1
        self.metrics.record_world(self.world)
        return state, reward, done, info

    def run_episode(
        self,
        steps: int = 250,
        actions: Mapping[str, tuple[float, float]] | None = None,
    ) -> EpisodeMetrics:
        self.reset(agent_count=max(len(self.world.agents), 10))
        for _ in range(steps):
            _, _, done, _ = self.step(actions)
            if done:
                break
        return self.metrics.snapshot_metrics()


__all__ = ["SimulationApp"]