"""Experiment metric tracking helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from ..core.types import EpisodeMetrics


@dataclass
class MetricTracker:
    time: List[float] = field(default_factory=list)
    coverage: List[float] = field(default_factory=list)
    victims_found: List[int] = field(default_factory=list)
    battery: List[float] = field(default_factory=list)
    distance: List[float] = field(default_factory=list)
    messages: List[int] = field(default_factory=list)

    def reset(self) -> None:
        self.time.clear()
        self.coverage.clear()
        self.victims_found.clear()
        self.battery.clear()
        self.distance.clear()
        self.messages.clear()

    def record_step(
        self,
        *,
        time: float,
        coverage: float,
        victims_found: int,
        battery: float,
        distance: float,
        messages: int,
    ) -> None:
        self.time.append(float(time))
        self.coverage.append(float(coverage))
        self.victims_found.append(int(victims_found))
        self.battery.append(float(battery))
        self.distance.append(float(distance))
        self.messages.append(int(messages))

    def record_world(self, world) -> None:
        summary = world.summary()
        self.record_step(
            time=summary["time"],
            coverage=summary["coverage"],
            victims_found=int(summary["victims_found"]),
            battery=summary["battery"],
            distance=summary["distance"],
            messages=int(summary["messages"]),
        )

    def snapshot_metrics(self) -> EpisodeMetrics:
        return EpisodeMetrics(
            coverage=list(self.coverage),
            victims_found=list(self.victims_found),
            battery=list(self.battery),
            distance=list(self.distance),
            messages=list(self.messages),
        )

    def summary(self) -> Dict[str, float]:
        return self.snapshot_metrics().snapshot()


__all__ = ["MetricTracker"]