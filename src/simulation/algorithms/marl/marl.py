"""Inference-only multi-agent reinforcement learning controller.

This module provides a lightweight framework for coordinating up to 10
cockroach agents. It exposes shared-reward bookkeeping, a communication graph,
task allocation, and per-agent steering-force outputs without any training code.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


Vector2 = Tuple[float, float]


def _vector(value: Sequence[float]) -> Vector2:
    x, y = value
    return float(x), float(y)


def _add(left: Vector2, right: Vector2) -> Vector2:
    return left[0] + right[0], left[1] + right[1]


def _sub(left: Vector2, right: Vector2) -> Vector2:
    return left[0] - right[0], left[1] - right[1]


def _mul(value: Vector2, scalar: float) -> Vector2:
    return value[0] * scalar, value[1] * scalar


def _length(value: Vector2) -> float:
    return math.hypot(value[0], value[1])


def _normalize(value: Vector2) -> Vector2:
    magnitude = _length(value)
    if magnitude <= 1e-12:
        return 0.0, 0.0
    return value[0] / magnitude, value[1] / magnitude


def _limit(value: Vector2, max_magnitude: float) -> Vector2:
    magnitude = _length(value)
    if magnitude <= max_magnitude or magnitude <= 1e-12:
        return value
    scale = max_magnitude / magnitude
    return value[0] * scale, value[1] * scale


class NavigationAlgorithm(ABC):
    """Base class for algorithms that emit steering forces."""

    @abstractmethod
    def steering_force(self, *args, **kwargs):
        raise NotImplementedError


@dataclass
class MARL(NavigationAlgorithm):
    """Inference-only multi-agent controller for up to 10 cockroaches."""

    max_agents: int = 10
    communication_range: float = 180.0
    max_force: float = 1.0
    max_speed: float = 4.0
    shared_reward: float = 0.0
    task_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "rescue": 1.4,
            "coverage": 0.8,
            "communication": 0.4,
            "exploration": 0.6,
        }
    )

    def update_shared_reward(self, reward: float) -> None:
        """Store the latest team-wide reward signal."""

        self.shared_reward = float(reward)

    def communication_graph(self, positions: Sequence[Sequence[float]]) -> List[List[int]]:
        """Build an adjacency matrix using communication range as the threshold."""

        limited_positions = [
            _vector(position)
            for position in positions[: self.max_agents]
        ]
        count = len(limited_positions)
        graph = [[0 for _ in range(count)] for _ in range(count)]
        for i in range(count):
            for j in range(i + 1, count):
                if _length(_sub(limited_positions[i], limited_positions[j])) <= self.communication_range:
                    graph[i][j] = 1
                    graph[j][i] = 1
        return graph

    def task_allocation(
        self,
        positions: Sequence[Sequence[float]],
        tasks: Sequence[Sequence[float]],
    ) -> Dict[int, Optional[int]]:
        """Assign each agent to the nearest task using a greedy deterministic rule."""

        agent_positions = [_vector(position) for position in positions[: self.max_agents]]
        task_positions = [_vector(task) for task in tasks]
        assignments: Dict[int, Optional[int]] = {index: None for index in range(len(agent_positions))}
        taken_tasks: set[int] = set()

        for agent_index, agent_position in enumerate(agent_positions):
            best_task_index: Optional[int] = None
            best_distance = float("inf")
            for task_index, task_position in enumerate(task_positions):
                if task_index in taken_tasks:
                    continue
                distance = _length(_sub(agent_position, task_position))
                if distance < best_distance:
                    best_distance = distance
                    best_task_index = task_index
            if best_task_index is not None:
                assignments[agent_index] = best_task_index
                taken_tasks.add(best_task_index)

        return assignments

    def steering_force(
        self,
        positions: Sequence[Sequence[float]],
        velocities: Sequence[Sequence[float]],
        tasks: Sequence[Sequence[float]] = (),
        shared_reward: Optional[float] = None,
    ) -> List[Vector2]:
        """Return a steering-force vector for each cockroach."""

        if shared_reward is not None:
            self.update_shared_reward(shared_reward)

        limited_positions = [_vector(position) for position in positions[: self.max_agents]]
        limited_velocities = [_vector(velocity) for velocity in velocities[: self.max_agents]]
        agent_count = min(len(limited_positions), len(limited_velocities), self.max_agents)

        graph = self.communication_graph(limited_positions)
        assignments = self.task_allocation(limited_positions, tasks)
        task_positions = [_vector(task) for task in tasks]

        forces: List[Vector2] = []
        for index in range(agent_count):
            position = limited_positions[index]
            velocity = limited_velocities[index]

            task_force = self._task_force(position, velocity, assignments.get(index), task_positions)
            consensus_force = self._consensus_force(index, graph, limited_positions, limited_velocities)
            reward_force = self._reward_bias(velocity)

            combined = (0.0, 0.0)
            combined = _add(combined, task_force)
            combined = _add(combined, consensus_force)
            combined = _add(combined, reward_force)
            combined = _limit(combined, self.max_force)
            combined = self._limit_with_velocity(combined, velocity)
            forces.append(_limit(combined, self.max_force))

        while len(forces) < self.max_agents:
            forces.append((0.0, 0.0))

        return forces

    def _task_force(
        self,
        position: Vector2,
        velocity: Vector2,
        task_index: Optional[int],
        task_positions: Sequence[Vector2],
    ) -> Vector2:
        if task_index is None or task_index >= len(task_positions):
            return self._exploration_force(position, velocity)

        target = task_positions[task_index]
        desired = _sub(target, position)
        return _limit(_mul(_normalize(desired), self.task_weights["rescue"]), self.max_force)

    def _consensus_force(
        self,
        agent_index: int,
        graph: Sequence[Sequence[int]],
        positions: Sequence[Vector2],
        velocities: Sequence[Vector2],
    ) -> Vector2:
        neighbors = [neighbor_index for neighbor_index, connected in enumerate(graph[agent_index]) if connected]
        if not neighbors:
            return (0.0, 0.0)

        neighbor_positions = [positions[neighbor_index] for neighbor_index in neighbors]
        neighbor_velocities = [velocities[neighbor_index] for neighbor_index in neighbors]

        center = self._mean(neighbor_positions)
        average_velocity = self._mean(neighbor_velocities)

        cohesion = _limit(_mul(_normalize(_sub(center, positions[agent_index])), 0.5), self.max_force)
        alignment = _limit(_mul(_normalize(average_velocity), 0.5), self.max_force)
        return _add(cohesion, alignment)

    def _reward_bias(self, velocity: Vector2) -> Vector2:
        if abs(self.shared_reward) <= 1e-12:
            return (0.0, 0.0)
        direction = _normalize(velocity)
        if direction == (0.0, 0.0):
            direction = (1.0, 0.0)
        return _limit(_mul(direction, self.task_weights["communication"] * self.shared_reward), self.max_force)

    def _exploration_force(self, position: Vector2, velocity: Vector2) -> Vector2:
        if velocity == (0.0, 0.0):
            return _limit((self.task_weights["exploration"], 0.0), self.max_force)
        perp = (-velocity[1], velocity[0])
        return _limit(_mul(_normalize(perp), self.task_weights["exploration"]), self.max_force)

    def _limit_with_velocity(self, steering: Vector2, velocity: Vector2) -> Vector2:
        combined = _add(velocity, steering)
        combined = _limit(combined, self.max_speed)
        return _sub(combined, velocity)

    @staticmethod
    def _mean(vectors: Iterable[Vector2]) -> Vector2:
        total_x = 0.0
        total_y = 0.0
        count = 0
        for x, y in vectors:
            total_x += x
            total_y += y
            count += 1
        if count == 0:
            return 0.0, 0.0
        return total_x / count, total_y / count

    def snapshot(self) -> Dict[str, object]:
        """Return a small view of the current inference state."""

        return {
            "max_agents": self.max_agents,
            "communication_range": self.communication_range,
            "shared_reward": self.shared_reward,
            "task_weights": dict(self.task_weights),
        }


__all__ = ["MARL", "NavigationAlgorithm"]