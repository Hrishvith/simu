"""
boids_controller.py

Controller wrapper for the Reynolds Boids navigation algorithm.

The controller computes steering forces for every cockroach in the swarm.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from .boids import Boids

Vector2 = Tuple[float, float]


class BoidsController:
    """
    Wrapper around the Reynolds Boids algorithm.

    Runtime calls this controller to compute steering
    forces for all agents.
    """

    def __init__(self) -> None:
        self.algorithm = Boids()

    def reset(self) -> None:
        """Reset controller state (Boids is stateless)."""
        self.algorithm = Boids()

    def compute_actions(
        self,
        positions: List[Vector2],
        velocities: List[Vector2],
        walls: List[Vector2],
        obstacles: List[Vector2],
    ) -> Dict[str, Vector2]:

        actions: Dict[str, Vector2] = {}

        for i in range(len(positions)):

            neighbours = []
            neighbour_velocities = []

            for j in range(len(positions)):

                if i == j:
                    continue

                neighbours.append(positions[j])
                neighbour_velocities.append(velocities[j])

            actions[str(i)] = self.algorithm.steering_force(
                position=positions[i],
                velocity=velocities[i],
                neighbors=neighbours,
                neighbor_velocities=neighbour_velocities,
                walls=walls,
                obstacles=obstacles,
            )

        return actions


__all__ = [
    "BoidsController",
    "Boids",
]