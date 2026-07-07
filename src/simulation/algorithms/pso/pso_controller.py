"""
pso_controller.py

Controller wrapper for Particle Swarm Optimization (PSO).

This controller manages one PSO particle per cockroach and returns
steering forces for the whole swarm.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from .pso import PSO

Vector2 = Tuple[float, float]


class PSOController:
    """
    Swarm-level PSO controller.

    Keeps one PSO instance per cockroach.
    Each PSO object stores:
    - personal best
    - global best
    - particle velocity
    """

    def __init__(self) -> None:
        self.particles: Dict[str, PSO] = {}

    def reset(self) -> None:
        """Reset all particles."""
        self.particles.clear()

    def _get_particle(self, agent_id: str) -> PSO:
        """Create particle if it does not already exist."""
        if agent_id not in self.particles:
            self.particles[agent_id] = PSO()
        return self.particles[agent_id]

    def compute_actions(
        self,
        positions: List[Vector2],
        velocities: List[Vector2],
        targets: List[Vector2],
        base_position: Vector2,
    ) -> Dict[str, Vector2]:
        """
        Compute PSO steering force for each cockroach.

        Parameters
        ----------
        positions:
            Current positions of all cockroaches.
        velocities:
            Current velocities of all cockroaches.
        targets:
            Victim positions or task locations.
        base_position:
            Rescue base / fallback target.

        Returns
        -------
        dict
            Mapping of agent_id -> steering force
        """

        actions: Dict[str, Vector2] = {}

        # If no victims/tasks are visible, use base as fallback
        if not targets:
            targets = [base_position]

        # Global best = closest target to any cockroach
        global_best = self._compute_global_best(
            positions,
            targets,
            base_position,
        )

        for i, position in enumerate(positions):
            agent_id = str(i)

            particle = self._get_particle(agent_id)

            # score = distance to nearest target
            score = self._nearest_distance(
                position,
                targets,
            )

            force = particle.steering_force(
                position=position,
                velocity=velocities[i],
                score=score,
                global_best=global_best,
            )

            actions[agent_id] = force

        return actions

    def _compute_global_best(
        self,
        positions: List[Vector2],
        targets: List[Vector2],
        base_position: Vector2,
    ) -> Vector2:
        """
        Global best = target that is nearest to at least one cockroach.
        """
        if not targets:
            return base_position

        best_target = targets[0]
        best_score = float("inf")

        for target in targets:
            for position in positions:
                score = self._distance(position, target)
                if score < best_score:
                    best_score = score
                    best_target = target

        return best_target

    def _nearest_distance(
        self,
        position: Vector2,
        targets: List[Vector2],
    ) -> float:
        """Distance from current cockroach to nearest target."""
        if not targets:
            return float("inf")

        return min(
            self._distance(position, target)
            for target in targets
        )

    @staticmethod
    def _distance(a: Vector2, b: Vector2) -> float:
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


__all__ = [
    "PSOController",
    "PSO",
]