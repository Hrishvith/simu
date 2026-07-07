"""
pso.py

Particle Swarm Optimization (PSO)

Navigation algorithm for the AI-Based Cyborg Cockroach Swarm Simulator.

Each cockroach is treated as one particle.
The algorithm computes only steering forces.
The World class is responsible for updating positions.
"""

from __future__ import annotations

import math
import random

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

Vector2 = Tuple[float, float]


#####################################################################
# Vector Utilities
#####################################################################

def _vector(value: Sequence[float]) -> Vector2:
    return float(value[0]), float(value[1])


def _add(a: Vector2, b: Vector2) -> Vector2:
    return (
        a[0] + b[0],
        a[1] + b[1],
    )


def _sub(a: Vector2, b: Vector2) -> Vector2:
    return (
        a[0] - b[0],
        a[1] - b[1],
    )


def _mul(v: Vector2, scalar: float) -> Vector2:
    return (
        v[0] * scalar,
        v[1] * scalar,
    )


def _length(v: Vector2) -> float:
    return math.hypot(
        v[0],
        v[1],
    )


def _normalize(v: Vector2) -> Vector2:

    mag = _length(v)

    if mag <= 1e-8:
        return (
            0.0,
            0.0,
        )

    return (
        v[0] / mag,
        v[1] / mag,
    )


def _limit(v: Vector2, maximum: float) -> Vector2:

    mag = _length(v)

    if mag <= maximum:
        return v

    scale = maximum / mag

    return (
        v[0] * scale,
        v[1] * scale,
    )


def _distance(a: Vector2, b: Vector2) -> float:

    return _length(
        _sub(a, b)
    )


#####################################################################
# Base Navigation Algorithm
#####################################################################

class NavigationAlgorithm(ABC):
    """
    Base class for navigation algorithms.
    """

    @abstractmethod
    def steering_force(self, *args, **kwargs) -> Vector2:
        raise NotImplementedError


#####################################################################
# Particle Swarm Optimization
#####################################################################

@dataclass
class PSO(NavigationAlgorithm):
    """
    Particle Swarm Optimization controller.

    One instance controls one cockroach.
    """

    #############################################################
    # PSO Parameters
    #############################################################

    inertia: float = 0.72

    cognitive_weight: float = 1.49

    social_weight: float = 1.49

    #############################################################
    # Motion Constraints
    #############################################################

    max_speed: float = 4.0

    max_force: float = 1.0

    #############################################################
    # Particle Memory
    #############################################################

    personal_best: Optional[Vector2] = None

    global_best: Optional[Vector2] = None

    velocity: Vector2 = field(
        default_factory=lambda: (0.0, 0.0)
    )

    personal_best_score: float = float("inf")

    rng: random.Random = field(
        default_factory=random.Random
    )
    #################################################################
    # Update Personal Best
    #################################################################

    def update_personal_best(
        self,
        position: Sequence[float],
        score: float,
    ) -> None:

        position = _vector(position)

        if self.personal_best is None:

            self.personal_best = position
            self.personal_best_score = float(score)
            return

        if score < self.personal_best_score:

            self.personal_best = position
            self.personal_best_score = float(score)

    #################################################################
    # Update Global Best
    #################################################################

    def update_global_best(
        self,
        position: Sequence[float],
    ) -> None:

        self.global_best = _vector(position)

    #################################################################
    # Main PSO Steering
    #################################################################

    def steering_force(
        self,
        position: Sequence[float],
        velocity: Sequence[float],
        score: float = float("inf"),
        global_best: Optional[Sequence[float]] = None,
    ) -> Vector2:

        current_position = _vector(position)

        current_velocity = _vector(velocity)

        self.velocity = current_velocity

        #############################################################
        # Update Best Positions
        #############################################################

        self.update_personal_best(
            current_position,
            score,
        )

        if global_best is not None:
            self.global_best = _vector(global_best)

        if self.personal_best is None:
            self.personal_best = current_position

        if self.global_best is None:
            self.global_best = current_position

        #############################################################
        # Random Numbers
        #############################################################

        r1 = self.rng.random()

        r2 = self.rng.random()

        #############################################################
        # Inertia
        #############################################################

        inertia_component = _mul(
            self.velocity,
            self.inertia,
        )

        #############################################################
        # Cognitive Component
        #############################################################

        cognitive_component = _mul(
            _sub(
                self.personal_best,
                current_position,
            ),
            self.cognitive_weight * r1,
        )

        #############################################################
        # Social Component
        #############################################################

        social_component = _mul(
            _sub(
                self.global_best,
                current_position,
            ),
            self.social_weight * r2,
        )

        #############################################################
        # Combine
        #############################################################

        steering = (
            inertia_component[0]
            + cognitive_component[0]
            + social_component[0],

            inertia_component[1]
            + cognitive_component[1]
            + social_component[1],
        )

        #############################################################
        # Normalize
        #############################################################

        steering = _normalize(steering)

        steering = _mul(
            steering,
            self.max_force,
        )

        #############################################################
        # Update Internal Velocity
        #############################################################

        self.velocity = _add(
            current_velocity,
            steering,
        )

        self.velocity = _limit(
            self.velocity,
            self.max_speed,
        )

        return steering
    #################################################################
    # Reset Particle
    #################################################################

    def reset(self) -> None:
        """
        Reset the particle's transient state.
        """

        self.velocity = (0.0, 0.0)

        self.personal_best = None

        self.global_best = None

        self.personal_best_score = float("inf")

        self.rng.seed()


    #################################################################
    # Distance to Personal Best
    #################################################################

    def distance_to_personal_best(
        self,
        position: Sequence[float],
    ) -> float:

        if self.personal_best is None:
            return float("inf")

        return _distance(
            _vector(position),
            self.personal_best,
        )


    #################################################################
    # Distance to Global Best
    #################################################################

    def distance_to_global_best(
        self,
        position: Sequence[float],
    ) -> float:

        if self.global_best is None:
            return float("inf")

        return _distance(
            _vector(position),
            self.global_best,
        )


    #################################################################
    # Export State
    #################################################################

    def as_dict(self) -> dict:

        return {

            "velocity": self.velocity,

            "personal_best": self.personal_best,

            "global_best": self.global_best,

            "personal_best_score": self.personal_best_score,

            "inertia": self.inertia,

            "cognitive_weight": self.cognitive_weight,

            "social_weight": self.social_weight,

            "max_speed": self.max_speed,

            "max_force": self.max_force,

        }


#####################################################################
# Module Exports
#####################################################################

__all__ = [
    "NavigationAlgorithm",
    "PSO",
]