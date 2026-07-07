"""
boids.py

Reynolds Boids Navigation Algorithm

Used by the AI-Based Cyborg Cockroach Swarm Simulator.

This module computes steering forces only.
It does NOT update agent positions.
"""

from __future__ import annotations

import math

from abc import ABC, abstractmethod

from dataclasses import dataclass

from typing import Iterable, Sequence, Tuple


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

    if mag < 1e-8:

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


def _mean(values: Iterable[Vector2]) -> Vector2:

    sx = 0.0

    sy = 0.0

    count = 0

    for x, y in values:

        sx += x

        sy += y

        count += 1

    if count == 0:

        return (

            0.0,

            0.0,

        )

    return (

        sx / count,

        sy / count,

    )


#####################################################################
# Base Navigation Class
#####################################################################

class NavigationAlgorithm(ABC):

    @abstractmethod
    def steering_force(self, *args, **kwargs) -> Vector2:
        """
        Returns steering force.
        """
        raise NotImplementedError


#####################################################################
# Reynolds Boids
#####################################################################

@dataclass
class Boids(NavigationAlgorithm):

    #############################################################
    # Neighborhood
    #############################################################

    separation_distance: float = 25.0

    alignment_radius: float = 80.0

    cohesion_radius: float = 80.0

    #############################################################
    # Avoidance
    #############################################################

    wall_avoidance_distance: float = 40.0

    obstacle_avoidance_distance: float = 35.0

    #############################################################
    # Dynamics
    #############################################################

    max_speed: float = 4.0

    max_force: float = 1.0

    #############################################################
    # Behaviour Weights
    #############################################################

    separation_weight: float = 1.8

    alignment_weight: float = 1.0

    cohesion_weight: float = 0.8

    wall_weight: float = 2.0

    obstacle_weight: float = 2.5
    #################################################################
    # Separation
    #################################################################

    def separation(
        self,
        position: Sequence[float],
        neighbors: Iterable[Sequence[float]],
    ) -> Vector2:

        origin = _vector(position)

        steer = (0.0, 0.0)

        count = 0

        for neighbor in neighbors:

            neighbor = _vector(neighbor)

            diff = _sub(origin, neighbor)

            distance = _length(diff)

            if 0.0001 < distance < self.separation_distance:

                steer = _add(
                    steer,
                    _mul(_normalize(diff), 1.0 / distance),
                )

                count += 1

        if count == 0:

            return (0.0, 0.0)

        steer = _mul(steer, 1.0 / count)

        steer = _mul(steer, self.separation_weight)

        return _limit(
            steer,
            self.max_force,
        )


    #################################################################
    # Alignment
    #################################################################

    def alignment(
        self,
        velocity: Sequence[float],
        neighbor_velocities: Iterable[Sequence[float]],
    ) -> Vector2:

        current = _vector(velocity)

        average = _mean(
            _vector(v)
            for v in neighbor_velocities
        )

        if average == (0.0, 0.0):

            return (0.0, 0.0)

        desired = _mul(
            _normalize(average),
            self.max_speed,
        )

        steer = _sub(
            desired,
            current,
        )

        steer = _mul(
            steer,
            self.alignment_weight,
        )

        return _limit(
            steer,
            self.max_force,
        )


    #################################################################
    # Cohesion
    #################################################################

    def cohesion(
        self,
        position: Sequence[float],
        neighbors: Iterable[Sequence[float]],
    ) -> Vector2:

        origin = _vector(position)

        positions = [
            _vector(n)
            for n in neighbors
        ]

        if not positions:

            return (0.0, 0.0)

        center = _mean(positions)

        desired = _sub(
            center,
            origin,
        )

        desired = _mul(
            _normalize(desired),
            self.max_speed,
        )

        steer = _mul(
            desired,
            self.cohesion_weight,
        )

        return _limit(
            steer,
            self.max_force,
        )


    #################################################################
    # Wall Avoidance
    #################################################################

    def wall_avoidance(
        self,
        position: Sequence[float],
        walls: Iterable[Sequence[float]],
    ) -> Vector2:

        origin = _vector(position)

        steer = (0.0, 0.0)

        for wall in walls:

            wall = tuple(float(v) for v in wall)

            if len(wall) == 2:

                delta = _sub(origin, wall)

            else:

                x, y, w, h = wall[:4]

                nearest = (

                    max(x, min(origin[0], x + w)),

                    max(y, min(origin[1], y + h)),

                )

                delta = _sub(origin, nearest)

            distance = _length(delta)

            if 0.0001 < distance < self.wall_avoidance_distance:

                steer = _add(

                    steer,

                    _mul(

                        _normalize(delta),

                        1.0 / distance,

                    ),

                )

        steer = _mul(

            steer,

            self.wall_weight,

        )

        return _limit(

            steer,

            self.max_force,

        )


    #################################################################
    # Obstacle Avoidance
    #################################################################

    def obstacle_avoidance(
        self,
        position: Sequence[float],
        obstacles: Iterable[Sequence[float]],
    ) -> Vector2:

        origin = _vector(position)

        steer = (0.0, 0.0)

        for obstacle in obstacles:

            obstacle = tuple(float(v) for v in obstacle)

            if len(obstacle) == 2:

                delta = _sub(origin, obstacle)

            else:

                x, y, w, h = obstacle[:4]

                nearest = (

                    max(x, min(origin[0], x + w)),

                    max(y, min(origin[1], y + h)),

                )

                delta = _sub(origin, nearest)

            distance = _length(delta)

            if 0.0001 < distance < self.obstacle_avoidance_distance:

                steer = _add(

                    steer,

                    _mul(

                        _normalize(delta),

                        1.0 / distance,

                    ),

                )

        steer = _mul(

            steer,

            self.obstacle_weight,

        )

        return _limit(

            steer,

            self.max_force,

        )
    #################################################################
    # Speed Limiter
    #################################################################

    def speed_limiting(
        self,
        steering_force: Sequence[float],
        current_velocity: Sequence[float],
    ) -> Vector2:

        steering = _vector(steering_force)
        velocity = _vector(current_velocity)

        combined = _add(
            steering,
            velocity,
        )

        combined = _limit(
            combined,
            self.max_speed,
        )

        return _sub(
            combined,
            velocity,
        )


    #################################################################
    # Main Steering Function
    #################################################################

    def steering_force(
        self,
        position: Sequence[float],
        velocity: Sequence[float],
        neighbors: Iterable[Sequence[float]] = (),
        neighbor_velocities: Iterable[Sequence[float]] = (),
        walls: Iterable[Sequence[float]] = (),
        obstacles: Iterable[Sequence[float]] = (),
    ) -> Vector2:

        separation = self.separation(
            position,
            neighbors,
        )

        alignment = self.alignment(
            velocity,
            neighbor_velocities,
        )

        cohesion = self.cohesion(
            position,
            neighbors,
        )

        wall = self.wall_avoidance(
            position,
            walls,
        )

        obstacle = self.obstacle_avoidance(
            position,
            obstacles,
        )

        steering = (0.0, 0.0)

        steering = _add(
            steering,
            separation,
        )

        steering = _add(
            steering,
            alignment,
        )

        steering = _add(
            steering,
            cohesion,
        )

        steering = _add(
            steering,
            wall,
        )

        steering = _add(
            steering,
            obstacle,
        )

        steering = self.speed_limiting(
            steering,
            velocity,
        )

        return _limit(
            steering,
            self.max_force,
        )


    #################################################################
    # Utility
    #################################################################

    @staticmethod
    def _nearest_point_on_segment(
        point: Vector2,
        start: Vector2,
        end: Vector2,
    ) -> Vector2:

        segment = _sub(end, start)

        length_sq = (
            segment[0] * segment[0]
            + segment[1] * segment[1]
        )

        if length_sq <= 1e-8:
            return start

        t = (
            (point[0] - start[0]) * segment[0]
            + (point[1] - start[1]) * segment[1]
        ) / length_sq

        t = max(
            0.0,
            min(1.0, t),
        )

        return (
            start[0] + segment[0] * t,
            start[1] + segment[1] * t,
        )


__all__ = [
    "Boids",
    "NavigationAlgorithm",
]