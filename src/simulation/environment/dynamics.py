"""
dynamics.py

Physics helpers for the AI-Based Cyborg Cockroach Swarm Simulator.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

from ..core.types import Vector2, clamp, distance as vector_distance


# ==========================================================
# Utilities
# ==========================================================

def _vector(value: Sequence[float]) -> Vector2:
    return float(value[0]), float(value[1])


# ==========================================================
# Speed Limiter
# ==========================================================

def limit_speed(
    velocity: Sequence[float],
    max_speed: float,
) -> Vector2:

    vx, vy = _vector(velocity)

    speed = math.hypot(vx, vy)

    if speed <= max_speed or speed < 1e-9:
        return (vx, vy)

    scale = max_speed / speed

    return (
        vx * scale,
        vy * scale,
    )


# ==========================================================
# Physics Update
# ==========================================================

def apply_force(
    position: Sequence[float],
    velocity: Sequence[float],
    force: Sequence[float],
    dt: float,
    max_speed: float,
):

    px, py = _vector(position)

    vx, vy = _vector(velocity)

    fx, fy = _vector(force)

    vx += fx * dt
    vy += fy * dt

    vx, vy = limit_speed(
        (vx, vy),
        max_speed,
    )

    px += vx * dt
    py += vy * dt

    return (
        (px, py),
        (vx, vy),
    )


# ==========================================================
# Position Clamp
# ==========================================================

def clamp_position(
    position: Sequence[float],
    width: float,
    height: float,
) -> Vector2:

    px, py = _vector(position)

    return (

        clamp(px, 0.0, width - 1),

        clamp(py, 0.0, height - 1),

    )


# ==========================================================
# Distance
# ==========================================================

def distance(
    left: Sequence[float],
    right: Sequence[float],
) -> float:

    return vector_distance(left, right)


# ==========================================================
# Unit Direction
# ==========================================================

def normalize(
    vector: Sequence[float],
) -> Vector2:

    vx, vy = _vector(vector)

    mag = math.hypot(vx, vy)

    if mag < 1e-9:
        return (0.0, 0.0)

    return (

        vx / mag,

        vy / mag,

    )


# ==========================================================
# Steering Force
# ==========================================================

def steering_force(
    current_velocity: Sequence[float],
    desired_velocity: Sequence[float],
    max_force: float,
):

    cvx, cvy = _vector(current_velocity)

    dvx, dvy = _vector(desired_velocity)

    fx = dvx - cvx

    fy = dvy - cvy

    magnitude = math.hypot(fx, fy)

    if magnitude > max_force:

        scale = max_force / magnitude

        fx *= scale

        fy *= scale

    return (

        fx,

        fy,

    )


# ==========================================================
# Heading
# ==========================================================

def heading(
    velocity: Sequence[float],
) -> float:

    vx, vy = _vector(velocity)

    if abs(vx) < 1e-9 and abs(vy) < 1e-9:
        return 0.0

    return math.atan2(vy, vx)


__all__ = [

    "apply_force",

    "limit_speed",

    "clamp_position",

    "distance",

    "normalize",

    "steering_force",

    "heading",

]