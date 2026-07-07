"""Boids algorithm exports."""

from __future__ import annotations

from .boids import Boids, NavigationAlgorithm

BoidsController = Boids

__all__ = ["Boids", "BoidsController", "NavigationAlgorithm"]
