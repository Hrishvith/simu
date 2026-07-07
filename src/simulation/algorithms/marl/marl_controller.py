"""Compatibility wrapper around the MARL inference controller."""

from __future__ import annotations

from .marl import MARL, NavigationAlgorithm


class MARLController(MARL):
    """Backward-compatible alias for the MARL controller."""
    pass


__all__ = ["MARL", "MARLController", "NavigationAlgorithm"]