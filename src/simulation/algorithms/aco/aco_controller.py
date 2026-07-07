"""
Compatibility wrapper around the ACO implementation.
This keeps older imports working while the main implementation lives in aco.py.
"""

from __future__ import annotations

from .aco import ACO, NavigationAlgorithm

# Backward-compatible alias
ACOController = ACO

__all__ = [
    "ACO",
    "ACOController",
    "NavigationAlgorithm",
]