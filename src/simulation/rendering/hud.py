"""Heads-up display helpers that wrap the dashboard module."""

from __future__ import annotations

from .dashboard import Dashboard, DashboardState

HUD = Dashboard

__all__ = ["Dashboard", "DashboardState", "HUD"]
