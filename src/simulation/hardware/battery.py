"""
battery.py

Battery model for the AI-Based Cyborg Cockroach Swarm Simulator.

This module simulates the Li-Po battery powering the cockroach backpack.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Battery:
    """
    Simple Li-Po battery model.

    Attributes
    ----------
    capacity : float
        Maximum battery percentage.

    level : float
        Current battery percentage.

    voltage : float
        Battery voltage.

    low_threshold : float
        Battery percentage below which the battery is considered low.
    """

    capacity: float = 100.0
    level: float = 100.0
    voltage: float = 3.7
    low_threshold: float = 20.0

    def consume(self, amount: float) -> None:
        """
        Consume battery energy.
        """
        if amount <= 0:
            return

        self.level = max(0.0, self.level - amount)

    def recharge(self, amount: float) -> None:
        """
        Recharge the battery.
        """
        if amount <= 0:
            return

        self.level = min(self.capacity, self.level + amount)

    def reset(self) -> None:
        """
        Restore battery to full charge.
        """
        self.level = self.capacity

    @property
    def percentage(self) -> float:
        return self.level

    @property
    def is_low(self) -> bool:
        return self.level <= self.low_threshold

    @property
    def is_empty(self) -> bool:
        return self.level <= 0.0

    def estimated_voltage(self) -> float:
        """
        Approximate Li-Po discharge curve.
        """

        return 3.2 + (self.level / self.capacity) * 1.0

    def to_dict(self) -> dict:
        return {
            "capacity": self.capacity,
            "level": self.level,
            "percentage": self.percentage,
            "voltage": self.estimated_voltage(),
            "low": self.is_low,
            "empty": self.is_empty,
        }