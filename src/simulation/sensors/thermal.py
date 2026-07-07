"""
thermal.py

Thermal sensor simulation (MLX90640) for the cyborg cockroach.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math


@dataclass
class ThermalSensor:
    """
    Simulated MLX90640 thermal sensor.

    Measures nearby heat sources such as survivors or fires.
    """

    detection_range: float = 25.0

    field_of_view: float = 55.0

    temperature: float = 25.0

    hotspot_detected: bool = False

    hotspot_position: Tuple[float, float] | None = None

    # -----------------------------------------------------

    def update(
        self,
        sensor_position: Tuple[float, float],
        heat_sources: List[Tuple[float, float, float]],
    ) -> None:
        """
        heat_sources:
            [(x, y, temperature), ...]
        """

        self.hotspot_detected = False
        self.hotspot_position = None
        self.temperature = 25.0

        sx, sy = sensor_position

        highest_temp = 25.0

        for hx, hy, temp in heat_sources:

            distance = math.hypot(hx - sx, hy - sy)

            if distance <= self.detection_range:

                if temp > highest_temp:

                    highest_temp = temp
                    self.hotspot_detected = True
                    self.hotspot_position = (hx, hy)

        self.temperature = highest_temp

    # -----------------------------------------------------

    def detect(self) -> bool:

        return self.hotspot_detected

    # -----------------------------------------------------

    def reset(self) -> None:

        self.temperature = 25.0
        self.hotspot_detected = False
        self.hotspot_position = None

    # -----------------------------------------------------

    def to_dict(self) -> Dict:

        return {

            "temperature": self.temperature,

            "range": self.detection_range,

            "field_of_view": self.field_of_view,

            "hotspot_detected": self.hotspot_detected,

            "hotspot_position": self.hotspot_position,

        }