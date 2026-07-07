"""
gas.py

Gas sensor simulation (CCS811) for the AI-Based Cyborg Cockroach Swarm Simulator.

This sensor detects hazardous gases in the disaster environment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math


@dataclass
class GasSensor:
    """
    Simulated CCS811 gas sensor.
    """

    detection_range: float = 20.0

    gas_concentration: float = 0.0

    hazardous_detected: bool = False

    gas_source_position: Tuple[float, float] | None = None

    air_quality_index: float = 100.0

    # -----------------------------------------------------

    def update(
        self,
        sensor_position: Tuple[float, float],
        gas_sources: List[Tuple[float, float, float]],
    ) -> None:
        """
        Parameters
        ----------
        gas_sources :
            List of tuples:
            (x, y, concentration)
        """

        self.gas_concentration = 0.0
        self.hazardous_detected = False
        self.gas_source_position = None

        sx, sy = sensor_position

        highest = 0.0

        for gx, gy, concentration in gas_sources:

            distance = math.hypot(gx - sx, gy - sy)

            if distance <= self.detection_range:

                if concentration > highest:

                    highest = concentration
                    self.gas_source_position = (gx, gy)

        self.gas_concentration = highest

        self.hazardous_detected = highest > 50.0

        self.air_quality_index = max(0.0, 100.0 - highest)

    # -----------------------------------------------------

    def detect(self) -> bool:

        return self.hazardous_detected

    # -----------------------------------------------------

    def reset(self) -> None:

        self.gas_concentration = 0.0
        self.hazardous_detected = False
        self.gas_source_position = None
        self.air_quality_index = 100.0

    # -----------------------------------------------------

    def to_dict(self) -> Dict:

        return {

            "gas_concentration": self.gas_concentration,

            "hazardous_detected": self.hazardous_detected,

            "gas_source_position": self.gas_source_position,

            "air_quality_index": self.air_quality_index,

            "range": self.detection_range,

        }