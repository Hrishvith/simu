"""
imu.py

IMU (MPU9250) simulation for the cyborg cockroach.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


@dataclass
class IMUSensor:
    """
    Simulated MPU9250 IMU.
    """

    acceleration: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    gyroscope: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    magnetometer: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    orientation: float = 0.0

    # --------------------------------------------------

    def update(
        self,
        acceleration,
        gyroscope,
        magnetometer,
        orientation,
    ) -> None:

        self.acceleration = tuple(acceleration)

        self.gyroscope = tuple(gyroscope)

        self.magnetometer = tuple(magnetometer)

        self.orientation = float(orientation)

    # --------------------------------------------------

    def heading(self) -> float:

        return self.orientation

    # --------------------------------------------------

    def reset(self) -> None:

        self.acceleration = (0.0, 0.0, 0.0)

        self.gyroscope = (0.0, 0.0, 0.0)

        self.magnetometer = (0.0, 0.0, 0.0)

        self.orientation = 0.0

    # --------------------------------------------------

    def to_dict(self) -> Dict:

        return {

            "acceleration": self.acceleration,

            "gyroscope": self.gyroscope,

            "magnetometer": self.magnetometer,

            "orientation": self.orientation,

        }