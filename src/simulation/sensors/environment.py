"""
environmental.py

Environmental sensor simulation (BME280).

Simulates:
- Temperature
- Humidity
- Pressure
- Altitude estimation
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass
class EnvironmentalSensor:
    """
    Simulated BME280 environmental sensor.
    """

    temperature: float = 25.0          # °C
    humidity: float = 50.0             # %
    pressure: float = 1013.25          # hPa
    altitude: float = 0.0              # meters

    # -----------------------------------------------------

    def update(
        self,
        temperature: float,
        humidity: float,
        pressure: float,
    ) -> None:

        self.temperature = float(temperature)
        self.humidity = float(humidity)
        self.pressure = float(pressure)

        # Approximate altitude from pressure
        self.altitude = 44330.0 * (
            1.0 - (self.pressure / 1013.25) ** 0.1903
        )

    # -----------------------------------------------------

    def reset(self) -> None:

        self.temperature = 25.0
        self.humidity = 50.0
        self.pressure = 1013.25
        self.altitude = 0.0

    # -----------------------------------------------------

    @property
    def is_humid(self) -> bool:

        return self.humidity > 80.0

    # -----------------------------------------------------

    @property
    def is_hot(self) -> bool:

        return self.temperature > 40.0

    # -----------------------------------------------------

    def to_dict(self) -> Dict:

        return {

            "temperature": self.temperature,

            "humidity": self.humidity,

            "pressure": self.pressure,

            "altitude": self.altitude,

            "is_hot": self.is_hot,

            "is_humid": self.is_humid,

        }