"""
backpack.py

Integrated backpack for the AI-Based Cyborg Cockroach Swarm Simulator.

Contains every onboard hardware component.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

from .battery import Battery
from .communication import Communication
from .electrode import ElectrodeController

from simulation.sensors.imu import IMUSensor
from simulation.sensors.thermal import ThermalSensor
from simulation.sensors.gas import GasSensor
from simulation.sensors.environment import EnvironmentalSensor


@dataclass
class Backpack:
    """
    Complete electronics backpack mounted on each cockroach.
    """

    battery: Battery = field(default_factory=Battery)

    communication: Communication = field(default_factory=Communication)

    electrode: ElectrodeController = field(default_factory=ElectrodeController)

    imu: IMUSensor = field(default_factory=IMUSensor)

    thermal: ThermalSensor = field(default_factory=ThermalSensor)

    gas: GasSensor = field(default_factory=GasSensor)

    environment: EnvironmentalSensor = field(default_factory=EnvironmentalSensor)

    total_energy_used: float = 0.0

    # -------------------------------------------------------

    def update(self) -> None:
        """
        Update hardware state.
        """

        self.total_energy_used = (
            self.battery.capacity - self.battery.level
        )

    # -------------------------------------------------------

    def reset(self) -> None:

        self.battery.reset()

        self.communication.reset()

        self.electrode.reset()

        self.imu.reset()

        self.thermal.reset()

        self.gas.reset()

        self.environment.reset()

        self.total_energy_used = 0.0

    # -------------------------------------------------------

    def consume_energy(self, amount: float) -> None:

        self.battery.consume(amount)

        self.update()

    # -------------------------------------------------------

    @property
    def battery_percentage(self) -> float:

        return self.battery.percentage

    # -------------------------------------------------------

    def to_dict(self) -> Dict:

        return {

            "battery": self.battery.to_dict(),

            "communication": self.communication.to_dict(),

            "electrode": self.electrode.to_dict(),

            "imu": self.imu.to_dict(),

            "thermal": self.thermal.to_dict(),

            "gas": self.gas.to_dict(),

            "environment": self.environment.to_dict(),

            "energy_used": self.total_energy_used,

        }