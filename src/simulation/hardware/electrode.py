"""
electrode.py

Electrode stimulation model for the AI-Based Cyborg Cockroach Swarm Simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict


class Stimulus(Enum):
    NONE = "none"
    LEFT = "left"
    RIGHT = "right"
    FORWARD = "forward"
    STOP = "stop"


@dataclass
class ElectrodeController:
    """
    Simulates the stimulation electrodes attached to the cockroach.

    Algorithms do not directly move the cockroach.
    Instead, they request stimulation commands.
    """

    pulse_width_ms: float = 5.0
    pulse_frequency_hz: float = 20.0
    amplitude_volts: float = 3.3

    last_command: Stimulus = Stimulus.NONE

    stimulation_count: int = 0

    enabled: bool = True

    # -------------------------------------------------------

    def stimulate(self, command: Stimulus) -> None:

        if not self.enabled:
            return

        self.last_command = command
        self.stimulation_count += 1

    # -------------------------------------------------------

    def stop(self) -> None:

        self.last_command = Stimulus.STOP

    # -------------------------------------------------------

    def disable(self) -> None:

        self.enabled = False

    # -------------------------------------------------------

    def enable(self) -> None:

        self.enabled = True

    # -------------------------------------------------------

    def reset(self) -> None:

        self.last_command = Stimulus.NONE
        self.stimulation_count = 0
        self.enabled = True

    # -------------------------------------------------------

    def to_dict(self) -> Dict:

        return {

            "enabled": self.enabled,

            "last_command": self.last_command.value,

            "pulse_width_ms": self.pulse_width_ms,

            "pulse_frequency_hz": self.pulse_frequency_hz,

            "amplitude_volts": self.amplitude_volts,

            "stimulation_count": self.stimulation_count,

        }