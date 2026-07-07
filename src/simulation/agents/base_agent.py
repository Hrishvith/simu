"""
Base agent for the AI-Based Cyborg Cockroach Swarm Simulator.

Every navigation algorithm (Boids, PSO, ACO, DQN, MARL)
controls agents derived from this class.
"""

from __future__ import annotations

import math
from abc import ABC
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

from config import DEFAULT_CONFIG

Vector2 = Tuple[float, float]


@dataclass
class BaseAgent(ABC):
    """Common physical model shared by every cockroach."""

    identifier: str

    # -----------------------------
    # Physical State
    # -----------------------------
    position: Vector2 = (0.0, 0.0)
    velocity: Vector2 = (0.0, 0.0)
    acceleration: Vector2 = (0.0, 0.0)
    heading: float = 0.0

    # -----------------------------
    # Power
    # -----------------------------
    battery: float = field(
        default_factory=lambda: float(DEFAULT_CONFIG.battery_capacity)
    )

    # -----------------------------
    # Mission Statistics
    # -----------------------------
    total_distance: float = 0.0
    collisions: int = 0
    victims_found: int = 0

    # -----------------------------
    # Reinforcement Learning
    # -----------------------------
    cumulative_reward: float = 0.0

    # -----------------------------
    # Communication
    # -----------------------------
    messages_sent: int = 0
    messages_received: int = 0

    # -----------------------------
    # Local Memory
    # -----------------------------
    visited_positions: List[Vector2] = field(default_factory=list)

    alive: bool = True

    # ==========================================================
    # Physics Update
    # ==========================================================

    def apply_force(self, force: Vector2) -> None:

        dt = float(DEFAULT_CONFIG.simulation_constants["time_step"])
        vmax = float(DEFAULT_CONFIG.maximum_speed)

        fx, fy = force

        self.acceleration = (fx, fy)

        vx = self.velocity[0] + fx * dt
        vy = self.velocity[1] + fy * dt

        speed = math.hypot(vx, vy)

        if speed > vmax:
            scale = vmax / speed
            vx *= scale
            vy *= scale
            speed = vmax

        px = self.position[0] + vx * dt
        py = self.position[1] + vy * dt

        self.total_distance += math.dist(self.position, (px, py))

        self.position = (px, py)
        self.velocity = (vx, vy)

        if speed > 1e-6:
            self.heading = math.atan2(vy, vx)

        self.visited_positions.append(self.position)

        self.consume_battery(speed, abs(fx) + abs(fy))

    # ==========================================================
    # Battery Model
    # ==========================================================

    def consume_battery(self, speed: float, force: float) -> None:

        consumption = (
            0.015
            + 0.004 * speed
            + 0.002 * force
        )

        self.battery = max(0.0, self.battery - consumption)

        if self.battery <= 0:
            self.alive = False

    def recharge(self, amount: float) -> None:

        self.battery = min(
            float(DEFAULT_CONFIG.battery_capacity),
            self.battery + amount,
        )

    # ==========================================================
    # RL Reward
    # ==========================================================

    def add_reward(self, reward: float) -> None:

        self.cumulative_reward += reward

    # ==========================================================
    # Communication
    # ==========================================================

    def send_message(self):

        self.messages_sent += 1

    def receive_message(self):

        self.messages_received += 1

    # ==========================================================
    # Reset
    # ==========================================================

    def reset(self, position: Vector2):

        self.position = position
        self.velocity = (0.0, 0.0)
        self.acceleration = (0.0, 0.0)
        self.heading = 0.0

        self.total_distance = 0.0
        self.collisions = 0
        self.victims_found = 0
        self.cumulative_reward = 0.0

        self.messages_sent = 0
        self.messages_received = 0

        self.visited_positions.clear()

        self.alive = True

        self.battery = float(DEFAULT_CONFIG.battery_capacity)

    # ==========================================================
    # Export
    # ==========================================================

    def as_dict(self) -> Dict:

        return {

            "id": self.identifier,

            "position": self.position,

            "velocity": self.velocity,

            "acceleration": self.acceleration,

            "heading": self.heading,

            "battery": self.battery,

            "alive": self.alive,

            "distance": self.total_distance,

            "reward": self.cumulative_reward,

            "victims": self.victims_found,

            "messages_sent": self.messages_sent,

            "messages_received": self.messages_received,

            "collisions": self.collisions,

        }