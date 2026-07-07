"""
rewards.py

Unified reward model for all swarm navigation algorithms.

This reward function is shared by:
    • Reynolds Boids
    • Particle Swarm Optimization (PSO)
    • Ant Colony Optimization (ACO)
    • Deep Q Network (DQN)
    • Multi-Agent Reinforcement Learning (MARL)
"""

from __future__ import annotations


# ==========================================================
# Positive Rewards
# ==========================================================

def coverage_reward(coverage: float) -> float:
    """
    Reward exploration coverage.
    """
    return float(coverage) * 0.20


def victim_reward(victims_found: int) -> float:
    """
    High reward for every rescued victim.
    """
    return float(victims_found) * 50.0


def communication_reward(messages: int) -> float:
    """
    Encourage useful communication.
    """
    return float(messages) * 0.05


# ==========================================================
# Penalties
# ==========================================================

def energy_penalty(battery: float) -> float:
    """
    Penalize battery usage.
    """
    battery = max(0.0, float(battery))
    return -(100.0 - battery) * 0.03


def collision_penalty(collisions: int) -> float:
    """
    Strong penalty for collisions.
    """
    return float(collisions) * -5.0


def idle_penalty(distance: float) -> float:
    """
    Penalize agents that do not move.
    """
    if distance < 1.0:
        return -2.0
    return 0.0


# ==========================================================
# Final Reward
# ==========================================================

def calculate_reward(
    *,
    coverage: float = 0.0,
    victims_found: int = 0,
    battery: float = 100.0,
    collisions: int = 0,
    messages: int = 0,
    distance: float = 0.0,
) -> float:
    """
    Compute the total reward for one simulation step.
    """

    reward = 0.0

    reward += coverage_reward(coverage)
    reward += victim_reward(victims_found)
    reward += communication_reward(messages)

    reward += energy_penalty(battery)
    reward += collision_penalty(collisions)
    reward += idle_penalty(distance)

    return reward


__all__ = [
    "coverage_reward",
    "victim_reward",
    "communication_reward",
    "energy_penalty",
    "collision_penalty",
    "idle_penalty",
    "calculate_reward",
]