"""
observations.py

Observation builders for the AI-Based Cyborg Cockroach Swarm Simulator.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np

from ..core.types import Observation, Vector2, distance as vector_distance


# ==========================================================
# Utilities
# ==========================================================

def _vector(value: Sequence[float]) -> Vector2:
    return float(value[0]), float(value[1])


def _grid_positions(grid):

    array = np.asarray(grid)

    ys, xs = np.nonzero(array)

    return list(zip(xs.astype(float), ys.astype(float)))


def _nearest_distance(position, grid):

    coords = _grid_positions(grid)

    if len(coords) == 0:
        return float("inf")

    return min(
        vector_distance(position, c)
        for c in coords
    )


# ==========================================================
# Neighbour Observation
# ==========================================================

def nearby_agents(world, index, radius=20.0):

    if index >= len(world.agents):
        return []

    agent = world.agents[index]

    neighbours = []

    for other in world.agents:

        if other.identifier == agent.identifier:
            continue

        d = vector_distance(
            agent.position,
            other.position,
        )

        if d <= radius:

            neighbours.append({

                "id": other.identifier,

                "position": other.position,

                "velocity": other.velocity,

                "distance": d,

            })

    return neighbours


# ==========================================================
# Agent Observation
# ==========================================================

def build_agent_observation(
    world,
    agent_index=0,
):

    env = world.environment.get_observation()

    if len(world.agents) == 0:

        return {}

    agent = world.agents[agent_index]

    thermal = _nearest_distance(
        agent.position,
        env["heat_sources"],
    )

    gas = _nearest_distance(
        agent.position,
        env["gas_sources"],
    )

    obstacle = min(

        _nearest_distance(agent.position, env["walls"]),

        _nearest_distance(agent.position, env["buildings"]),

        _nearest_distance(agent.position, env["rubble"]),

    )

    return {

        #####################################################
        # Motion
        #####################################################

        "position": agent.position,

        "velocity": agent.velocity,

        "heading": agent.heading,

        #####################################################
        # Backpack
        #####################################################

        "battery": agent.backpack.battery.percentage,

        "thermal": thermal,

        "gas": gas,

        "temperature":
            agent.backpack.environment.temperature,

        "humidity":
            agent.backpack.environment.humidity,

        "pressure":
            agent.backpack.environment.pressure,

        #####################################################
        # Communication
        #####################################################

        "messages_sent":
            agent.messages_sent,

        "messages_received":
            agent.messages_received,

        #####################################################
        # RL
        #####################################################

        "reward":
            agent.cumulative_reward,

        #####################################################
        # Neighbours
        #####################################################

        "neighbors":
            nearby_agents(
                world,
                agent_index,
            ),

        #####################################################
        # Environment
        #####################################################

        "obstacle_distance":
            obstacle,

        "victims_remaining":
            int(np.asarray(env["victims"]).sum()),

        "base_position":
            env["base_position"],

        "time":
            env["step"],

    }


# ==========================================================
# World Observation
# ==========================================================

def build_world_observation(world):

    env = world.environment.get_observation()

    return {

        "step":
            env["step"],

        "base_position":
            env["base_position"],

        "rescued_victims":
            env["rescued_victims"],

        "remaining_victims":
            env["remaining_victims"],

        "agents": [

            build_agent_observation(
                world,
                i,
            )

            for i in range(len(world.agents))

        ],

    }


# ==========================================================
# DQN State Vector
# ==========================================================

def build_dqn_state(world, index):

    obs = build_agent_observation(
        world,
        index,
    )

    return np.array([

        obs["position"][0],

        obs["position"][1],

        obs["velocity"][0],

        obs["velocity"][1],

        obs["battery"],

        obs["thermal"],

        obs["gas"],

        obs["obstacle_distance"],

        obs["victims_remaining"],

    ], dtype=np.float32)


# ==========================================================
# MARL Observation
# ==========================================================

def build_multiagent_observations(world):

    return [

        build_agent_observation(
            world,
            i,
        )

        for i in range(len(world.agents))

    ]


__all__ = [

    "build_agent_observation",

    "build_world_observation",

    "build_dqn_state",

    "build_multiagent_observations",

    "nearby_agents",

]