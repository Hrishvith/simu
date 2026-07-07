"""World wrapper around the disaster environment and moving cockroaches."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from config import DEFAULT_CONFIG
from environment import DisasterEnvironment, Terrain

from ..agents.cockroach import Cockroach
from ..agents.obstacle import ObstacleField
from ..core.types import ActionMap, AgentSnapshot, Observation, Vector2, distance as vector_distance
from . import dynamics, observations, rewards


def _vector(value: Sequence[float]) -> Vector2:
	return float(value[0]), float(value[1])


@dataclass
class World:
	environment: DisasterEnvironment = field(default_factory=DisasterEnvironment)
	agents: List[Cockroach] = field(default_factory=list)
	time: float = 0.0
	messages: int = 0
	distance_travelled: float = 0.0
	initial_victims: int = 0

	def reset(self, seed: int | None = None, agent_count: int = 10) -> Observation:
		state = self.environment.reset(seed=seed)
		self.time = 0.0
		self.messages = 0
		self.distance_travelled = 0.0
		self.initial_victims = int(self.environment.summary()["victims"])
		self._spawn_agents(agent_count)
		return self.observation()

	def _spawn_agents(self, count: int) -> None:
		base_y, base_x = self.environment.get_observation()["base_position"]
		base_position = (float(base_x), float(base_y))
		self.agents = []
		radius = 6.0
		for index in range(max(1, count)):
			angle = (2.0 * math.pi * index) / max(1, count)
			position = (
				base_position[0] + math.cos(angle) * radius,
				base_position[1] + math.sin(angle) * radius,
			)
			self.agents.append(
    Cockroach(
        identifier=f"cockroach_{index}",
        position=position,
    )
)

	def add_agent(self, agent: Cockroach) -> None:
		self.agents.append(agent)

	def step(self, actions: Mapping[str, Sequence[float]] | None = None):
		actions = actions or {}
		width = self.environment.config.width
		height = self.environment.config.height
		dt = float(DEFAULT_CONFIG.simulation_constants["time_step"])

		collisions = 0
		rescued = 0
		for index, agent in enumerate(self.agents):
			force = actions.get(agent.identifier, actions.get(str(index), (0.0, 0.0)))
			old_position = agent.position
			new_position, new_velocity = dynamics.apply_force(agent.position, agent.velocity, force, dt, float(DEFAULT_CONFIG.maximum_speed))
			new_position = dynamics.clamp_position(new_position, width, height)

			terrain_kind = self.environment.cell_kind((int(round(new_position[1])), int(round(new_position[0]))))
			if terrain_kind in (Terrain.WALL, Terrain.BUILDING):
				collisions += 1
				new_position = old_position
				new_velocity = (0.0, 0.0)

			agent.position = new_position
			agent.velocity = new_velocity
			if new_velocity != (0.0, 0.0):
				agent.heading = math.atan2(new_velocity[1], new_velocity[0])

			if self.environment.rescue_victim_at((int(round(new_position[1])), int(round(new_position[0])))):
				rescued += 1

			self.distance_travelled += vector_distance(old_position, new_position)

		self.time += dt
		summary = self.summary()
		reward = rewards.calculate_reward(
			coverage=summary["coverage"],
			victims_found=summary["victims_found"],
			battery=summary["battery"],
			collisions=collisions,
			messages=self.messages,
		)
		done = self.environment.is_done()
		info = {"collisions": collisions, "rescued": rescued, "time": self.time}
		return self.observation(), reward, done, info

	def observation(self) -> Observation:
		return observations.build_world_observation(self)

	def summary(self) -> Dict[str, float]:
		victims_found = self.initial_victims - int(self.environment.summary()["remaining_victims"])
		coverage = 0.0 if self.initial_victims == 0 else (victims_found / self.initial_victims) * 100.0
		battery = 0.0 if not self.agents else sum(agent.battery for agent in self.agents) / len(self.agents)
		return {
			"coverage": coverage,
			"victims_found": float(victims_found),
			"battery": battery,
			"distance": self.distance_travelled,
			"messages": float(self.messages),
			"time": self.time,
		}

	def snapshot(self) -> List[AgentSnapshot]:
		return [
			AgentSnapshot(
				agent_id=agent.identifier,
				position=agent.position,
				velocity=agent.velocity,
				heading=agent.heading,
				battery=agent.battery,
			)
			for agent in self.agents
		]


__all__ = ["World"]
