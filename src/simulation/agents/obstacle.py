"""Obstacle generation and collision support for the disaster environment.

This module is intentionally self-contained and does not include any agent or
navigation logic. It provides randomized walls, collapsed buildings, concrete
blocks, collision detection, and drawing helpers.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

from config import DEFAULT_CONFIG

try:
	import pygame
except ImportError:  # pragma: no cover - allows headless imports
	pygame = None  # type: ignore[assignment]


Point = Tuple[float, float]
RectTuple = Tuple[float, float, float, float]


def _clamp(value: float, lower: float, upper: float) -> float:
	return max(lower, min(upper, value))


def _vector(value: Sequence[float]) -> Point:
	x, y = value
	return float(x), float(y)


@dataclass(frozen=True)
class Obstacle:
	"""Single obstacle primitive.

	kind:
		One of ``wall``, ``collapsed_building``, or ``concrete_block``.
	"""

	kind: str
	position: Point
	size: Point
	angle: float = 0.0

	@property
	def x(self) -> float:
		return self.position[0]

	@property
	def y(self) -> float:
		return self.position[1]

	@property
	def width(self) -> float:
		return self.size[0]

	@property
	def height(self) -> float:
		return self.size[1]

	def bounds(self) -> RectTuple:
		return self.x, self.y, self.width, self.height

	def center(self) -> Point:
		return self.x + self.width / 2.0, self.y + self.height / 2.0

	def intersects_point(self, point: Sequence[float]) -> bool:
		px, py = _vector(point)
		x, y, width, height = self.bounds()
		return x <= px <= x + width and y <= py <= y + height

	def intersects_circle(self, center: Sequence[float], radius: float) -> bool:
		"""Return True when a circle touches or overlaps the obstacle."""

		cx, cy = _vector(center)
		x, y, width, height = self.bounds()
		nearest_x = _clamp(cx, x, x + width)
		nearest_y = _clamp(cy, y, y + height)
		dx = cx - nearest_x
		dy = cy - nearest_y
		return dx * dx + dy * dy <= float(radius) * float(radius)

	def draw(self, surface: object, color: Optional[Tuple[int, int, int]] = None) -> None:
		if pygame is None:
			return

		palette = DEFAULT_CONFIG.colors
		kind_colors = {
			"wall": palette["wall"],
			"collapsed_building": palette["building"],
			"concrete_block": palette["rubble"],
		}
		fill_color = color or kind_colors.get(self.kind, palette["warning"])
		x, y, width, height = self.bounds()

		if self.kind == "wall":
			pygame.draw.rect(surface, fill_color, pygame.Rect(int(x), int(y), int(width), int(height)))
			return

		if self.kind == "collapsed_building":
			rect = pygame.Rect(int(x), int(y), int(width), int(height))
			pygame.draw.rect(surface, fill_color, rect)
			pygame.draw.rect(surface, palette["selected"], rect, 2)
			self._draw_cracks(surface, rect)
			return

		rect = pygame.Rect(int(x), int(y), int(width), int(height))
		pygame.draw.rect(surface, fill_color, rect)
		pygame.draw.rect(surface, palette["selected"], rect, 1)

	def _draw_cracks(self, surface: object, rect: object) -> None:
		if pygame is None:
			return

		cx = rect.centerx
		cy = rect.centery
		pygame.draw.line(surface, DEFAULT_CONFIG.colors["warning"], (rect.left, cy), (rect.right, rect.top), 2)
		pygame.draw.line(surface, DEFAULT_CONFIG.colors["warning"], (cx, rect.top), (rect.left, rect.bottom), 1)
		pygame.draw.line(surface, DEFAULT_CONFIG.colors["warning"], (cx, rect.bottom), (rect.right, rect.top), 1)


@dataclass
class ObstacleField:
	"""Random obstacle generator and collision helper.

	The field is responsible for creating the static hazards in the map:
	walls, collapsed buildings, and concrete blocks.
	"""

	width: int = 1280
	height: int = 720
	seed: Optional[int] = 13
	wall_count: int = 10
	collapsed_building_count: int = 8
	concrete_block_count: int = 24
	min_wall_length: int = 80
	max_wall_length: int = 240
	min_building_size: int = 60
	max_building_size: int = 180
	min_block_size: int = 12
	max_block_size: int = 32
	obstacles: List[Obstacle] = field(default_factory=list)

	def __post_init__(self) -> None:
		self._rng = random.Random(self.seed)
		if not self.obstacles:
			self.generate()

	def generate(self) -> List[Obstacle]:
		"""Clear and regenerate all obstacle types."""

		self.obstacles = []
		self.obstacles.extend(self._generate_walls())
		self.obstacles.extend(self._generate_collapsed_buildings())
		self.obstacles.extend(self._generate_concrete_blocks())
		return list(self.obstacles)

	def _generate_walls(self) -> Iterable[Obstacle]:
		for _ in range(self.wall_count):
			horizontal = self._rng.choice([True, False])
			length = self._rng.randint(self.min_wall_length, self.max_wall_length)
			thickness = self._rng.randint(6, 14)
			if horizontal:
				x = self._rng.randint(0, max(0, self.width - length - 1))
				y = self._rng.randint(0, max(0, self.height - thickness - 1))
				yield Obstacle("wall", (float(x), float(y)), (float(length), float(thickness)))
			else:
				x = self._rng.randint(0, max(0, self.width - thickness - 1))
				y = self._rng.randint(0, max(0, self.height - length - 1))
				yield Obstacle("wall", (float(x), float(y)), (float(thickness), float(length)))

	def _generate_collapsed_buildings(self) -> Iterable[Obstacle]:
		for _ in range(self.collapsed_building_count):
			width = self._rng.randint(self.min_building_size, self.max_building_size)
			height = self._rng.randint(self.min_building_size, self.max_building_size)
			x = self._rng.randint(0, max(0, self.width - width - 1))
			y = self._rng.randint(0, max(0, self.height - height - 1))
			angle = self._rng.uniform(-0.2, 0.2)
			yield Obstacle("collapsed_building", (float(x), float(y)), (float(width), float(height)), angle)

	def _generate_concrete_blocks(self) -> Iterable[Obstacle]:
		for _ in range(self.concrete_block_count):
			size = self._rng.randint(self.min_block_size, self.max_block_size)
			x = self._rng.randint(0, max(0, self.width - size - 1))
			y = self._rng.randint(0, max(0, self.height - size - 1))
			yield Obstacle("concrete_block", (float(x), float(y)), (float(size), float(size)))

	def collides_with_point(self, point: Sequence[float]) -> bool:
		return any(obstacle.intersects_point(point) for obstacle in self.obstacles)

	def collides_with_circle(self, center: Sequence[float], radius: float) -> bool:
		return any(obstacle.intersects_circle(center, radius) for obstacle in self.obstacles)

	def get_obstacles_by_kind(self, kind: str) -> List[Obstacle]:
		return [obstacle for obstacle in self.obstacles if obstacle.kind == kind]

	def draw(self, surface: object) -> None:
		if pygame is None:
			return
		for obstacle in self.obstacles:
			obstacle.draw(surface)

	def summary(self) -> dict:
		return {
			"walls": len(self.get_obstacles_by_kind("wall")),
			"collapsed_buildings": len(self.get_obstacles_by_kind("collapsed_building")),
			"concrete_blocks": len(self.get_obstacles_by_kind("concrete_block")),
			"total": len(self.obstacles),
		}


__all__ = ["Obstacle", "ObstacleField"]
