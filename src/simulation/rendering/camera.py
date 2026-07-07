"""Simple camera/viewport utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence, Tuple


Vector2 = Tuple[float, float]


@dataclass
class Camera:
	position: Vector2 = (0.0, 0.0)
	zoom: float = 1.0
	viewport_size: Vector2 = (1280.0, 720.0)

	def follow(self, target: Sequence[float]) -> None:
		self.position = float(target[0]), float(target[1])

	def world_to_screen(self, point: Sequence[float]) -> Vector2:
		x = (float(point[0]) - self.position[0]) * self.zoom + self.viewport_size[0] / 2.0
		y = (float(point[1]) - self.position[1]) * self.zoom + self.viewport_size[1] / 2.0
		return x, y

	def screen_to_world(self, point: Sequence[float]) -> Vector2:
		x = (float(point[0]) - self.viewport_size[0] / 2.0) / self.zoom + self.position[0]
		y = (float(point[1]) - self.viewport_size[1] / 2.0) / self.zoom + self.position[1]
		return x, y


__all__ = ["Camera"]