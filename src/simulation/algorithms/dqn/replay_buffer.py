"""Lightweight replay buffer kept for compatibility with DQN pipelines."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from random import sample
from typing import Deque, List, Tuple


Experience = Tuple[object, object, float, object, bool]


@dataclass
class ReplayBuffer:
    capacity: int = 1000
    buffer: Deque[Experience] = field(default_factory=deque)

    def push(self, experience: Experience) -> None:
        if len(self.buffer) >= self.capacity:
            self.buffer.popleft()
        self.buffer.append(experience)

    def sample(self, batch_size: int) -> List[Experience]:
        batch_size = min(batch_size, len(self.buffer))
        return sample(list(self.buffer), batch_size)

    def clear(self) -> None:
        self.buffer.clear()

    def __len__(self) -> int:
        return len(self.buffer)


__all__ = ["Experience", "ReplayBuffer"]