"""
communication.py

Wireless communication model for the AI-Based Cyborg Cockroach Swarm Simulator.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class Message:
    """
    A message transmitted between cockroaches.
    """

    sender: str
    receiver: str
    payload: Dict[str, Any]
    timestamp: float = 0.0


@dataclass
class Communication:
    """
    Simulates short-range wireless communication.
    """

    communication_range: float = 25.0

    connected: bool = False

    signal_strength: float = 0.0

    sent_messages: int = 0

    received_messages: int = 0

    inbox: List[Message] = field(default_factory=list)

    outbox: List[Message] = field(default_factory=list)

    # -----------------------------------------------------

    def connect(self, strength: float) -> None:

        self.connected = True
        self.signal_strength = max(0.0, min(1.0, strength))

    # -----------------------------------------------------

    def disconnect(self) -> None:

        self.connected = False
        self.signal_strength = 0.0

    # -----------------------------------------------------

    def send(
        self,
        sender: str,
        receiver: str,
        payload: Dict[str, Any],
        timestamp: float,
    ) -> None:

        message = Message(
            sender=sender,
            receiver=receiver,
            payload=payload,
            timestamp=timestamp,
        )

        self.outbox.append(message)

        self.sent_messages += 1

    # -----------------------------------------------------

    def receive(self, message: Message) -> None:

        self.inbox.append(message)

        self.received_messages += 1

    # -----------------------------------------------------

    def clear(self) -> None:

        self.inbox.clear()

        self.outbox.clear()

    # -----------------------------------------------------

    def reset(self) -> None:

        self.connected = False

        self.signal_strength = 0.0

        self.sent_messages = 0

        self.received_messages = 0

        self.clear()

    # -----------------------------------------------------

    @property
    def total_messages(self) -> int:

        return self.sent_messages + self.received_messages

    # -----------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:

        return {

            "connected": self.connected,

            "signal_strength": self.signal_strength,

            "communication_range": self.communication_range,

            "sent_messages": self.sent_messages,

            "received_messages": self.received_messages,

            "total_messages": self.total_messages,

        }