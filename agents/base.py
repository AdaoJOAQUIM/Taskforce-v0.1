"""Base agent abstractions for Taskforce."""

from __future__ import annotations

import asyncio
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from loguru import logger
from pydantic import BaseModel


class AgentStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    WAITING = "waiting"
    COMPLETED = "completed"
    FAILED = "failed"


class AgentMessage(BaseModel):
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    sender: str
    recipient: str
    content: str
    metadata: dict[str, Any] = {}
    timestamp: float = 0.0

    model_config = {"arbitrary_types_allowed": True}


class TaskResult(BaseModel):
    task_id: str
    agent_id: str
    success: bool
    output: Any
    reasoning: str = ""
    confidence: float = 1.0
    cpu_time_ms: float = 0.0
    error: str | None = None


@dataclass
class AgentConfig:
    agent_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = "agent"
    model_name: str = "phi3-mini-q4"
    max_iterations: int = 10
    temperature: float = 0.7
    max_tokens: int = 2048
    memory_enabled: bool = True
    tools_enabled: bool = True
    log_level: str = "INFO"
    extra: dict[str, Any] = field(default_factory=dict)


class BaseAgent(ABC):
    """Abstract base for all Taskforce agents."""

    def __init__(self, config: AgentConfig):
        self.config = config
        self.status = AgentStatus.IDLE
        self.memory: list[dict] = []
        self._iteration = 0
        logger.configure(extra={"agent": config.name})
        logger.info(f"Agent '{config.name}' initialized (id={config.agent_id})")

    @property
    def agent_id(self) -> str:
        return self.config.agent_id

    @abstractmethod
    async def run(self, task: str, context: dict[str, Any] | None = None) -> TaskResult:
        """Execute the agent's main task loop."""

    @abstractmethod
    async def step(self, state: dict[str, Any]) -> dict[str, Any]:
        """Single reasoning step."""

    def remember(self, entry: dict[str, Any]) -> None:
        self.memory.append(entry)
        if len(self.memory) > 1000:
            self.memory = self.memory[-800:]

    def reset(self) -> None:
        self.status = AgentStatus.IDLE
        self._iteration = 0
        self.memory.clear()

    async def send_message(self, msg: AgentMessage) -> None:
        logger.debug(f"[{self.config.name}] → {msg.recipient}: {msg.content[:80]}")

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} id={self.agent_id} status={self.status}>"
