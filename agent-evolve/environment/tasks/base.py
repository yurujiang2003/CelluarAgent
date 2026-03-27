"""Generic task environment interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class TaskEnvironment(ABC):
    """Minimal interface shared by all dataset/task environments."""

    @abstractmethod
    def reset(self, **kwargs) -> dict[str, Any]:
        """Initialize environment state and return first observation."""

    @abstractmethod
    def observe(self) -> dict[str, Any]:
        """Return current observation."""

    @abstractmethod
    def step(self, **kwargs) -> dict[str, Any]:
        """Apply action and return transition payload."""

    @abstractmethod
    def next_sample(self) -> dict[str, Any]:
        """Advance cursor and return next observation."""

