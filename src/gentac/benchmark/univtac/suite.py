"""Registered UniVTAC BenchmarkSuite implementation."""

from __future__ import annotations

from typing import ClassVar

from ..core.task import BaseTask, BenchmarkSuite, register_suite
from .tasks import TASKS, sample


@register_suite
class UniVTACSuite(BenchmarkSuite):
    """UniVTAC eight-task tabletop visuotactile manipulation suite."""

    name: ClassVar[str] = "univtac"
    tasks: ClassVar[tuple[str, ...]] = TASKS

    def sample(self, task_name: str, seed: int) -> BaseTask:
        """Sample a deterministic UniVTAC task instance."""
        return sample(task_name, seed)


__all__ = ["TASKS", "UniVTACSuite", "sample"]
