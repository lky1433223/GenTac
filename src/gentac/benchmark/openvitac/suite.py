"""OpenViTac BenchmarkSuite registration and official 10-task tactile taxonomy."""

from __future__ import annotations

from typing import ClassVar

from ..core.task import BaseTask, BenchmarkSuite, register_suite
from .embodiments import OPENVITAC_EMBODIMENTS, OpenViTacEmbodiment
from .prefabricated import TASKS
from .runner import OpenViTacTask

TASK_CATEGORIES: dict[str, tuple[str, ...]] = {
    "property_perception": (
        "weight_classification",
        "hardness_classification",
        "roughness_classification",
        "roughness_guided_regrasp",
        "empty_can_selection",
    ),
    "fragility_aware": ("grasp_chip",),
    "contact_rich": (
        "gear_assembly",
        "pull_drawer",
    ),
    "precision_manipulation": (
        "insert_USB",
        "insert_block",
    ),
}

OPENVITAC_TASKS: tuple[str, ...] = tuple(
    task for tasks in TASK_CATEGORIES.values() for task in tasks
)


@register_suite
class OpenViTacSuite(BenchmarkSuite):
    """OpenViTac 10-task visuotactile benchmark suite across 4 tactile capabilities."""

    name: ClassVar[str] = "openvitac"
    tasks: ClassVar[tuple[str, ...]] = OPENVITAC_TASKS
    categories: ClassVar[dict[str, tuple[str, ...]]] = TASK_CATEGORIES
    embodiments: ClassVar[dict[str, OpenViTacEmbodiment]] = OPENVITAC_EMBODIMENTS

    def sample(self, task_name: str, seed: int) -> BaseTask:
        """Sample a deterministic OpenViTac task instance."""
        if task_name not in TASKS:
            raise ValueError(
                f"Unknown OpenViTac task {task_name!r}, choose from {', '.join(self.tasks)}"
            )
        return OpenViTacTask(TASKS[task_name], seed=seed)


__all__ = ["OPENVITAC_TASKS", "TASK_CATEGORIES", "OpenViTacSuite"]
