"""Reserved OpenViTac BenchmarkSuite registration and tactile task taxonomy."""

from __future__ import annotations

from typing import ClassVar

from ..core.task import BaseTask, BenchmarkSuite, register_suite
from .embodiments import OPENVITAC_EMBODIMENTS, OpenViTacEmbodiment

TASK_CATEGORIES: dict[str, tuple[str, ...]] = {
    "property_perception": (
        "classify_hardness",
        "classify_texture",
        "classify_weight",
    ),
    "fragility_aware": (
        "grasp_fragile_egg",
        "pour_soft_cup",
    ),
    "contact_rich": (
        "wipe_surface",
        "unscrew_cap",
        "slide_book",
    ),
    "precision_manipulation": (
        "peg_insertion",
        "usb_insertion",
    ),
}

OPENVITAC_TASKS: tuple[str, ...] = tuple(
    task for tasks in TASK_CATEGORIES.values() for task in tasks
)


@register_suite
class OpenViTacSuite(BenchmarkSuite):
    """Reserved OpenViTac 10-task visuotactile benchmark suite across 4 categories."""

    name: ClassVar[str] = "openvitac"
    tasks: ClassVar[tuple[str, ...]] = OPENVITAC_TASKS
    categories: ClassVar[dict[str, tuple[str, ...]]] = TASK_CATEGORIES
    embodiments: ClassVar[dict[str, OpenViTacEmbodiment]] = OPENVITAC_EMBODIMENTS

    def sample(self, task_name: str, seed: int) -> BaseTask:
        """Validate ``task_name`` and raise ``NotImplementedError`` until ported."""
        if task_name not in self.tasks:
            raise ValueError(
                f"Unknown OpenViTac task {task_name!r}, choose from {', '.join(self.tasks)}"
            )
        raise NotImplementedError(
            f"OpenViTac task {task_name!r} (seed={seed}) is reserved and not yet ported "
            "because OpenViTac assets and task scenes have not been imported."
        )


__all__ = ["OPENVITAC_TASKS", "TASK_CATEGORIES", "OpenViTacSuite"]
