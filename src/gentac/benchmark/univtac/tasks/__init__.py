"""UniVTAC eight-task benchmark suite loader."""

from __future__ import annotations

from importlib import import_module

from ...core.task import BaseTask

TASKS: tuple[str, ...] = (
    "lift_can",
    "lift_bottle",
    "put_bottle_in_shelf",
    "grasp_classify",
    "insert_hole",
    "insert_tube",
    "insert_HDMI",
    "pull_out_key",
)


def sample(name: str, seed: int) -> BaseTask:
    """Create a seeded UniVTAC task with its own actor declarations and expert."""
    if name not in TASKS:
        raise ValueError(f"Unknown benchmark task {name}")
    module = import_module(f".{name}", __package__)
    return module.Task(module.TaskCfg(), seed=seed)


__all__ = ["TASKS", "sample"]
