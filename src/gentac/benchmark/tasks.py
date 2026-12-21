"""Load one independent UniVTAC task module per benchmark."""

from importlib import import_module

from ._base_task import BaseTask

TASKS = (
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
    """Create a seeded task with its own actor declarations and expert."""
    if name not in TASKS:
        raise ValueError(f"Unknown benchmark task {name}")
    module = import_module(f".{name}", __package__)
    return module.Task(module.TaskCfg(), seed=seed)
