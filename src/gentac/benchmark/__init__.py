"""UniVTAC manipulation tasks and successful expert trajectory collection."""

from pathlib import Path

import genesis as gs

from ..recording import staged, write_json
from .environment import Environment
from .expert import Expert
from .planning import PlanningError
from .tasks import TASKS, sample

__all__ = ["TASKS", "Environment", "Expert", "collect", "sample"]


def collect(
    output: Path,
    task: str,
    *,
    sensor: str = "gelsight_mini",
    planner: str = "genesis",
    seed: int = 0,
    episodes: int = 1,
    max_attempts: int = 10,
    save_every: int = 8,
    cameras: bool = False,
    keep_failed: bool = False,
    overwrite: bool = False,
    device: str = "cpu",
) -> dict:
    """Collect successful demonstrations, accounting for every attempted seed."""
    if episodes < 1 or max_attempts < episodes or save_every < 1 or seed < 0:
        raise ValueError(
            "Require 0 < episodes <= max_attempts, a positive stride and a nonnegative seed"
        )
    if task not in TASKS or device not in ("cpu", "cuda"):
        raise ValueError("Unknown benchmark task or device")
    if planner not in ("genesis", "curobo"):
        raise ValueError("Choose genesis or curobo")
    if planner == "curobo":
        from importlib.util import find_spec

        import torch

        if not torch.cuda.is_available() or find_spec("curobo") is None:
            raise RuntimeError(
                "cuRobo planning requires NVIDIA CUDA and NVlabs cuRobo with MotionGen"
            )
    if not gs._initialized:
        gs.init(
            backend=gs.cpu if device == "cpu" else gs.cuda,
            precision="64",
            logging_level="error",
        )
    if gs.backend != (gs.cpu if device == "cpu" else gs.cuda):
        raise RuntimeError(f"Requested {device}, but Genesis initialized {gs.backend}")
    report = {
        "task": task,
        "sensor": sensor,
        "planner": planner,
        "backend": "genesis-fem-sap",
        "device": device,
        "requested": episodes,
        "successful": 0,
        "attempts": [],
    }
    with staged(output, overwrite, "run.json") as folder:
        for index in range(seed, seed + max_attempts):
            gs.utils.misc.set_random_seed(index % (2**32))
            print(f"{task} seed={index}", flush=True)
            entry = {"seed": index, "success": False}
            try:
                with Environment(
                    sample(task, index), sensor, planner, save_every, cameras
                ) as env:
                    expert = Expert(env, index)
                    try:
                        expert.prepare()
                        entry["success"] = expert.run()
                    except PlanningError as error:
                        entry["error"] = str(error)
                    if env.history:
                        env.capture("end")
                        entry["steps"] = env.steps
                        entry["early_failure"] = env.evaluate()[1]
                    if entry["success"] or (keep_failed and env.history):
                        name = (
                            f"episode-{index}"
                            if entry["success"]
                            else f"failed-{index}"
                        )
                        env.save(folder / name, index, entry["success"])
                        entry["path"] = name
            except PlanningError as error:
                entry["error"] = str(error)
            report["successful"] += int(entry["success"])
            report["attempts"].append(entry)
            print(entry, flush=True)
            if report["successful"] == episodes:
                break
        write_json(folder / "run.json", report)
    return report
