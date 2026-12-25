"""Benchmark suites, shared Genesis environment, and expert execution."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import genesis as gs

from ..backends import benchmark_backend, require_ipc
from ..io.recording import staged, write_json
from ..robot import PlanningError
from ..sim.stage_rig import STEP_S
from .core import task as _task
from .core.env import Environment
from .core.task import (
    BaseTask,
    BaseTaskCfg,
    BenchmarkSuite,
    SuiteRegistry,
    get_suite,
    register_suite,
)
from .openvitac import OPENVITAC_TASKS, OpenViTacSuite
from .univtac import TASKS, Expert, UniVTACSuite, sample

SUITES: tuple[str, ...] = _task.SUITES
ALL_TASKS: tuple[str, ...] = (*TASKS, *OPENVITAC_TASKS)

__all__ = [
    "ALL_TASKS",
    "OPENVITAC_TASKS",
    "SUITES",
    "TASKS",
    "BaseTask",
    "BaseTaskCfg",
    "BenchmarkSuite",
    "Environment",
    "Expert",
    "OpenViTacSuite",
    "SuiteRegistry",
    "UniVTACSuite",
    "collect",
    "get_suite",
    "register_suite",
    "resolve_suite",
    "run_expert",
    "sample",
]


def resolve_suite(task: str, suite: str | None = None) -> BenchmarkSuite:
    """Resolve the registered ``BenchmarkSuite`` owning ``task``."""
    if suite is not None:
        resolved = get_suite(suite)
        if task not in resolved.tasks:
            raise ValueError(
                f"Task {task!r} is not in suite {suite!r}; "
                f"choose from {', '.join(resolved.tasks)}"
            )
        return resolved
    for name in SUITES:
        candidate = get_suite(name)
        if task in candidate.tasks:
            return candidate
    raise ValueError(f"Unknown benchmark task {task!r}")


def run_expert(
    output: Path | None,
    task: str,
    *,
    suite: str | None = None,
    sensor: str = "rigid",
    viewer: bool = False,
    record: bool = False,
    planner: str = "genesis",
    seed: int = 0,
    episodes: int = 1,
    max_attempts: int | None = None,
    save_every: int = 8,
    cameras: bool = False,
    keep_failed: bool = False,
    overwrite: bool = False,
    device: str | None = None,
    contact: str = "default",
) -> dict:
    """Run one preview or collect demonstrations through the same environment."""
    video = not viewer and not record
    if (record or video) != (output is not None):
        raise ValueError("Specify output for video or recording only")
    if max_attempts is None:
        max_attempts = max(10, episodes)
    if episodes < 1 or max_attempts < episodes or save_every < 1 or seed < 0:
        raise ValueError(
            "Require 0 < episodes <= max_attempts, a positive stride and a nonnegative seed"
        )
    backend = benchmark_backend(sensor, contact)
    if device is None:
        device = "cuda" if contact == "ipc" else "cpu"
    resolved_suite = resolve_suite(task, suite)
    if device not in ("cpu", "cuda"):
        raise ValueError("Unknown benchmark task or device")
    if contact == "ipc":
        require_ipc(device)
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
        "suite": resolved_suite.name,
        "task": task,
        "sensor": sensor,
        "planner": planner,
        "backend": backend,
        "device": device,
        "requested": episodes,
        "successful": 0,
        "attempts": [],
    }
    destination = staged(output, overwrite, "run.json") if output else nullcontext()
    with destination as folder:
        for index in range(seed, seed + (max_attempts if record else 1)):
            gs.utils.misc.set_random_seed(index % (2**32))
            print(f"{resolved_suite.name}/{task} seed={index}", flush=True)
            initial = resolved_suite.sample(task, index)
            entry: dict = {"seed": index, "success": False}
            try:
                with Environment(
                    initial,
                    sensor,
                    planner,
                    save_every,
                    cameras,
                    viewer=viewer,
                    video=video,
                    record=record,
                    contact=contact,
                ) as env:
                    entry = _attempt(env, index)
                    if viewer and not record:
                        while env.scene.viewer.is_alive():
                            print("Attempt ended", flush=True)
                            env.scene.viewer.sleep(1.5)
                            if not env.scene.viewer.is_alive():
                                break
                            env.reset()
                            entry = _attempt(env, index)
                    if video:
                        _save_video(env, folder, entry, report)
                    if record and env.history and (entry["success"] or keep_failed):
                        prefix = "episode" if entry["success"] else "failed"
                        name = f"{prefix}-{index}"
                        env.save(folder / name, index, entry["success"])
                        entry["path"] = name
            except PlanningError as error:
                if not record:
                    raise
                entry["error"] = str(error)
            except gs.GenesisException as error:
                if viewer and "Viewer closed" in str(error):
                    break
                raise
            report["successful"] += int(entry["success"])
            report["attempts"].append(entry)
            print(entry, flush=True)
            if report["successful"] == episodes:
                break
        if folder is not None:
            write_json(folder / "run.json", report)
    return report


def _attempt(env: Environment, seed: int) -> dict:
    entry: dict = {"seed": seed, "success": False}
    try:
        env.task.reset()
        entry["success"] = env.task.play_once()
    except PlanningError as error:
        entry["error"] = str(error)
        print(error, flush=True)
    if env.history:
        if env.recording:
            env.capture("end")
        entry["steps"] = len(env.actions)
        entry["early_failure"] = env.evaluate()[1]
    return entry


def _save_video(env: Environment, folder: Path, entry: dict, report: dict) -> None:
    assert env.preview is not None
    env.preview.capture(env.elapsed, "end")
    env.preview.save(folder / "preview.mp4")
    report.update(
        seed=entry["seed"],
        completed="error" not in entry,
        fps=25,
        frames=len(env.preview.frames),
        duration_s=env.elapsed * STEP_S,
    )
    if "error" in entry:
        report["planning_error"] = entry["error"]


def collect(
    output: Path, task: str, *, sensor: str = "gelsight_mini", **kwargs: object
) -> dict:
    """Preserve the existing Python collection API and its tactile default."""
    return run_expert(output, task, sensor=sensor, record=True, **kwargs)
