"""Shared benchmark core: task/suite abstractions, scene hooks, environment, actors, poses."""

from .actor import Actor, ActorManager
from .env import (
    DEPTH_PROFILES,
    GRIPPER_OFFSETS,
    HOME,
    PCG_ITERS,
    SAP_ITERS,
    Environment,
    transform,
)
from .preview import Preview
from .scene_spec import SceneActors, SceneHooks
from .task import (
    SUITES,
    BaseTask,
    BaseTaskCfg,
    BenchmarkSuite,
    SuiteRegistry,
    get_suite,
    register_suite,
)
from .transforms import (
    Pose,
    construct_grasp_pose,
    get_align_matrix,
    get_place_pose,
    get_product_vector,
)

__all__ = [
    "DEPTH_PROFILES",
    "GRIPPER_OFFSETS",
    "HOME",
    "PCG_ITERS",
    "SAP_ITERS",
    "SUITES",
    "Actor",
    "ActorManager",
    "BaseTask",
    "BaseTaskCfg",
    "BenchmarkSuite",
    "Environment",
    "Pose",
    "Preview",
    "SceneActors",
    "SceneHooks",
    "SuiteRegistry",
    "construct_grasp_pose",
    "get_align_matrix",
    "get_place_pose",
    "get_product_vector",
    "get_suite",
    "register_suite",
    "transform",
]
