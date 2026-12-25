"""Suite-agnostic base task interface, benchmark suite abstraction, and registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

if TYPE_CHECKING:
    from .env import Environment
    from .scene_spec import SceneHooks

__all__ = [
    "SUITES",
    "BaseTask",
    "BaseTaskCfg",
    "BenchmarkSuite",
    "SuiteRegistry",
    "get_suite",
    "register_suite",
]


class BaseTaskCfg:
    """Defaults shared by manipulation benchmark task configurations."""

    step_lim = 300
    friction: float | None = None
    use_adaptive_grasp = True
    adaptive_grasp_depth_threshold: dict[str, float] | None = None


class BaseTask(ABC):
    """Minimal task lifecycle shared across benchmark suites."""

    name: str
    seed: int
    cfg: BaseTaskCfg
    metadata: dict[str, Any]
    friction: float | None
    limit: int
    actors: dict[str, np.ndarray]
    grasp: np.ndarray
    take_action_cnt: int = 0

    @property
    @abstractmethod
    def scene_hooks(self) -> SceneHooks:
        """Return suite-specific scene builder and recording hooks."""

    @property
    def needs_rigid_pairs(self) -> bool:
        """Whether multi-object rigid-rigid contact pairs should be enabled."""
        return len(self.actors) > 1

    @property
    def needs_fem_object_solver(self) -> bool:
        """Whether any task object (beyond tactile gels) requires the FEM solver."""
        return False

    @property
    def record_target(self) -> np.ndarray:
        """Return the reference frame used for recorded relative object pose."""
        return np.eye(4)

    @property
    def approach(self) -> np.ndarray | None:
        """Return an optional sampled approach frame for playback annotations."""
        return None

    @abstractmethod
    def bind(self, env: Environment) -> None:
        """Bind task declarations to live Genesis entities in ``env``."""

    @abstractmethod
    def reset(self) -> None:
        """Prepare the sampled scene and hand off at the demonstration boundary."""

    @abstractmethod
    def play_once(self) -> bool:
        """Run the task demonstration and return whether it succeeded."""

    @abstractmethod
    def check_success(self) -> bool:
        """Evaluate task completion at the current physics tick."""

    def check_early_stop(self) -> bool:
        """Tasks without an early failure gate run to completion."""
        return False


class BenchmarkSuite(ABC):
    """Abstract benchmark suite grouping named manipulation tasks."""

    name: ClassVar[str]
    tasks: ClassVar[tuple[str, ...]]

    @abstractmethod
    def sample(self, task_name: str, seed: int) -> BaseTask:
        """Sample a deterministic task instance for ``task_name`` and ``seed``."""


class SuiteRegistry:
    """Registry mapping suite identifiers to ``BenchmarkSuite`` instances."""

    def __init__(self) -> None:
        self._classes: dict[str, type[BenchmarkSuite]] = {}
        self._instances: dict[str, BenchmarkSuite] = {}

    def register[T: BenchmarkSuite](self, cls: type[T]) -> type[T]:
        """Register a ``BenchmarkSuite`` subclass under its declared ``name``."""
        if not isinstance(cls, type) or not issubclass(cls, BenchmarkSuite):
            raise TypeError(f"{cls!r} must be a BenchmarkSuite subclass")
        suite_name = getattr(cls, "name", "")
        if not isinstance(suite_name, str) or not suite_name:
            raise ValueError(
                f"{cls.__name__} must define a non-empty class attribute 'name'"
            )
        if suite_name in self._classes and self._classes[suite_name] is not cls:
            raise ValueError(f"Benchmark suite {suite_name!r} is already registered")
        self._classes[suite_name] = cls
        self._instances.pop(suite_name, None)
        return cls

    def names(self) -> tuple[str, ...]:
        """Return registered benchmark suite names in registration order."""
        return tuple(self._classes)

    def get(self, name: str) -> BenchmarkSuite:
        """Look up the singleton ``BenchmarkSuite`` instance for ``name``."""
        if name not in self._classes:
            raise ValueError(
                f"Unknown benchmark suite {name!r}, choose from {', '.join(self._classes)}"
            )
        if name not in self._instances:
            self._instances[name] = self._classes[name]()
        return self._instances[name]

    def __contains__(self, name: object) -> bool:
        return name in self._classes

    def __iter__(self) -> Iterator[str]:
        return iter(self._classes)

    def __len__(self) -> int:
        return len(self._classes)


_REGISTRY = SuiteRegistry()
SUITES: tuple[str, ...] = ()


def register_suite[T: BenchmarkSuite](cls: type[T]) -> type[T]:
    """Class decorator registering a ``BenchmarkSuite`` subclass globally."""
    global SUITES
    registered = _REGISTRY.register(cls)
    SUITES = _REGISTRY.names()
    return registered


def get_suite(name: str) -> BenchmarkSuite:
    """Look up a registered ``BenchmarkSuite`` by name."""
    return _REGISTRY.get(name)
