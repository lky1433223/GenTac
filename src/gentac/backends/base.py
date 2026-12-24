"""Abstract contact backend interface, pose math, and backend registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, overload

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from ..sensors.markers import MarkerBinding
from ..sensors.spec import ContactPatch, GelSpec


class RigidRole(Enum):
    """Semantic role of a rigid entity for backend-specific coupling settings."""

    TOOL = "tool"
    WORKPIECE = "workpiece"
    ROBOT_ARM = "robot_arm"
    BACKING = "backing"
    SUPPORT_PLANE = "support_plane"


def quat_wxyz_to_matrix(quat_wxyz: NDArray[np.floating]) -> NDArray[np.float64]:
    """Convert a ``(w, x, y, z)`` unit quaternion into a ``(3, 3)`` rotation matrix."""
    q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4)
    if not np.isfinite(q).all() or np.linalg.norm(q) <= 0:
        raise ValueError("Quaternion must be finite and non-zero")
    return Rotation.from_quat(np.roll(q, -1)).as_matrix()


@dataclass(frozen=True)
class Pose3D:
    """Rigid 3D pose expressing a local sensor frame in world coordinates.

    Columns of ``rotation`` are the local frame axes expressed in world
    coordinates, so ``p_world = p_local @ rotation.T + position`` and
    ``p_local = (p_world - position) @ rotation``.
    """

    position: NDArray[np.float64]
    rotation: NDArray[np.float64]

    def __post_init__(self) -> None:
        pos = np.asarray(self.position, dtype=np.float64)
        rot = np.asarray(self.rotation, dtype=np.float64)
        if pos.shape != (3,) or not np.isfinite(pos).all():
            raise ValueError("Pose3D position must be a finite (3,) vector")
        if rot.shape != (3, 3) or not np.isfinite(rot).all():
            raise ValueError("Pose3D rotation must be a finite (3, 3) matrix")
        object.__setattr__(self, "position", pos.copy())
        object.__setattr__(self, "rotation", rot.copy())

    @classmethod
    def identity(cls) -> Pose3D:
        """Return the identity pose at the world origin."""
        return cls(position=np.zeros(3, dtype=np.float64), rotation=np.eye(3))

    @classmethod
    def from_quat_wxyz(
        cls, position: NDArray[np.floating], quat_wxyz: NDArray[np.floating]
    ) -> Pose3D:
        """Construct a ``Pose3D`` from a world position and ``(w, x, y, z)`` quaternion."""
        return cls(
            position=np.asarray(position, dtype=np.float64),
            rotation=quat_wxyz_to_matrix(quat_wxyz),
        )

    @property
    def quaternion_wxyz(self) -> NDArray[np.float64]:
        """Return the orientation as a canonical ``(w, x, y, z)`` unit quaternion."""
        q = np.roll(Rotation.from_matrix(self.rotation).as_quat(), 1).astype(np.float64)
        if q[0] < 0:
            q = -q
        return q

    def to_local(self, points: NDArray[np.floating]) -> NDArray[np.float64]:
        """Transform world-frame 3D points ``(..., 3)`` into this local frame."""
        pts = np.asarray(points, dtype=np.float64)
        return (pts - self.position) @ self.rotation

    def to_local_vectors(self, vectors: NDArray[np.floating]) -> NDArray[np.float64]:
        """Rotate free world-frame 3D vectors ``(..., 3)`` into this local frame."""
        vecs = np.asarray(vectors, dtype=np.float64)
        return vecs @ self.rotation

    def to_world(self, points: NDArray[np.floating]) -> NDArray[np.float64]:
        """Transform local-frame 3D points ``(..., 3)`` into world coordinates."""
        pts = np.asarray(points, dtype=np.float64)
        return pts @ self.rotation.T + self.position

    def to_world_vectors(self, vectors: NDArray[np.floating]) -> NDArray[np.float64]:
        """Rotate free local-frame 3D vectors ``(..., 3)`` into world coordinates."""
        vecs = np.asarray(vectors, dtype=np.float64)
        return vecs @ self.rotation.T


@dataclass(frozen=True)
class WorkspaceBounds:
    """Axis-aligned 3D domain bounds used by grid-based contact backends."""

    lower: tuple[float, float, float]
    upper: tuple[float, float, float]

    def __post_init__(self) -> None:
        lo = np.asarray(self.lower, dtype=np.float64)
        hi = np.asarray(self.upper, dtype=np.float64)
        if lo.shape != (3,) or hi.shape != (3,):
            raise ValueError("WorkspaceBounds lower and upper must be 3-tuples")
        if not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo >= hi):
            raise ValueError("WorkspaceBounds must satisfy finite lower < upper")


@dataclass
class GelEntityHandle:
    """Opaque handle to a gel entity spawned in a Genesis scene by a backend."""

    gel_entity: Any
    spec: GelSpec
    mount_pose: Pose3D
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class BoundDiscretization:
    """Post-build binding of a gel's discrete representation to surface and markers."""

    rest_surface_m: NDArray[np.float64]
    surface_faces: NDArray[np.intp]
    marker_binding: MarkerBinding
    sample_world_surface: Callable[[], NDArray[np.float64]]
    sample_backend_nodes: Callable[[], NDArray[np.float64]] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class ContactBackend(ABC):
    """Abstract base class for tactile gel discretization and contact coupling."""

    name: ClassVar[str]
    backend_id: ClassVar[str]
    requires_cuda: ClassVar[bool] = False
    manual_reaction_wrench: ClassVar[bool] = True

    @abstractmethod
    def substeps(self, spec: GelSpec, dt_s: float) -> int:
        """Compute the number of physical substeps per simulation step ``dt_s``."""

    @abstractmethod
    def solver_options(
        self,
        spec: GelSpec,
        dt_s: float,
        *,
        workspace: WorkspaceBounds | None = None,
        rigid_pairs: bool = False,
        rigid_integrator: Any = None,
    ) -> dict[str, Any]:
        """Return keyword arguments passed to ``gs.Scene(...)`` for this backend."""

    @abstractmethod
    def rigid_material(
        self,
        role: RigidRole,
        *,
        friction: float = 0.5,
        coup_friction: float | None = None,
        rho: float | None = None,
        gravity_compensation: float = 0.0,
        coup_links: list[str] | None = None,
        coup_collision_links: list[str] | None = None,
    ) -> Any:
        """Create a Genesis rigid material configured for ``role`` on this backend."""

    def on_scene_created(self, scene: Any) -> None:
        """Optional hook called immediately after ``gs.Scene(...)`` is instantiated."""

    @abstractmethod
    def spawn_gel(
        self,
        scene: Any,
        spec: GelSpec,
        pose: Pose3D,
        *,
        patch: ContactPatch | None = None,
        scratch_dir: Path,
        visible: bool = True,
    ) -> GelEntityHandle:
        """Add one gel entity to ``scene`` before ``scene.build()``."""

    def prepare_bond(
        self,
        handle: GelEntityHandle,
        pose_fn: Callable[[], Pose3D] | None,
        initial_pose: Pose3D,
    ) -> None:
        """Optional pre-build hook registering a live mount pose callback for a gel."""
        if pose_fn is not None:
            handle.extra["pose_fn"] = pose_fn

    @abstractmethod
    def bind_gel(
        self,
        handle: GelEntityHandle,
        host_link: Any,
        mount_pose: Pose3D,
        markers_local: NDArray[np.floating],
        *,
        fixed: bool,
        patch: ContactPatch | None = None,
    ) -> BoundDiscretization:
        """Bind a built gel entity to its backing link, rest surface, and markers."""

    @abstractmethod
    def sample_contacts(
        self, target_links: Sequence[Any] | None = None
    ) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
        """Sample last-substep ``(world_points_m, world_forces_n)`` per registered gel."""

    def mark_ready(self) -> None:
        """Signal that initial poses are configured and stepping may begin."""

    def reset(self) -> None:
        """Clear any cached per-step contact state."""


class BackendRegistry:
    """Registry mapping canonical names and aliases to ``ContactBackend`` subclasses."""

    def __init__(self) -> None:
        self._classes: dict[str, type[ContactBackend]] = {}
        self._order: dict[str, tuple[int, int]] = {}
        self._aliases: dict[str, str] = {}

    def register[T: ContactBackend](
        self,
        cls: type[T],
        *,
        aliases: Sequence[str] = (),
        order: int = 100,
    ) -> type[T]:
        """Register a ``ContactBackend`` subclass and optional name aliases."""
        if not isinstance(cls, type) or not issubclass(cls, ContactBackend):
            raise TypeError(f"{cls!r} must be a ContactBackend subclass")
        backend_name = getattr(cls, "name", "")
        if not isinstance(backend_name, str) or not backend_name:
            raise ValueError(
                f"{cls.__name__} must define a non-empty class attribute 'name'"
            )
        if backend_name in self._classes and self._classes[backend_name] is not cls:
            raise ValueError(f"Backend {backend_name!r} is already registered")
        if backend_name not in self._order:
            self._order[backend_name] = (order, len(self._order))
        self._classes[backend_name] = cls
        for alias in aliases:
            if not alias or alias == backend_name:
                continue
            existing = self._aliases.get(alias)
            if existing is not None and existing != backend_name:
                raise ValueError(
                    f"Alias {alias!r} is already registered for {existing!r}"
                )
            self._aliases[alias] = backend_name
        return cls

    def resolve(self, name: str) -> str:
        """Resolve a canonical name or alias to its canonical backend name."""
        key = name.strip().lower()
        canonical = self._aliases.get(key, key)
        if canonical not in self._classes:
            available = ", ".join(self.names())
            raise ValueError(f"Unknown backend {name!r}, choose from {available}")
        return canonical

    def get(self, name: str) -> type[ContactBackend]:
        """Look up the ``ContactBackend`` class registered for ``name``."""
        return self._classes[self.resolve(name)]

    def create(self, name: str, **kwargs: Any) -> ContactBackend:
        """Instantiate the registered ``ContactBackend`` for ``name``."""
        return self.get(name)(**kwargs)

    def names(self) -> tuple[str, ...]:
        """Return canonical backend names in deterministic display order."""
        return tuple(sorted(self._classes, key=self._order.__getitem__))

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        key = name.strip().lower()
        return key in self._classes or key in self._aliases

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())

    def __len__(self) -> int:
        return len(self._classes)


_REGISTRY = BackendRegistry()
BACKENDS: tuple[str, ...] = ()


@overload
def register_backend[T: ContactBackend](cls: type[T]) -> type[T]: ...


@overload
def register_backend[T: ContactBackend](
    cls: None = None, *, aliases: Sequence[str] = (), order: int = 100
) -> Callable[[type[T]], type[T]]: ...


def register_backend[T: ContactBackend](
    cls: type[T] | None = None,
    *,
    aliases: Sequence[str] = (),
    order: int = 100,
) -> type[T] | Callable[[type[T]], type[T]]:
    """Class decorator registering a ``ContactBackend`` subclass globally."""

    def _decorator(target: type[T]) -> type[T]:
        global BACKENDS
        registered = _REGISTRY.register(target, aliases=aliases, order=order)
        BACKENDS = _REGISTRY.names()
        return registered

    if cls is not None:
        return _decorator(cls)
    return _decorator


def create_backend(name: str, **kwargs: Any) -> ContactBackend:
    """Create a registered ``ContactBackend`` by canonical name or alias."""
    return _REGISTRY.create(name, **kwargs)
