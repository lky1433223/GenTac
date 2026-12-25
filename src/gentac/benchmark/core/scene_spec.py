"""Suite-agnostic scene specification and hook protocol for benchmark environments."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import trimesh

if TYPE_CHECKING:
    import genesis as gs

    from .env import Environment
    from .task import BaseTask


@dataclass
class SceneActors:
    """Genesis entities and metadata created by a suite's scene hook."""

    entities: list[Any]
    visual_meshes: list[trimesh.Trimesh]
    densities: list[float]
    contact_mesh: trimesh.Trimesh | None = None
    primary_entity: Any | None = None
    fixed_actor_names: list[str] = field(default_factory=list)
    actor_handles: dict[str, Any] = field(default_factory=dict)


class SceneHooks(Protocol):
    """Suite-specific scene construction, cameras, and recording hooks."""

    def lighting(self) -> gs.options.VisOptions:
        """Return Genesis visualization and illumination options."""
        ...

    def add_support(self, scene: gs.Scene, *, ipc: bool = False) -> None:
        """Add tabletop or static floor support geometry to ``scene``."""
        ...

    def add_actors(
        self,
        scene: gs.Scene,
        task: BaseTask,
        coupling_friction: float | None,
        *,
        ipc: bool = False,
    ) -> SceneActors:
        """Spawn task actors into ``scene`` and return handles and visual meshes."""
        ...

    def add_cameras(self, scene: gs.Scene, task: BaseTask) -> tuple[Any, Any]:
        """Add head and wrist recording cameras to ``scene``."""
        ...

    def plate_geometry(self) -> dict[str, np.ndarray]:
        """Return tabletop visual mesh arrays for offline playback, or empty dict."""
        ...

    def recording_metadata(self, task: BaseTask) -> dict[str, Any]:
        """Return suite-specific metadata fields merged into ``run.json``."""
        ...

    def initial_qpos(self, task: BaseTask) -> np.ndarray | None:
        """Return optional 9-DOF initial robot joint positions, or None for default."""
        ...

    def post_step_hooks(self, env: Environment) -> list[Callable[[Environment], None]]:
        """Return callbacks invoked after each physics step."""
        ...

    def on_reset(self, env: Environment) -> None:
        """Reset suite-specific runtime monitors when replaying an episode."""
        ...


__all__ = ["SceneActors", "SceneHooks"]
