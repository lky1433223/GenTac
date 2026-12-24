"""Benchmark actor declarations bound to Genesis entities after scene build."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .transforms import Pose

if TYPE_CHECKING:
    from genesis.engine.entities import RigidEntity


class Actor:
    """A declared asset with an initial pose and body-local reference points."""

    def __init__(self, name: str, asset: str, pose: Pose, density: float) -> None:
        self.name = name
        self.asset = asset
        self.initial = pose.clone()
        self.density = density
        self.entity: RigidEntity | None = None
        self.points: dict[str, list[np.ndarray]] = defaultdict(list)
        self.grasp_world: np.ndarray | None = None

    def set_pose(self, pose: Pose) -> None:
        """Set the sampled initial pose before Genesis builds the scene."""
        if self.entity is not None:
            raise RuntimeError("Actor poses must be sampled before building Genesis")
        self.initial = pose.clone()

    def get_pose(self, type: str = "pose") -> Pose | np.ndarray:
        """Read a fresh pose so task-side edits cannot move a simulated body."""
        if self.entity is None:
            matrix = self.initial.to_transformation_matrix()
        else:
            from .env import transform

            matrix = transform(self.entity)
        return matrix if type == "matrix" else Pose.from_matrix(matrix)

    def register_point(self, pose: Pose, type: str) -> int:
        """Register a world pose in the actor frame."""
        world = pose.to_transformation_matrix()
        if type == "contact":
            self.grasp_world = world
        self.points[type].append(np.linalg.inv(self.get_pose("matrix")) @ world)
        return len(self.points[type]) - 1

    def get_point(self, type: str, idx: int, ret: str = "pose") -> Pose | np.ndarray:
        """Resolve a registered point using the live actor transform."""
        world = self.get_pose("matrix") @ self.points[type][idx]
        return world if ret == "matrix" else Pose.from_matrix(world)

    def iter_point(self, type: str, ret: str = "pose") -> Iterator:
        """Yield indexed reference points for grasp selection."""
        for i in range(len(self.points[type])):
            yield i, self.get_point(type, i, ret)


class ActorManager:
    """Resolve upstream USD asset identifiers to the migrated mesh stems."""

    def __init__(self) -> None:
        self.actors: list[Actor] = []

    def add_from_usd_file(
        self, name: str, asset_path: str, pose: Pose, density: float = 1e3
    ) -> Actor:
        """Declare an asset without requiring Isaac or a USD runtime."""
        actor = Actor(name, Path(asset_path).stem, pose, density)
        self.actors.append(actor)
        return actor
