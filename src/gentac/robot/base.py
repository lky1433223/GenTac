"""Abstract gripper embodiment and gripper command data structures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from ..backends.base import Pose3D
from ..sensors.spec import GelSpec, HousingSpec


def to_numpy(value: Any) -> NDArray[np.float64]:
    """Convert a Genesis tensor or array-like object into a float64 NumPy copy."""
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().astype(np.float64, copy=True)
    return np.asarray(value, dtype=np.float64).copy()


@dataclass(frozen=True)
class GripperCommand:
    """Single-step gripper command supporting position/velocity or inward force."""

    opening_m: float | None = None
    velocity_m_s: float = 0.0
    inward_force_n: float | None = None


class GripperEmbodiment(ABC):
    """Abstract robot gripper embodiment describing finger geometry and mounting."""

    name: ClassVar[str]
    finger_link_names: ClassVar[tuple[str, ...]]
    finger_rotation: ClassVar[NDArray[np.float64]]

    @abstractmethod
    def prepare_mjcf(
        self,
        directory: Path,
        gel: GelSpec | None = None,
        housing: HousingSpec | None = None,
        **kwargs: Any,
    ) -> Path | tuple[Path, float]:
        """Materialize a patched robot MJCF file for tactile or rigid finger pads."""

    @abstractmethod
    def configure_dofs(self, entity: Any) -> list[int]:
        """Configure gripper actuator gains and force limits and return DOF indices."""

    @abstractmethod
    def bond_offset(
        self,
        housing: HousingSpec,
        finger_offset: NDArray[np.floating] | None = None,
    ) -> NDArray[np.float64]:
        """Compute the gel bonded-face origin offset in the authored finger frame."""

    @abstractmethod
    def finger_pose(
        self,
        entity: Any,
        link_name: str,
        offset: NDArray[np.floating],
    ) -> Pose3D:
        """Compute the sensor-frame world pose for ``link_name`` at ``offset``."""
