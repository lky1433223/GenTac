"""Unified sensor mounting targets, mounted sensor readings, and installer."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from .presets import SensorSpec
from .readings import TactileReading, contact_readings, surface_force_map
from .spec import ContactPatch, HousingSpec

if TYPE_CHECKING:
    from ..backends.base import (
        BoundDiscretization,
        ContactBackend,
        GelEntityHandle,
        Pose3D,
    )


def _to_numpy(value: Any) -> NDArray[np.float64]:
    """Convert a Genesis tensor or array-like object into a float64 NumPy copy."""
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy().astype(np.float64, copy=True)
    return np.asarray(value, dtype=np.float64).copy()


class MountTarget(ABC):
    """Abstract mechanical mounting target for a tactile sensor gel."""

    is_mobile: ClassVar[bool]

    @abstractmethod
    def prepare(self, scene: Any, spec: SensorSpec, scratch_dir: Path) -> Any:
        """Create or prepare backing structures in ``scene`` before ``scene.build()``."""

    @abstractmethod
    def host_link(self) -> Any:
        """Return the Genesis rigid link that anchors the gel's bonded face."""

    @abstractmethod
    def world_pose(self) -> Pose3D:
        """Return the current sensor-frame pose in world coordinates."""

    def initial_world_pose(self) -> Pose3D:
        """Return the sensor-frame pose used to spawn the gel before ``scene.build()``."""
        return self.world_pose()

    def apply_reaction_wrench(
        self,
        world_points: NDArray[np.float64],
        world_forces: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Transfer measured gel contact wrench back onto a mobile host link."""
        del world_points, world_forces
        return np.zeros(6, dtype=np.float64)


class FixedBenchMount(MountTarget):
    """Stationary bench mount creating the sensor housing and optional acrylic plate."""

    is_mobile: ClassVar[bool] = False

    def __init__(
        self,
        housing: HousingSpec,
        capture_camera: bool = False,
        *,
        pose: Pose3D | None = None,
    ) -> None:
        from ..backends.base import Pose3D

        self.housing = housing
        self.capture_camera = capture_camera
        self._pose: Pose3D = Pose3D.identity() if pose is None else pose
        self.backing_entity: Any = None
        self.housing_size_m: tuple[float, float, float] | None = None
        self.housing_center_m: tuple[float, float, float] | None = None

    def prepare(self, scene: Any, spec: SensorSpec, scratch_dir: Path) -> Any:
        """Add the stationary housing and optional support plate to ``scene``."""
        from ..sim.stage_rig import add_backing

        body, size, center = add_backing(
            scene, spec.gel, self.housing, scratch_dir, self.capture_camera
        )
        self.backing_entity = body
        self.housing_size_m = size
        self.housing_center_m = center
        return body

    def host_link(self) -> Any:
        """Return the stationary backing's base link."""
        if self.backing_entity is None:
            raise RuntimeError(
                "FixedBenchMount.prepare() must be called before host_link()"
            )
        return self.backing_entity.base_link

    def world_pose(self) -> Pose3D:
        """Return the stationary world pose (origin by default)."""
        return self._pose


class RobotLinkMount(MountTarget):
    """Mobile mount attaching a tactile sensor to a named robot link."""

    is_mobile: ClassVar[bool] = True

    def __init__(
        self,
        robot: Any,
        link_name: str,
        offset_m: NDArray[np.floating] | Sequence[float],
        rotation: NDArray[np.floating],
        side: str = "",
        *,
        initial_pose: Pose3D | None = None,
    ) -> None:
        self.robot = robot
        self.link_name = link_name
        self.offset_m = np.asarray(offset_m, dtype=np.float64).reshape(3).copy()
        self.rotation = np.asarray(rotation, dtype=np.float64).reshape(3, 3).copy()
        self.side = side
        self._initial_pose = initial_pose

    def prepare(self, scene: Any, spec: SensorSpec, scratch_dir: Path) -> None:
        """No additional backing entity is needed; the robot carries the pad."""
        del scene, spec, scratch_dir

    def host_link(self) -> Any:
        """Resolve the mounted robot link by name."""
        return self.robot.get_link(self.link_name)

    def initial_world_pose(self) -> Pose3D:
        """Return the pre-build spawn pose when supplied, else query the live link."""
        if self._initial_pose is not None:
            return self._initial_pose
        return self.world_pose()

    def world_pose(self) -> Pose3D:
        """Compute the live sensor-frame pose from the robot link's world transform."""
        from ..backends.base import Pose3D, quat_wxyz_to_matrix

        link = self.host_link()
        pos = _to_numpy(link.get_pos()).reshape(3)
        rot = quat_wxyz_to_matrix(_to_numpy(link.get_quat()).reshape(4))
        return Pose3D(
            position=pos + rot @ self.offset_m,
            rotation=rot @ self.rotation,
        )

    def apply_reaction_wrench(
        self,
        world_points: NDArray[np.float64],
        world_forces: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Apply the net gel contact wrench to the mounted robot link."""
        wrench = np.zeros(6, dtype=np.float64)
        if len(world_points) == 0:
            return wrench
        link = self.host_link()
        pivot = _to_numpy(link.get_pos()).reshape(3)
        wrench[:3] = world_forces.sum(axis=0)
        wrench[3:] = np.cross(world_points - pivot, world_forces).sum(axis=0)
        self.robot.apply_links_external_wrench(
            force=wrench[None, :3],
            torque=wrench[None, 3:],
            links_idx_local=[link.idx_local],
        )
        return wrench


@dataclass
class PendingMount:
    """Sensor registered with ``SensorInstaller`` before ``scene.build()``."""

    name: str
    spec: SensorSpec
    mount: MountTarget
    handle: GelEntityHandle
    patch: ContactPatch | None
    force_resolution: tuple[int, int]
    reference_m: NDArray[np.float64]


@dataclass
class MountedSensor:
    """Bound tactile sensor providing unified physical readings in sensor coordinates."""

    spec: SensorSpec
    mount: MountTarget
    handle: GelEntityHandle
    bound: BoundDiscretization
    force_resolution: tuple[int, int] = (12, 12)
    reference_m: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    name: str = ""
    _world_contact_points: NDArray[np.float64] = field(
        default_factory=lambda: np.empty((0, 3), dtype=np.float64),
        init=False,
        repr=False,
    )
    _world_contact_forces: NDArray[np.float64] = field(
        default_factory=lambda: np.empty((0, 3), dtype=np.float64),
        init=False,
        repr=False,
    )

    def __post_init__(self) -> None:
        self.reference_m = (
            np.asarray(self.reference_m, dtype=np.float64).reshape(3).copy()
        )

    def world_pose(self) -> Pose3D:
        """Return this sensor's current world-frame pose."""
        return self.mount.world_pose()

    def set_world_contacts(
        self,
        points: NDArray[np.floating],
        forces: NDArray[np.floating],
    ) -> None:
        """Cache world-frame contact centroids (m) and forces on the gel (N)."""
        pts = np.asarray(points, dtype=np.float64)
        frc = np.asarray(forces, dtype=np.float64)
        if pts.size == 0 and frc.size == 0:
            self._world_contact_points = np.empty((0, 3), dtype=np.float64)
            self._world_contact_forces = np.empty((0, 3), dtype=np.float64)
            return
        if pts.ndim != 2 or pts.shape[1] != 3 or frc.shape != pts.shape:
            raise ValueError(
                "Contact points and forces must have matching (N, 3) shapes"
            )
        self._world_contact_points = pts.copy()
        self._world_contact_forces = frc.copy()

    def apply_reaction_wrench(self) -> NDArray[np.float64]:
        """Transfer cached world-frame contact loads to the host mount link."""
        return self.mount.apply_reaction_wrench(
            self._world_contact_points, self._world_contact_forces
        )

    def read(self, *, include_backend_nodes: bool = False) -> TactileReading:
        """Read surface geometry, marker motion, force map, and wrench in local frame."""
        pose = self.world_pose()
        world_surface = self.bound.sample_world_surface()
        local_surface = pose.to_local(world_surface)
        marker_xyz, marker_disp = self.bound.marker_binding.sample(local_surface)

        local_points = pose.to_local(self._world_contact_points)
        local_forces = pose.to_local_vectors(self._world_contact_forces)
        loads = contact_readings(
            local_points,
            local_forces,
            self.spec.gel.size_m,
            self.force_resolution,
            (
                float(self.reference_m[0]),
                float(self.reference_m[1]),
                float(self.reference_m[2]),
            ),
        )
        force_map = loads["contact_force_map_n"]
        wrench = loads["contact_wrench"]

        surf_force_map: NDArray[np.float64] | None = None
        if self.spec.gel.crown_m > 0.0:
            surf_force_map = surface_force_map(
                force_map[None], self.spec.gel.size_m[1], self.spec.gel.crown_m
            )["contact_surface_force_map_n"][0]

        backend_nodes: NDArray[np.float64] | None = None
        if include_backend_nodes and self.bound.sample_backend_nodes is not None:
            backend_nodes = pose.to_local(self.bound.sample_backend_nodes())

        return TactileReading(
            surface_xyz_m=local_surface,
            marker_xyz_m=marker_xyz,
            marker_disp_m=marker_disp,
            force_map_n=force_map,
            wrench=wrench,
            contact_points_local_m=local_points,
            contact_forces_local_n=local_forces,
            surface_force_map_n=surf_force_map,
            backend_nodes_m=backend_nodes,
        )


class SensorInstaller:
    """Coordinates pre-build spawning, post-build binding, contact updates, and feedback."""

    def __init__(
        self,
        scene: Any,
        backend: ContactBackend,
        scratch_dir: Path,
    ) -> None:
        self.scene = scene
        self.backend = backend
        self.scratch_dir = scratch_dir
        self._pending: list[PendingMount] = []
        self._mounted: dict[str, MountedSensor] = {}

    @property
    def sensors(self) -> dict[str, MountedSensor]:
        """Mounted sensors indexed by registration name."""
        return dict(self._mounted)

    def add(
        self,
        spec: SensorSpec,
        mount: MountTarget,
        *,
        patch: ContactPatch | None = None,
        force_resolution: tuple[int, int] = (12, 12),
        reference_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        name: str = "",
        visible: bool = True,
    ) -> PendingMount:
        """Prepare ``mount`` and spawn the gel entity before ``scene.build()``."""
        mount_name = (
            name or getattr(mount, "side", "") or f"sensor_{len(self._pending)}"
        )
        if any(item.name == mount_name for item in self._pending):
            raise ValueError(f"Duplicate mounted sensor name: {mount_name!r}")

        mount.prepare(self.scene, spec, self.scratch_dir)
        initial_pose = mount.initial_world_pose()
        handle = self.backend.spawn_gel(
            self.scene,
            spec.gel,
            initial_pose,
            patch=patch,
            scratch_dir=self.scratch_dir,
            visible=visible,
        )
        self.backend.prepare_bond(
            handle,
            mount.world_pose if mount.is_mobile else None,
            initial_pose,
        )
        pending = PendingMount(
            name=mount_name,
            spec=spec,
            mount=mount,
            handle=handle,
            patch=patch,
            force_resolution=force_resolution,
            reference_m=np.asarray(reference_m, dtype=np.float64).reshape(3),
        )
        self._pending.append(pending)
        return pending

    def finalize(self) -> dict[str, MountedSensor]:
        """Bind all pending gels to their host links and markers after ``scene.build()``."""
        self._mounted.clear()
        for item in self._pending:
            host_link = item.mount.host_link()
            mount_pose = item.mount.world_pose()
            markers_local = item.spec.markers.positions(item.spec.gel)
            bound = self.backend.bind_gel(
                item.handle,
                host_link,
                mount_pose,
                markers_local,
                fixed=not item.mount.is_mobile,
                patch=item.patch,
            )
            self._mounted[item.name] = MountedSensor(
                spec=item.spec,
                mount=item.mount,
                handle=item.handle,
                bound=bound,
                force_resolution=item.force_resolution,
                reference_m=item.reference_m,
                name=item.name,
            )
        return dict(self._mounted)

    def step_feedback(self) -> dict[str, NDArray[np.float64]]:
        """Apply delayed reaction wrenches to mobile mounts when backend requires it."""
        wrenches: dict[str, NDArray[np.float64]] = {}
        for name, sensor in self._mounted.items():
            if self.backend.manual_reaction_wrench and sensor.mount.is_mobile:
                wrenches[name] = sensor.apply_reaction_wrench()
            else:
                wrenches[name] = np.zeros(6, dtype=np.float64)
        return wrenches

    def update_contacts(self, target_links: Sequence[Any] | None = None) -> None:
        """Sample backend contacts once and dispatch each slice to its ``MountedSensor``."""
        if not self._mounted:
            return
        samples = self.backend.sample_contacts(target_links)
        if len(samples) != len(self._mounted):
            raise RuntimeError(
                f"Backend returned {len(samples)} contact slices for "
                f"{len(self._mounted)} mounted sensors"
            )
        for sensor, (points, forces) in zip(
            self._mounted.values(), samples, strict=True
        ):
            sensor.set_world_contacts(points, forces)
