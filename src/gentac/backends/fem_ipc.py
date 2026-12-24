"""FEM + IPC contact backend and libuipc coupler for Genesis 1.4.6 on CUDA."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

import genesis as gs
import numpy as np
from genesis.engine.couplers import IPCCoupler
from genesis.engine.entities.rigid_entity.rigid_entity import (
    compute_forward_kinematics,
)
from numpy.typing import NDArray

from ..sensors.geometry import make_gel_mesh
from ..sensors.markers import MarkerBinding, bind_markers
from ..sensors.spec import ContactPatch, GelSpec
from .base import (
    BoundDiscretization,
    ContactBackend,
    GelEntityHandle,
    Pose3D,
    RigidRole,
    WorkspaceBounds,
    register_backend,
)

DEFAULT_STEP_S = 0.002
CONTACT_DISTANCE_M = 0.0002
BOND_STRENGTH = 100.0
IPC_EPS_VELOCITY = 0.01
IPC_PAD_TRANSLATION_STRENGTH = 0.6
IPC_PAD_ROTATION_STRENGTH = 10.0
CONTACT_SOURCE = "libuipc normal and friction energy gradients on deformed vertices"


def benchmark_backend(sensor: str, contact: str) -> str:
    """Resolve the benchmark contact selector to its saved backend identifier."""
    if contact == "ipc":
        return "genesis-rigid-ipc" if sensor == "rigid" else "genesis-fem-ipc"
    if contact != "default":
        raise ValueError("Choose default or ipc contact")
    return "genesis-rigid" if sensor == "rigid" else "genesis-fem-sap"


def require_ipc(device: str) -> None:
    """Validate IPC's optional CUDA and ``pyuipc`` runtime before building a scene."""
    if device.strip().lower() != "cuda":
        raise ValueError("FEM + IPC requires device='cuda'")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("FEM + IPC requires a visible NVIDIA CUDA device")
    try:
        from uipc.core import ContactSystemFeature  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            "FEM + IPC requires pyuipc with ContactSystemFeature; install pyuipc."
        ) from error


def _animate_bond(
    pose_fn: Callable[[], Pose3D] | None,
    initial_pose: Pose3D,
    indices: NDArray[np.intp],
    local_bonded: NDArray[np.float64],
    info: Any,
) -> None:
    """Update IPC ``aim_position`` targets for a fixed or moving bonded face."""
    import uipc

    vertices = info.geo_slots()[0].geometry().vertices()
    pose = pose_fn() if pose_fn is not None else initial_pose
    targets = uipc.view(vertices.find(uipc.builtin.aim_position)).reshape(-1, 3)
    targets[indices] = pose.to_world(local_bonded)


class GenTacIPCCoupler(IPCCoupler):
    """Generalized libuipc coupler supporting FEM gel bonds and rigid-IPC pads."""

    def __init__(
        self,
        scene: Any,
        *,
        bond_strength: float = BOND_STRENGTH,
        robot: Any = None,
        home_qpos: NDArray[np.floating] | None = None,
        primary_entity: Any = None,
        rigid_pad_links: Sequence[str] = (),
    ) -> None:
        super().__init__(scene.sim, scene.sim.coupler.options)
        self.bond_strength = bond_strength
        self.robot = robot
        self.home_qpos = (
            None
            if home_qpos is None
            else np.asarray(home_qpos, dtype=np.float64).copy()
        )
        self.primary_entity = primary_entity
        self.rigid_pad_links = tuple(rigid_pad_links)
        self.bonds: dict[Any, tuple[Callable[[], Pose3D] | None, Pose3D]] = {}
        self.pad_slots: list[Any] = []
        self.contacts: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
        self.primary_pad_forces = np.zeros((max(len(self.rigid_pad_links), 2), 3))
        self.ready = False

    def configure_rigid_pads(
        self,
        robot: Any,
        home_qpos: NDArray[np.floating] | None,
        *,
        primary_entity: Any = None,
        pad_links: Sequence[str] = ("left_finger", "right_finger"),
    ) -> None:
        """Configure rigid-IPC HOME seeding and pad contact tracking before build."""
        self.robot = robot
        self.home_qpos = (
            None
            if home_qpos is None
            else np.asarray(home_qpos, dtype=np.float64).copy()
        )
        self.primary_entity = primary_entity
        self.rigid_pad_links = tuple(pad_links)
        self.primary_pad_forces = np.zeros((max(len(self.rigid_pad_links), 2), 3))

    def attach_gel(
        self,
        gel: Any,
        pose_fn: Callable[[], Pose3D] | None,
        initial_pose: Pose3D,
    ) -> None:
        """Register one FEM gel and its fixed or live bond frame before scene build."""
        self.bonds[gel] = (pose_fn, initial_pose)

    def _add_rigid_geoms_to_ipc(self, links_pos: Any, links_quat: Any) -> None:
        # IPC normally seeds its ABD poses at Genesis's neutral configuration.
        # In rigid-IPC mode, seed the coupled fingers at the configured HOME qpos.
        if not self.bonds and self.robot is not None and self.home_qpos is not None:
            entities = self.rigid_solver.entities
            qpos = np.concatenate(
                [
                    self.home_qpos if entity is self.robot else entity.init_qpos
                    for entity in entities
                ]
            )
            links_pos, links_quat, *_ = compute_forward_kinematics(
                entities, n_envs=1, qpos=qpos[None]
            )
        super()._add_rigid_geoms_to_ipc(links_pos, links_quat)
        if not self.bonds and self.robot is not None and self.rigid_pad_links:
            self.pad_slots = [
                self._abd_slots_by_link[self.robot.get_link(name)][0]
                for name in self.rigid_pad_links
            ]
            self.primary_pad_forces = np.zeros((len(self.pad_slots), 3))

    def _add_fem_entities_to_ipc(self) -> None:
        import uipc
        from uipc.backend import SceneVisitor
        from uipc.constitution import SoftPositionConstraint

        super()._add_fem_entities_to_ipc()
        constraint = SoftPositionConstraint()
        self._ipc_constitution_tabular.insert(constraint)
        slots = {slot.id(): slot for slot in SceneVisitor(self._ipc_scene).geometries()}
        for index, gel in enumerate(self.fem_solver.entities):
            pose_fn, initial_pose = self.bonds[gel]
            (obj,) = self._ipc_objects.find(f"fem_{index}_0")
            slot = slots[int(obj.geometries().ids()[0])]
            mesh = slot.geometry()
            local = initial_pose.to_local(mesh.positions().view().reshape(-1, 3))
            indices = np.flatnonzero(np.isclose(local[:, 2], 0.0, atol=1e-8))
            if not len(indices):
                raise RuntimeError("The IPC gel has no vertices on its bonded face")
            constraint.apply_to(mesh, self.bond_strength)
            attributes = mesh.vertices()
            uipc.view(attributes.find(uipc.builtin.is_constrained)).reshape(-1)[
                indices
            ] = 1
            self._ipc_animator.insert(
                obj,
                partial(
                    _animate_bond,
                    pose_fn,
                    initial_pose,
                    indices,
                    local[indices].copy(),
                ),
            )
            self.pad_slots.append(slot)

    def _finalize_ipc(self) -> None:
        import uipc
        from uipc.core import ContactSystemFeature

        super()._finalize_ipc()
        self.contact_feature = self._ipc_world.features().find(ContactSystemFeature)
        if not self._ipc_world.is_valid() or self.contact_feature is None:
            raise RuntimeError(
                "IPC world failed initialization or has no contact gradient feature"
            )
        self.contact_types = self.contact_feature.contact_primitive_types()
        if not self.bonds and self.primary_entity is not None:
            mesh = self._abd_slots_by_link[self.primary_entity.base_link][0].geometry()
            self.primary_vertex_start = int(
                mesh.meta().find(uipc.builtin.global_vertex_offset).view().item()
            )
            self.primary_vertex_end = self.primary_vertex_start + len(
                mesh.positions().view()
            )

    def couple(self, f: int) -> None:
        """Wait for initial poses to be set before advancing the IPC world."""
        # Scene.build() runs a neutral compilation step; guard against advancing
        # IPC before HOME qpos is applied.
        if self.ready:
            super().couple(f)

    def reset(self, envs_idx: Any = None) -> None:
        """Recover frame zero and clear the previous episode's contact loads."""
        super().reset(envs_idx)
        self.contacts.clear()
        self.primary_pad_forces.fill(0.0)

    def _apply_abd_coupling_forces(self) -> None:
        # Sample IPC vertex contact gradients for feedback and recording.
        # Robot links drive IPC through compliant SoftTransformConstraints
        # (two_way_coupling=False) so stiff barrier gradients do not destabilize
        # Genesis rigid-body integration.
        self.contacts = self._sample_contacts()

    def _sample_contacts(
        self,
    ) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
        import uipc

        if not self._ipc_world.is_valid():
            raise RuntimeError("IPC contact solve failed")
        self.primary_pad_forces.fill(0.0)
        pads = []
        for slot in self.pad_slots:
            mesh = slot.geometry()
            offset = int(
                mesh.meta().find(uipc.builtin.global_vertex_offset).view().item()
            )
            (world,) = uipc.geometry.apply_transform(mesh)
            positions = world.positions().view().reshape(-1, 3).copy()
            pads.append((offset, positions, np.zeros_like(positions)))
        gradient = uipc.geometry.Geometry()
        inv_dt2 = self.sim.substep_dt**2
        for contact_type in self.contact_types:
            self.contact_feature.contact_gradient(contact_type, gradient)
            attributes = gradient.instances()
            indices = attributes.find("i").view().reshape(-1)
            values = attributes.find("grad").view().reshape(-1, 3)
            # Simplex exporters preserve each primitive's contiguous vertex rows.
            # Only object-pad pairs contribute to rigid-IPC grip feedback.
            primary_pair = None
            if (
                not self.bonds
                and self.primary_entity is not None
                and not contact_type.startswith("PH")
            ):
                arity = {"PT": 4, "EE": 4, "PE": 3, "PP": 2}[contact_type[:2]]
                primary_vertex = (indices >= self.primary_vertex_start) & (
                    indices < self.primary_vertex_end
                )
                primary_pair = np.repeat(
                    primary_vertex.reshape(-1, arity).any(1), arity
                )
            for side, (offset, positions, forces) in enumerate(pads):
                selected = (indices >= offset) & (indices < offset + len(positions))
                np.add.at(forces, indices[selected] - offset, values[selected])
                if primary_pair is not None:
                    self.primary_pad_forces[side] -= (
                        values[selected & primary_pair].sum(axis=0) / inv_dt2
                    )
        result: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
        for _, positions, gradients in pads:
            active = np.any(gradients != 0, axis=1)
            result.append((positions[active], gradients[active] / -inv_dt2))
        return result


@dataclass(frozen=True)
class FemIpcConfig:
    """Tuned libuipc contact and constraint parameters matching ICC runs."""

    contact_distance_m: float = CONTACT_DISTANCE_M
    bond_strength: float = BOND_STRENGTH
    eps_velocity: float = IPC_EPS_VELOCITY
    pad_translation_strength: float = IPC_PAD_TRANSLATION_STRENGTH
    pad_rotation_strength: float = IPC_PAD_ROTATION_STRENGTH
    linear_system_solver: str = "linear_pcg"
    two_way_coupling: bool = False
    substeps: int = 2
    hydroelastic_modulus_pa: float = 35_000.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.contact_distance_m) or self.contact_distance_m <= 0:
            raise ValueError("IPC contact_distance_m must be finite and positive")
        if not np.isfinite(self.bond_strength) or self.bond_strength <= 0:
            raise ValueError("IPC bond_strength must be finite and positive")
        if not np.isfinite(self.eps_velocity) or self.eps_velocity <= 0:
            raise ValueError("IPC eps_velocity must be finite and positive")
        if self.substeps < 1:
            raise ValueError("IPC substeps must be at least 1")


@register_backend(aliases=("fem_ipc",), order=30)
class FemIpcBackend(ContactBackend):
    """FEM + libuipc barrier contact backend for CUDA environments."""

    name: ClassVar[str] = "ipc"
    backend_id: ClassVar[str] = "genesis-fem-ipc"
    requires_cuda: ClassVar[bool] = True
    manual_reaction_wrench: ClassVar[bool] = True

    def __init__(self, config: FemIpcConfig | None = None, **overrides: Any) -> None:
        base = config or FemIpcConfig()
        self.config: FemIpcConfig = replace(base, **overrides) if overrides else base
        self._scene: Any = None
        self._coupler: GenTacIPCCoupler | None = None
        self._handles: list[GelEntityHandle] = []
        self._substep_s: float | None = None

    @property
    def coupler(self) -> GenTacIPCCoupler | None:
        """Active ``GenTacIPCCoupler`` installed on the scene, if any."""
        return self._coupler

    def substeps(self, spec: GelSpec, dt_s: float) -> int:
        """Scale substeps proportionally for step sizes larger than 2 ms."""
        del spec
        base_substeps = self.config.substeps
        return max(
            base_substeps,
            int(np.ceil(dt_s / (DEFAULT_STEP_S / base_substeps))),
        )

    def solver_options(
        self,
        spec: GelSpec,
        dt_s: float,
        *,
        workspace: WorkspaceBounds | None = None,
        rigid_pairs: bool = False,
        rigid_integrator: Any = None,
    ) -> dict[str, Any]:
        """Build ``RigidOptions`` and ``IPCCouplerOptions`` with tuned ICC constants."""
        del workspace, rigid_pairs
        cfg = self.config
        n_substeps = self.substeps(spec, dt_s)
        self._substep_s = dt_s / n_substeps
        rigid_kwargs: dict[str, Any] = {"enable_collision": False}
        if rigid_integrator is not None:
            rigid_kwargs["integrator"] = rigid_integrator
        return {
            "rigid_options": gs.options.RigidOptions(**rigid_kwargs),
            "coupler_options": gs.options.IPCCouplerOptions(
                contact_d_hat=cfg.contact_distance_m,
                contact_constitution="ipc",
                contact_friction_enable=True,
                contact_eps_velocity=cfg.eps_velocity,
                constraint_strength_translation=cfg.pad_translation_strength,
                constraint_strength_rotation=cfg.pad_rotation_strength,
                linear_system_solver=cfg.linear_system_solver,
                two_way_coupling=cfg.two_way_coupling,
            ),
        }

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
    ) -> gs.materials.Rigid:
        """Create an IPC-configured rigid material with role-specific ``coup_type``."""
        effective_coup_friction = friction if coup_friction is None else coup_friction
        if role in (RigidRole.TOOL, RigidRole.WORKPIECE):
            kwargs: dict[str, Any] = {
                "needs_coup": True,
                "coup_type": "ipc_only",
                "friction": friction,
                "coup_friction": effective_coup_friction,
                "gravity_compensation": gravity_compensation,
            }
            if rho is not None:
                kwargs["rho"] = rho
            return gs.materials.Rigid(**kwargs)
        if role is RigidRole.SUPPORT_PLANE:
            return gs.materials.Rigid(needs_coup=True, coup_type="ipc_only")
        if role is RigidRole.ROBOT_ARM:
            if coup_links:
                kwargs = {
                    "needs_coup": True,
                    "coup_type": "two_way_soft_constraint",
                    "coup_links": tuple(coup_links),
                    "friction": friction,
                    "coup_friction": effective_coup_friction,
                    "gravity_compensation": gravity_compensation,
                }
                if coup_collision_links is not None:
                    kwargs["coup_collision_links"] = tuple(coup_collision_links)
                return gs.materials.Rigid(**kwargs)
            return gs.materials.Rigid(
                needs_coup=False, gravity_compensation=gravity_compensation
            )
        if role is RigidRole.BACKING:
            kwargs = {"needs_coup": False}
            if rho is not None:
                kwargs["rho"] = rho
            return gs.materials.Rigid(**kwargs)
        raise ValueError(f"Unsupported rigid role: {role!r}")

    def on_scene_created(self, scene: Any) -> None:
        """Install ``GenTacIPCCoupler`` on ``scene`` before entities are built."""
        self._scene = scene
        self._handles.clear()
        self._coupler = GenTacIPCCoupler(scene, bond_strength=self.config.bond_strength)
        scene.sim._coupler = self._coupler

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
        """Add an FEM gel entity and register a default static IPC bond."""
        self._scene = scene
        mesh_path = scratch_dir / f"ipc_gel_{len(self._handles)}.obj"
        make_gel_mesh(spec, patch).export(mesh_path)
        one_cell_volume = spec.volume_m3 / (spec.surface_grid - 1) ** 2
        gel = scene.add_entity(
            gs.morphs.Mesh(
                file=str(mesh_path),
                pos=tuple(pose.position),
                quat=tuple(pose.quaternion_wxyz),
                nobisect=False,
                maxvolume=one_cell_volume / 12,
                decimate=False,
                convexify=False,
            ),
            material=gs.materials.FEM.Elastic(
                E=spec.young_pa,
                nu=spec.poisson,
                rho=spec.density,
                friction_mu=spec.friction,
                model=spec.model,
                hydroelastic_modulus=self.config.hydroelastic_modulus_pa,
            ),
            surface=gs.surfaces.Default(color=spec.exterior_rgba, smooth=True)
            if visible
            else None,
        )
        if not np.allclose(pose.rotation, np.eye(3)):
            centroid = (
                gel.init_positions.detach().cpu().numpy().mean(axis=0) - pose.position
            )
            correction = pose.rotation @ centroid - centroid
            gel.init_positions += gel.init_positions.new_tensor(correction)

        handle = GelEntityHandle(
            gel_entity=gel,
            spec=spec,
            mount_pose=pose,
            extra={"mesh_path": mesh_path, "patch": patch},
        )
        self._handles.append(handle)
        if self._coupler is not None:
            self._coupler.attach_gel(gel, None, pose)
        return handle

    def prepare_bond(
        self,
        handle: GelEntityHandle,
        pose_fn: Callable[[], Pose3D] | None,
        initial_pose: Pose3D,
    ) -> None:
        """Register the live or fixed bond callback with ``GenTacIPCCoupler``."""
        super().prepare_bond(handle, pose_fn, initial_pose)
        if self._coupler is not None:
            self._coupler.attach_gel(handle.gel_entity, pose_fn, initial_pose)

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
        """Bind surface vertices and markers; IPC owns basal constraints."""
        del host_link, fixed, patch
        gel = handle.gel_entity
        world = gel.get_state().pos.detach().cpu().numpy().reshape(-1, 3).copy()
        local = mount_pose.to_local(world)
        tets = gel.get_el2v().detach().cpu().numpy().copy()
        faces, _, _ = bind_markers(local, tets, np.empty((0, 3)))
        vertices, remap = np.unique(faces, return_inverse=True)
        rest_surface = local[vertices].copy()
        surface_faces = remap.reshape(faces.shape).astype(np.intp)
        marker_binding = MarkerBinding.from_surface(
            rest_surface, surface_faces, markers_local
        )

        def _sample_world_surface() -> NDArray[np.float64]:
            return (
                gel.get_state()
                .pos.detach()
                .cpu()
                .numpy()
                .reshape(-1, 3)[vertices]
                .copy()
            )

        def _sample_backend_nodes() -> NDArray[np.float64]:
            return gel.get_state().pos.detach().cpu().numpy().reshape(-1, 3).copy()

        return BoundDiscretization(
            rest_surface_m=rest_surface,
            surface_faces=surface_faces,
            marker_binding=marker_binding,
            sample_world_surface=_sample_world_surface,
            sample_backend_nodes=_sample_backend_nodes,
            metadata={
                "tets": tets,
                "surface_vertex_indices": vertices,
                "substep_s": self._substep_s,
                "contact_source": CONTACT_SOURCE,
                "bond": "IPC soft position constraint on basal vertices",
                "bond_strength": self.config.bond_strength,
            },
        )

    def sample_contacts(
        self, target_links: Sequence[Any] | None = None
    ) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
        """Return vertex contact points and forces sampled by ``GenTacIPCCoupler``."""
        del target_links
        if self._coupler is None or not self._coupler.contacts:
            return [
                (np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64))
                for _ in self._handles
            ]
        return [
            (points.copy(), forces.copy()) for points, forces in self._coupler.contacts
        ]

    def mark_ready(self) -> None:
        """Enable IPC stepping after initial robot and object poses are set."""
        if self._coupler is not None:
            self._coupler.ready = True

    def reset(self) -> None:
        """Clear cached IPC contacts and rigid-pad forces."""
        if self._coupler is not None:
            self._coupler.contacts.clear()
            self._coupler.primary_pad_forces.fill(0.0)
