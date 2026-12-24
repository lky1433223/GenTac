"""FEM + SAP contact backend implementation for Genesis 1.4.6."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar

import genesis as gs
import numpy as np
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


@dataclass(frozen=True)
class FemSapConfig:
    """Solver and contact coupling parameters for the implicit FEM + SAP backend."""

    hydroelastic_modulus_pa: float = 150_000.0
    substeps: int = 2
    sap_iterations: int = 12
    pcg_iterations: int = 100
    damping_alpha: float = 2.0
    damping_beta: float = 0.005
    sap_taud: float = 0.001
    rigid_floor_contact_type: str = "none"

    def __post_init__(self) -> None:
        if (
            not np.isfinite(self.hydroelastic_modulus_pa)
            or self.hydroelastic_modulus_pa <= 0
        ):
            raise ValueError("Hydroelastic modulus must be finite and positive")
        if self.substeps < 1:
            raise ValueError("FEM substeps must be at least 1")
        if self.sap_iterations < 1 or self.pcg_iterations < 1:
            raise ValueError("SAP and PCG iteration limits must be positive")
        if not np.isfinite(self.sap_taud) or self.sap_taud <= 0:
            raise ValueError("SAP taud must be finite and positive")


@register_backend(aliases=("fem_sap",), order=10)
class FemSapBackend(ContactBackend):
    """Implicit tetrahedral FEM gel coupled to rigid bodies via Genesis SAP."""

    name: ClassVar[str] = "fem"
    backend_id: ClassVar[str] = "genesis-fem-sap"
    requires_cuda: ClassVar[bool] = False
    manual_reaction_wrench: ClassVar[bool] = True

    def __init__(self, config: FemSapConfig | None = None, **overrides: Any) -> None:
        base = config or FemSapConfig()
        self.config: FemSapConfig = replace(base, **overrides) if overrides else base
        self._scene: Any = None
        self._handles: list[GelEntityHandle] = []
        self._substep_s: float | None = None

    def substeps(self, spec: GelSpec, dt_s: float) -> int:
        """Scale substeps proportionally for step sizes larger than 2 ms."""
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
        """Build ``FEMOptions``, ``SAPCouplerOptions``, and optional ``RigidOptions``."""
        del workspace
        cfg = self.config
        n_substeps = self.substeps(spec, dt_s)
        self._substep_s = dt_s / n_substeps
        options: dict[str, Any] = {
            "fem_options": gs.options.FEMOptions(
                use_implicit_solver=True,
                enable_vertex_constraints=True,
                damping_alpha=cfg.damping_alpha,
                damping_beta=cfg.damping_beta,
            ),
            "coupler_options": gs.options.SAPCouplerOptions(
                enable_rigid_fem_contact=True,
                enable_fem_self_tet_contact=False,
                rigid_floor_contact_type=cfg.rigid_floor_contact_type,
                fem_floor_contact_type="none",
                rigid_rigid_contact_type="tet" if rigid_pairs else "none",
                sap_taud=cfg.sap_taud,
                n_sap_iterations=cfg.sap_iterations,
                n_pcg_iterations=cfg.pcg_iterations,
                # The absolute solver tolerances otherwise swallow millimeter-scale impulses.
                sap_convergence_atol=1e-14,
                pcg_threshold=1e-14,
            ),
        }
        if rigid_integrator is not None:
            options["rigid_options"] = gs.options.RigidOptions(
                integrator=rigid_integrator
            )
        return options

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
        """Create a SAP-compatible rigid material for the requested semantic role."""
        del coup_links, coup_collision_links
        effective_coup_friction = friction if coup_friction is None else coup_friction
        if role in (RigidRole.TOOL, RigidRole.WORKPIECE):
            kwargs: dict[str, Any] = {
                "needs_coup": True,
                "friction": friction,
                "coup_friction": effective_coup_friction,
                "gravity_compensation": gravity_compensation,
            }
            if rho is not None:
                kwargs["rho"] = rho
            return gs.materials.Rigid(**kwargs)
        if role is RigidRole.ROBOT_ARM:
            return gs.materials.Rigid(
                needs_coup=False, gravity_compensation=gravity_compensation
            )
        if role is RigidRole.BACKING:
            kwargs = {"needs_coup": False}
            if rho is not None:
                kwargs["rho"] = rho
            return gs.materials.Rigid(**kwargs)
        if role is RigidRole.SUPPORT_PLANE:
            return gs.materials.Rigid(needs_coup=False)
        raise ValueError(f"Unsupported rigid role: {role!r}")

    def on_scene_created(self, scene: Any) -> None:
        """Record the active scene and reset registered gel handles."""
        self._scene = scene
        self._handles.clear()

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
        """Export and add a tetrahedral FEM gel entity to ``scene``."""
        self._scene = scene
        mesh_path = scratch_dir / f"fem_gel_{len(self._handles)}.obj"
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
        # Genesis rotates an FEM morph around its vertex centroid. Shift the
        # centroid as well so the pad instead rotates around its bonded origin.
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
        return handle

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
        """Constrain basal FEM vertices to ``host_link`` and bind surface markers."""
        del patch
        gel = handle.gel_entity
        world = gel.get_state().pos.detach().cpu().numpy().reshape(-1, 3).copy()
        local = mount_pose.to_local(world)
        tol = 1e-9 if fixed else 1e-8
        bonded = np.flatnonzero(np.isclose(local[:, 2], 0.0, atol=tol)).astype(np.int32)
        if not bonded.size:
            raise RuntimeError("The FEM mesh has no vertices on the bonded face")
        gel.set_vertex_constraints(bonded, link=host_link)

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
                "bonded_vertex_indices": bonded,
                "substep_s": self._substep_s,
            },
        )

    def sample_contacts(
        self, target_links: Sequence[Any] | None = None
    ) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
        """Read last-substep SAP rigid-FEM contacts and demultiplex per gel handle."""
        if not self._handles:
            return []
        if self._scene is None:
            raise RuntimeError("FemSapBackend has no active scene")
        handler = self._scene.sim.coupler.rigid_fem_contact
        count = int(handler.n_contact_pairs[None])
        if count > handler.max_contact_pairs:
            raise RuntimeError("SAP contact buffer overflow")
        if count == 0:
            return [
                (np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64))
                for _ in self._handles
            ]
        substep_s = (
            self._substep_s
            if self._substep_s is not None
            else float(self._scene.sim.substep_dt)
        )
        pairs = handler.contact_pairs
        basis = np.stack(
            [
                axis.to_numpy()[:count]
                for axis in (pairs.tangent0, pairs.tangent1, pairs.normal)
            ],
            axis=2,
        )
        impulses = np.einsum(
            "nij,nj->ni", basis, pairs.sap_info.gamma.to_numpy()[:count]
        )
        forces = impulses / substep_s
        positions = pairs.contact_pos.to_numpy()[:count]
        elements = pairs.geom_idx0.to_numpy()[:count]
        if target_links is None:
            target_mask: NDArray[np.bool_] | bool = True
        else:
            allowed_ids = [link.idx for link in target_links]
            target_mask = np.isin(pairs.link_idx.to_numpy()[:count], allowed_ids)

        results: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
        for handle in self._handles:
            gel = handle.gel_entity
            mask = (
                target_mask
                & (elements >= gel.el_start)
                & (elements < gel.el_start + gel.n_elements)
            )
            results.append((positions[mask].copy(), forces[mask].copy()))
        return results

    def reset(self) -> None:
        """No cached contacts to clear for SAP."""
