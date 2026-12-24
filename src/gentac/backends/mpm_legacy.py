"""MPM + Legacy contact backend implementation for Genesis 1.4.6."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar

import genesis as gs
import numpy as np
import quadrants as qd
from genesis.engine.couplers.legacy_coupler import LegacyCoupler
from genesis.engine.entities.rigid_entity.rigid_link import RigidLink
from genesis.utils.array_class import (
    GeomsInfo,
    GeomsState,
    LinksState,
    RigidInfo,
    SDFInfo,
)
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from ..sensors.geometry import make_gel_mesh
from ..sensors.markers import MarkerBinding
from ..sensors.spec import ContactPatch, GelSpec
from .base import (
    BoundDiscretization,
    ContactBackend,
    GelEntityHandle,
    Pose3D,
    RigidRole,
    WorkspaceBounds,
    quat_wxyz_to_matrix,
    register_backend,
)

DEFAULT_STEP_S = 0.002
BOND_STIFFNESS_N_M = 5_000.0
DEFAULT_WORKPIECE_COUP_SOFTNESS_M = 0.0003


def _particle_size(spec: GelSpec) -> float:
    return min(0.00065, spec.size_m[2] / 3)


def _spacing(
    spec: GelSpec, particle: float | None, grid: float | None
) -> tuple[float, float]:
    default = _particle_size(spec)
    particle = default if particle is None else particle
    grid = default if grid is None else grid
    if not np.isfinite((particle, grid)).all() or min(particle, grid) <= 0:
        raise ValueError("MPM particle and grid spacings must be finite and positive")
    if particle > spec.size_m[2] / 3:
        raise ValueError("MPM requires at least three particle layers through the gel")
    return particle, grid


def _model(spec: GelSpec) -> str:
    try:
        return {"linear_corotated": "corotation", "stable_neohookean": "neohooken"}[
            spec.model
        ]
    except KeyError:
        raise ValueError(f"MPM has no material mapping for {spec.model!r}") from None


def _particles(gel: Any) -> NDArray[np.float64]:
    return gel.get_particles_pos().detach().cpu().numpy().reshape(-1, 3)


def mpm_options(
    spec: GelSpec,
    *,
    particle_spacing_m: float | None = None,
    grid_spacing_m: float | None = None,
    lower_bound: tuple[float, float, float],
    upper_bound: tuple[float, float, float],
) -> gs.options.MPMOptions:
    """Configure a bounded MPM grid with at least three particle layers."""
    particle, grid = _spacing(spec, particle_spacing_m, grid_spacing_m)
    return gs.options.MPMOptions(
        particle_size=particle,
        grid_density=1.0 / grid,
        lower_bound=lower_bound,
        upper_bound=upper_bound,
        gravity=(0, 0, 0),
    )


def mpm_substeps(
    spec: GelSpec,
    particle_spacing_m: float | None = None,
    grid_spacing_m: float | None = None,
    *,
    dt_s: float = DEFAULT_STEP_S,
) -> int:
    """Choose explicit substeps from the grid spacing and elastic wave speed."""
    e, nu = spec.young_pa, spec.poisson
    mu = e / (2 * (1 + nu))
    lam = e * nu / ((1 + nu) * (1 - 2 * nu))
    wave_speed = np.sqrt((lam + 2 * mu) / spec.density)
    particle, grid = _spacing(spec, particle_spacing_m, grid_spacing_m)
    stable_dt = min(0.02 * min(particle, grid), 0.28 * grid / wave_speed)
    return max(1, int(np.ceil(dt_s / stable_dt)))


@dataclass
class MaterialSurface:
    """Rest surface with fixed affine weights on neighboring material particles."""

    rest: NDArray[np.float64]
    faces: NDArray[np.intp]
    indices: NDArray[np.intp]
    weights: NDArray[np.float64]
    rest_particles: NDArray[np.float64]
    rest_world: NDArray[np.float64]

    def positions(self, gel: Any) -> NDArray[np.float64]:
        """Sample the deformed surface in world coordinates."""
        displacement = _particles(gel) - self.rest_particles
        return self.rest_world + np.einsum(
            "vi,vij->vj", self.weights, displacement[self.indices]
        )


def bind_gel(
    gel: Any,
    spec: GelSpec,
    link: RigidLink,
    *,
    position: tuple[float, float, float] = (0, 0, 0),
    rotation: NDArray[np.floating] | None = None,
    fixed: bool = False,
    patch: ContactPatch | None = None,
    bond_stiffness_n_m: float = BOND_STIFFNESS_N_M,
) -> MaterialSurface:
    """Bond the basal particle layer and bind the shared rest surface to particles."""
    if spec.bonded_face != "bottom":
        raise ValueError("The MPM gel supports a bottom bonded face")
    rotation_arr = (
        np.eye(3, dtype=np.float64)
        if rotation is None
        else np.asarray(rotation, dtype=np.float64)
    )
    particles = _particles(gel).copy()
    local = (particles - position) @ rotation_arr
    # Rotated volumes may have a staggered basal layer on the sampling grid.
    basal = local[:, 2] <= local[:, 2].min() + 0.85 * gel.particle_size
    gel.set_particle_constraints(basal, link.idx, bond_stiffness_n_m)

    mesh = make_gel_mesh(spec, patch)
    rest = np.asarray(mesh.vertices, dtype=np.float64)
    distance, indices = cKDTree(local).query(rest, k=min(24, len(local)))
    # Weighted affine fits reproduce translations and linear displacement fields,
    # including extrapolation from the interior particles to the material boundary.
    offset = (local[indices] - rest[:, None, :]) / gel.particle_size
    design = np.concatenate((np.ones((*offset.shape[:2], 1)), offset), axis=2)
    proximity = 1 / np.maximum(distance / gel.particle_size, 0.5)
    weighted = design * proximity[..., None]
    weights = np.linalg.pinv(weighted)[:, 0, :] * proximity
    if not np.allclose(weights.sum(axis=1), 1):
        raise RuntimeError("Unable to bind MPM surface to the particle volume")
    if fixed:
        # The material boundary coincides with the stationary backing. The
        # affine extrapolation from the interior can otherwise move it.
        weights[rest[:, 2] == 0] = 0
    return MaterialSurface(
        rest=rest,
        faces=np.asarray(mesh.faces, dtype=np.intp),
        indices=np.asarray(indices, dtype=np.intp),
        weights=weights,
        rest_particles=particles,
        rest_world=rest @ rotation_arr.T + position,
    )


@qd.data_oriented
class ContactRecorder(LegacyCoupler):
    """Record the MPM momentum change at each contacting node of one rigid link."""

    def build(self) -> None:
        super().build()
        if self.sim.requires_grad or self.mpm_solver._B != 1:
            raise ValueError(
                "MPM contact sampling requires a single forward environment"
            )
        self._capacity = int(
            min(np.prod(self.mpm_solver.grid_res), 27 * self.mpm_solver.n_particles)
        )
        self._count = qd.field(gs.qd_int, shape=())
        self._link_idx = qd.field(gs.qd_int, shape=())
        self._points = qd.Vector.field(3, gs.qd_float, shape=self._capacity)
        self._forces = qd.Vector.field(3, gs.qd_float, shape=self._capacity)
        self._link_idx[None] = -1

    def track_link(self, link: RigidLink) -> None:
        """Select the rigid link whose contact with the gel will be sampled."""
        self._link_idx[None] = link.idx

    def couple(self, f: int) -> None:
        self._count[None] = 0
        super().couple(f)

    def mpm_grid_op(self, f: int, t: float, **rigid_fields) -> None:
        """Run Legacy grid coupling only at populated nodes for rigid-MPM scenes."""
        if self._mpm_sph or self._mpm_pbd:
            super().mpm_grid_op(f, t, **rigid_fields)
        else:
            self._couple_populated_nodes(f, t, **rigid_fields)

    @qd.kernel
    def _couple_populated_nodes(
        self,
        f: qd.i32,
        t: float,
        geoms_state: GeomsState,
        geoms_info: GeomsInfo,
        links_state: LinksState,
        rigid_info: RigidInfo,
        sdf_info: SDFInfo,
        collider_config: qd.template(),
    ):
        # Genesis 1.4.6 P2G appends each populated node once. Traversing only
        # those nodes preserves Legacy's velocity update in a large workspace.
        for slot in range(self.mpm_solver.grid_dirty_count[0]):
            flat = self.mpm_solver.grid_dirty_list[slot]
            z = flat % self.mpm_solver.grid_res[2]
            rem = flat // self.mpm_solver.grid_res[2]
            y = rem % self.mpm_solver.grid_res[1]
            x = rem // self.mpm_solver.grid_res[1]
            idx = (x, y, z)
            node = self.mpm_solver.grid[f, idx, 0]
            if node.mass > gs.EPS:
                vel = node.vel_in / node.mass
                vel += self.mpm_solver.substep_dt * self.mpm_solver._gravity[0]
                pos = (idx + self.mpm_solver.grid_offset) * self.mpm_solver.dx
                for i_ff in qd.static(range(len(self.mpm_solver._ffs))):
                    vel += (
                        self.mpm_solver._ffs[i_ff].get_acc(pos, vel, t, -1)
                        * self.mpm_solver.substep_dt
                    )
                if qd.static(self._rigid_mpm):
                    vel = self._func_collide_with_rigid(
                        f,
                        pos,
                        vel,
                        node.mass / self.mpm_solver._particle_volume_scale,
                        0,
                        geoms_state,
                        geoms_info,
                        links_state,
                        rigid_info,
                        sdf_info,
                        collider_config,
                    )
                _, self.mpm_solver.grid[f, idx, 0].vel_out = (
                    self.mpm_solver.boundary.impose_pos_vel(pos, vel)
                )

    @qd.func
    def _func_collide_with_rigid_geom(
        self,
        geom_idx: int,
        batch_idx: int,
        pos_world: qd.types.vector(3),
        vel: qd.types.vector(3),
        mass: float,
        geoms_state: GeomsState,
        geoms_info: GeomsInfo,
        links_state: LinksState,
        rigid_info: RigidInfo,
        sdf_info: SDFInfo,
        collider_config: qd.template(),
    ):
        influence, normal = self._func_rigid_geom_influence(
            geom_idx,
            batch_idx,
            pos_world,
            geoms_state,
            geoms_info,
            rigid_info,
            sdf_info,
            collider_config,
        )
        if influence > self.influence_min[None]:
            new_vel = self._func_collide_in_rigid_geom(
                geom_idx,
                batch_idx,
                pos_world,
                vel,
                mass,
                normal,
                influence,
                geoms_info,
                links_state,
                rigid_info,
            )
            delta = new_vel - vel
            if (
                geoms_info.link_idx[geom_idx] == self._link_idx[None]
                and delta.dot(delta) > 0
            ):
                entry = qd.atomic_add(self._count[None], 1)
                if entry < self._capacity:
                    self._points[entry] = pos_world
                    self._forces[entry] = mass * delta / rigid_info.substep_dt[None]
            vel = new_vel
        return vel

    def sample_contacts(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return last-substep MPM node positions and forces on the gel in world axes."""
        count = int(self._count[None])
        if count > self._capacity:
            raise RuntimeError("MPM contact recorder overflow")
        if not count:
            return (
                np.empty((0, 3), dtype=np.float64),
                np.empty((0, 3), dtype=np.float64),
            )
        return (
            self._points.to_numpy()[:count].copy(),
            self._forces.to_numpy()[:count].copy(),
        )


def install_contact_recorder(scene: gs.Scene) -> ContactRecorder:
    """Install per-scene Legacy contact sampling before building the scene."""
    original = scene.sim.coupler
    if not isinstance(original, LegacyCoupler):
        raise TypeError("MPM contact sampling requires the Legacy coupler")
    # Genesis registers the Legacy data requirements while constructing the scene.
    # Keep that registration and specialize only this scene's coupler.
    recorder = ContactRecorder.__new__(ContactRecorder)
    recorder.__dict__.update(vars(original))
    scene.sim._coupler = recorder
    return recorder


def _link_pose_fn(host_link: Any, initial_mount_pose: Pose3D) -> Callable[[], Pose3D]:
    """Capture the fixed offset of ``initial_mount_pose`` in ``host_link`` coordinates."""
    link_pos = host_link.get_pos().detach().cpu().numpy().reshape(3).copy()
    link_rot = quat_wxyz_to_matrix(
        host_link.get_quat().detach().cpu().numpy().reshape(4)
    )
    local_offset = (initial_mount_pose.position - link_pos) @ link_rot
    local_rot = link_rot.T @ initial_mount_pose.rotation

    def _resolve() -> Pose3D:
        pos = host_link.get_pos().detach().cpu().numpy().reshape(3).copy()
        rot = quat_wxyz_to_matrix(
            host_link.get_quat().detach().cpu().numpy().reshape(4)
        )
        return Pose3D(position=pos + rot @ local_offset, rotation=rot @ local_rot)

    return _resolve


@dataclass(frozen=True)
class MpmLegacyConfig:
    """Discretization and bonding parameters for the MPM + Legacy backend."""

    particle_spacing_m: float | None = None
    grid_spacing_m: float | None = None
    bond_stiffness_n_m: float = BOND_STIFFNESS_N_M
    coup_softness_m: float | None = None

    def __post_init__(self) -> None:
        if not np.isfinite(self.bond_stiffness_n_m) or self.bond_stiffness_n_m <= 0:
            raise ValueError("MPM bond stiffness must be finite and positive")
        if self.coup_softness_m is not None and (
            not np.isfinite(self.coup_softness_m) or self.coup_softness_m <= 0
        ):
            raise ValueError("MPM coupling softness must be finite and positive")


@register_backend(aliases=("mpm_legacy",), order=20)
class MpmLegacyBackend(ContactBackend):
    """Explicit MPM gel coupled to rigid bodies via Genesis Legacy coupler."""

    name: ClassVar[str] = "mpm"
    backend_id: ClassVar[str] = "genesis-mpm-legacy"
    requires_cuda: ClassVar[bool] = False
    manual_reaction_wrench: ClassVar[bool] = True

    def __init__(self, config: MpmLegacyConfig | None = None, **overrides: Any) -> None:
        base = config or MpmLegacyConfig()
        self.config: MpmLegacyConfig = replace(base, **overrides) if overrides else base
        self._scene: Any = None
        self._recorder: ContactRecorder | None = None
        self._handles: list[GelEntityHandle] = []
        self._pose_fns: list[Callable[[], Pose3D]] = []
        self._particle_spacing_m: float | None = None
        self._grid_spacing_m: float | None = None
        self._substep_s: float | None = None
        self._tracked_link: Any = None

    @property
    def recorder(self) -> ContactRecorder | None:
        """Active ``ContactRecorder`` installed on the scene, if any."""
        return self._recorder

    def substeps(self, spec: GelSpec, dt_s: float) -> int:
        """Compute CFL-stable explicit MPM substeps."""
        return mpm_substeps(
            spec,
            self.config.particle_spacing_m,
            self.config.grid_spacing_m,
            dt_s=dt_s,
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
        """Build ``MPMOptions``, ``LegacyCouplerOptions``, and optional ``RigidOptions``."""
        del rigid_pairs
        particle, grid = _spacing(
            spec, self.config.particle_spacing_m, self.config.grid_spacing_m
        )
        self._particle_spacing_m = particle
        self._grid_spacing_m = grid
        n_substeps = self.substeps(spec, dt_s)
        self._substep_s = dt_s / n_substeps
        if workspace is None:
            width, length, height = spec.size_m
            padding = 7 * max(particle, grid)
            lower = (-width / 2 - padding, -length / 2 - padding, -padding)
            upper = (width / 2 + padding, length / 2 + padding, height + padding)
        else:
            lower = workspace.lower
            upper = workspace.upper
        options: dict[str, Any] = {
            "mpm_options": mpm_options(
                spec,
                particle_spacing_m=particle,
                grid_spacing_m=grid,
                lower_bound=lower,
                upper_bound=upper,
            ),
            "coupler_options": gs.options.LegacyCouplerOptions(rigid_mpm=True),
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
        """Create a Legacy-coupler rigid material for the requested semantic role."""
        del coup_links, coup_collision_links
        effective_coup_friction = friction if coup_friction is None else coup_friction
        if role is RigidRole.TOOL:
            softness = (
                self.config.coup_softness_m
                if self.config.coup_softness_m is not None
                else (
                    0.15 * self._grid_spacing_m
                    if self._grid_spacing_m is not None
                    else DEFAULT_WORKPIECE_COUP_SOFTNESS_M
                )
            )
            kwargs: dict[str, Any] = {
                "needs_coup": True,
                "friction": friction,
                "coup_friction": effective_coup_friction,
                "coup_softness": softness,
                "gravity_compensation": gravity_compensation,
            }
            if rho is not None:
                kwargs["rho"] = rho
            return gs.materials.Rigid(**kwargs)
        if role is RigidRole.WORKPIECE:
            softness = (
                self.config.coup_softness_m
                if self.config.coup_softness_m is not None
                else DEFAULT_WORKPIECE_COUP_SOFTNESS_M
            )
            kwargs = {
                "needs_coup": True,
                "friction": friction,
                "coup_friction": effective_coup_friction,
                "coup_softness": softness,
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
        """Install ``ContactRecorder`` on the newly created Legacy-coupled scene."""
        self._scene = scene
        self._handles.clear()
        self._pose_fns.clear()
        self._tracked_link = None
        self._recorder = install_contact_recorder(scene)

    def track_link(self, link: RigidLink) -> None:
        """Select the rigid link whose contacts with MPM particles are recorded."""
        if self._recorder is None:
            raise RuntimeError(
                "ContactRecorder is not installed; call on_scene_created(scene) first"
            )
        self._tracked_link = link
        self._recorder.track_link(link)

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
        """Export the nominal gel volume and add an ``MPMEntity`` to ``scene``."""
        self._scene = scene
        mesh_path = scratch_dir / f"mpm_gel_{len(self._handles)}.obj"
        # MPM particle sampling always uses the unrefined volume mesh; local patch
        # refinement is applied to the interpolated MaterialSurface in bind_gel.
        make_gel_mesh(spec).export(mesh_path)
        gel = scene.add_entity(
            gs.morphs.Mesh(
                file=str(mesh_path),
                pos=tuple(pose.position),
                quat=tuple(pose.quaternion_wxyz),
                decimate=False,
                convexify=False,
            ),
            material=gs.materials.MPM.Elastic(
                E=spec.young_pa,
                nu=spec.poisson,
                rho=spec.density,
                model=_model(spec),
                sampler="regular",
            ),
            surface=gs.surfaces.Default(color=spec.exterior_rgba, smooth=True)
            if visible
            else None,
        )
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
        """Bond basal particles to ``host_link`` and bind the affine surface mesh."""
        gel = handle.gel_entity
        effective_patch = patch if patch is not None else handle.extra.get("patch")
        surface = bind_gel(
            gel,
            handle.spec,
            host_link,
            position=tuple(mount_pose.position),
            rotation=mount_pose.rotation,
            fixed=fixed,
            patch=effective_patch,
            bond_stiffness_n_m=self.config.bond_stiffness_n_m,
        )
        marker_binding = MarkerBinding.from_surface(
            surface.rest, surface.faces, markers_local
        )
        pose_fn = handle.extra.get("pose_fn")
        if pose_fn is None:
            if fixed:

                def _fixed_pose(_p: Pose3D = mount_pose) -> Pose3D:
                    return _p

                pose_fn = _fixed_pose
            else:
                pose_fn = _link_pose_fn(host_link, mount_pose)
        self._pose_fns.append(pose_fn)

        particle = (
            self._particle_spacing_m
            if self._particle_spacing_m is not None
            else float(gel.particle_size)
        )
        grid = self._grid_spacing_m if self._grid_spacing_m is not None else particle

        return BoundDiscretization(
            rest_surface_m=surface.rest,
            surface_faces=surface.faces,
            marker_binding=marker_binding,
            sample_world_surface=lambda: surface.positions(gel),
            sample_backend_nodes=lambda: _particles(gel).copy(),
            metadata={
                "material_surface": surface,
                "backend_info": {
                    "source": "Genesis Legacy MPM grid-node momentum change on the final substep",
                    "substep_s": self._substep_s,
                    "material_model": _model(handle.spec),
                    "particle_spacing_m": particle,
                    "particle_count": len(surface.rest_particles),
                    "grid_spacing_m": grid,
                    "bond": (
                        "basal particles attached to fixed backing link"
                        if fixed
                        else "basal particles attached to mobile host link"
                    ),
                    "bond_stiffness_n_m": self.config.bond_stiffness_n_m,
                    "surface": "fixed affine-weighted particle displacement interpolation",
                },
            },
        )

    def sample_contacts(
        self, target_links: Sequence[Any] | None = None
    ) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
        """Read recorded MPM contacts and partition across gels by nearest mount."""
        if not self._handles:
            return []
        if self._recorder is None:
            raise RuntimeError("MpmLegacyBackend has no installed ContactRecorder")
        if target_links and self._tracked_link is None:
            self.track_link(target_links[0])
        points, forces = self._recorder.sample_contacts()
        n_handles = len(self._handles)
        if n_handles == 1:
            return [(points, forces)]
        if len(points) == 0:
            return [
                (np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64))
                for _ in range(n_handles)
            ]
        # Nearest-center Voronoi assignment equals the exact mid-plane bisector
        # (p - (left + right) / 2) @ (left - right) >= 0 for two opposing fingers.
        pose_fns = (
            self._pose_fns
            if len(self._pose_fns) == n_handles
            else [lambda _h=h: _h.mount_pose for h in self._handles]
        )
        centers = np.stack([fn().position for fn in pose_fns], axis=0)
        dist_sq = np.sum((points[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        owners = np.argmin(dist_sq, axis=1)
        return [
            (points[owners == idx].copy(), forces[owners == idx].copy())
            for idx in range(n_handles)
        ]

    def reset(self) -> None:
        """Reset recorded contact count when the scene resets."""
        if self._recorder is not None and hasattr(self._recorder, "_count"):
            self._recorder._count[None] = 0
