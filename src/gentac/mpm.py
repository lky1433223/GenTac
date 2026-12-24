"""固定台架 MPM + Legacy 仿真与接触采样。

TODO：后续考虑重新命名本模块，使文件名更清楚地表达其职责。
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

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

from .bench import (
    GAP_M,
    RELEASE_GAP_M,
    STEP_S,
    BenchScene,
    add_backing,
    build_scene,
    contact_height,
    init_bench_device,
    stage_morph,
    validate_bench,
)
from .sensors.geometry import make_gel_mesh
from .sensors.spec import MINI_HOUSING, ContactPatch, GelSpec, HousingSpec
from .stage.force_control import ForceControl
from .stage.motion import Motion

BOND_STIFFNESS_N_M = 5_000.0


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
    dt_s: float = STEP_S,
) -> int:
    """Choose explicit substeps from the grid spacing and elastic wave speed."""
    # MPM 为显式求解器，子步长需满足 CFL 稳定性条件：
    # 先由杨氏模量 E、泊松比 nu 和密度 rho 算弹性纵波波速 c = sqrt((lam + 2*mu) / rho)，
    # 再取 Genesis 建议上限 0.02 * min(particle, grid) 与 0.28 * grid / c 的较小值作为稳定子步长，
    # 由此向上取整得到每步所需子步数（通常远大于隐式 FEM 的固定子步数）。
    e, nu = spec.young_pa, spec.poisson
    mu = e / (2 * (1 + nu))
    lam = e * nu / ((1 + nu) * (1 - 2 * nu))
    wave_speed = np.sqrt((lam + 2 * mu) / spec.density)
    particle, grid = _spacing(spec, particle_spacing_m, grid_spacing_m)
    stable_dt = min(0.02 * min(particle, grid), 0.28 * grid / wave_speed)
    return max(1, int(np.ceil(dt_s / stable_dt)))


def _model(spec: GelSpec) -> str:
    # 将共享 GelSpec.model 映射到 Genesis MPM 的本构命名；
    # 默认 linear_corotated -> corotation（Fixed Corotated）与 FEM 小应变等价且支持大旋转，
    # 但大压缩下体积项（MPM 为 J(J-1)，FEM 为线性 tr(eps)）存在公式差异。
    try:
        return {"linear_corotated": "corotation", "stable_neohookean": "neohooken"}[
            spec.model
        ]
    except KeyError:
        raise ValueError(f"MPM has no material mapping for {spec.model!r}") from None


def add_gel(
    scene: gs.Scene,
    spec: GelSpec,
    mesh_path: Path,
    *,
    position: tuple[float, float, float] = (0, 0, 0),
    quaternion: tuple[float, float, float, float] = (1, 0, 0, 0),
) -> gs.engine.entities.MPMEntity:
    """Add a refined visual mesh and sample the enclosed elastic volume."""
    make_gel_mesh(spec).export(mesh_path)
    return scene.add_entity(
        gs.morphs.Mesh(
            file=str(mesh_path),
            pos=position,
            quat=quaternion,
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
        surface=gs.surfaces.Default(color=spec.exterior_rgba, smooth=True),
    )


def _particles(gel: gs.engine.entities.MPMEntity) -> NDArray:
    return gel.get_particles_pos().detach().cpu().numpy().reshape(-1, 3)


@dataclass
class MaterialSurface:
    """Rest surface with fixed affine weights on neighboring material particles."""

    rest: NDArray
    faces: NDArray
    indices: NDArray
    weights: NDArray
    rest_particles: NDArray
    rest_world: NDArray

    def positions(self, gel: gs.engine.entities.MPMEntity) -> NDArray:
        """Sample the deformed surface in world coordinates."""
        displacement = _particles(gel) - self.rest_particles
        return self.rest_world + np.einsum(
            "vi,vij->vj", self.weights, displacement[self.indices]
        )


def bind_gel(
    gel: gs.engine.entities.MPMEntity,
    spec: GelSpec,
    link: RigidLink,
    *,
    position: tuple[float, float, float] = (0, 0, 0),
    rotation: NDArray | None = None,
    fixed: bool = False,
    patch: ContactPatch | None = None,
) -> MaterialSurface:
    """Bond the basal particle layer and bind the shared rest surface to particles."""
    if spec.bonded_face != "bottom":
        raise ValueError("The MPM gel supports a bottom bonded face")
    rotation = np.eye(3) if rotation is None else np.asarray(rotation)
    particles = _particles(gel).copy()
    local = (particles - position) @ rotation
    # Rotated volumes may have a staggered basal layer on the sampling grid.
    basal = local[:, 2] <= local[:, 2].min() + 0.85 * gel.particle_size
    # set_free(False) zeroes grid velocities during scatter but does not tether
    # particles to their rest position. Use the same link bond on both mounts.
    gel.set_particle_constraints(basal, link.idx, BOND_STIFFNESS_N_M)

    mesh = make_gel_mesh(spec, patch)
    rest = np.asarray(mesh.vertices)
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
        rest,
        np.asarray(mesh.faces),
        indices,
        weights,
        particles,
        rest @ rotation.T + position,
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
        """Run Legacy grid coupling only at populated nodes for rigid–MPM scenes."""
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
            I = (x, y, z)
            node = self.mpm_solver.grid[f, I, 0]
            if node.mass > gs.EPS:
                vel = node.vel_in / node.mass
                vel += self.mpm_solver.substep_dt * self.mpm_solver._gravity[0]
                pos = (I + self.mpm_solver.grid_offset) * self.mpm_solver.dx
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
                _, self.mpm_solver.grid[f, I, 0].vel_out = (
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
        # Use the original Legacy response, which also applies the equal and
        # opposite force to the rigid body at this same world-space node.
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

    def sample_contacts(self) -> tuple[NDArray, NDArray]:
        """Return last-substep MPM node positions and forces on the gel in world axes."""
        count = int(self._count[None])
        if count > self._capacity:
            raise RuntimeError("MPM contact recorder overflow")
        if not count:
            return np.empty((0, 3)), np.empty((0, 3))
        return self._points.to_numpy()[:count].copy(), self._forces.to_numpy()[
            :count
        ].copy()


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


def simulate(
    spec: GelSpec,
    *,
    depth_m: float | None,
    control: ForceControl | None = None,
    steps: int,
    save_every: int,
    radius_m: float,
    capture_camera: bool = False,
    housing: HousingSpec = MINI_HOUSING,
    slide_m: float = 0.0,
    offset_m: tuple[float, float] = (0.0, 0.0),
    release: bool = False,
    shape: str = "sphere",
    particle_spacing_m: float | None = None,
    grid_spacing_m: float | None = None,
    patch: ContactPatch | None = None,
    motion: Motion | None = None,
    dt_s: float = STEP_S,
    clearance_m: float | None = None,
) -> dict[str, NDArray | dict]:
    """Return deformation and Legacy contact loads for the fixed indentation bench."""
    validate_bench(
        spec,
        depth_m,
        max(2, steps) if motion is not None else steps,
        save_every,
        radius_m,
        slide_m,
        offset_m,
        shape,
    )
    with open_bench(
        spec,
        radius_m=radius_m,
        capture_camera=capture_camera,
        housing=housing,
        offset_m=offset_m,
        release=release,
        shape=shape,
        patch=patch,
        free=motion.mode == "force" if motion is not None else control is not None,
        xyz=motion is not None and motion.mode == "position",
        yaw=motion is not None and motion.mode == "position",
        dt_s=dt_s,
        clearance_m=clearance_m,
        particle_spacing_m=particle_spacing_m,
        grid_spacing_m=grid_spacing_m,
    ) as live:
        return live.run(
            steps=steps,
            save_every=save_every,
            depth_m=depth_m,
            slide_m=slide_m,
            release=release,
            control=control,
            motion=motion,
            dt_s=dt_s,
        )


@contextmanager
def open_bench(
    spec: GelSpec,
    *,
    radius_m: float,
    capture_camera: bool = False,
    housing: HousingSpec = MINI_HOUSING,
    offset_m: tuple[float, float] = (0.0, 0.0),
    release: bool = False,
    shape: str = "sphere",
    particle_spacing_m: float | None = None,
    grid_spacing_m: float | None = None,
    patch: ContactPatch | None = None,
    xyz: bool = False,
    free: bool = False,
    yaw: bool = False,
    dt_s: float = STEP_S,
    clearance_m: float | None = None,
) -> Iterator[BenchScene]:
    """Build the fixed bench and release Genesis resources on exit."""
    width, length, height = spec.size_m
    x0, y0 = offset_m
    if clearance_m is None:
        clearance_m = RELEASE_GAP_M if release and not free else GAP_M
    start_z = contact_height(spec, shape, y0, radius_m) + radius_m + clearance_m
    particle, grid = _spacing(spec, particle_spacing_m, grid_spacing_m)
    substeps = mpm_substeps(spec, particle, grid, dt_s=dt_s)
    padding = 7 * max(particle, grid)
    init_bench_device()
    with TemporaryDirectory(prefix="gentac-mpm-") as scratch:
        # TODO：MPM 求解与网格参数的设置需要进一步确认。
        scene = gs.Scene(
            show_viewer=False,
            renderer=gs.renderers.Rasterizer() if capture_camera else None,
            vis_options=gs.options.VisOptions(
                shadow=False, ambient_light=(0.28, 0.28, 0.28)
            )
            if capture_camera
            else None,
            sim_options=gs.options.SimOptions(
                dt=dt_s, substeps=substeps, gravity=(0, 0, 0)
            ),
            mpm_options=mpm_options(
                spec,
                particle_spacing_m=particle,
                grid_spacing_m=grid,
                lower_bound=(-width / 2 - padding, -length / 2 - padding, -padding),
                upper_bound=(
                    width / 2 + padding,
                    length / 2 + padding,
                    height + padding,
                ),
            ),
            coupler_options=gs.options.LegacyCouplerOptions(),
        )
        try:
            # 为 Legacy 接触耦合器安装记录器，用于采集压头与凝胶的接触点和接触力。
            recorder = install_contact_recorder(scene)
            backing, housing_size, housing_center = add_backing(
                scene, spec, housing, Path(scratch), capture_camera
            )
            gel = add_gel(scene, spec, Path(scratch) / "gel.obj")
            softness = 0.15 * grid
            stage = scene.add_entity(
                stage_morph(
                    Path(scratch),
                    shape,
                    radius_m,
                    (x0, y0, start_z),
                    free=free,
                    xyz=xyz,
                    yaw=yaw,
                ),
                # TODO：确认 MPM 的 coup_softness 与 SAP 路线设置不一致是否合理。
                material=gs.materials.Rigid(
                    coup_friction=spec.friction, coup_softness=softness
                ),
                surface=gs.surfaces.Default(color=(0.94, 0.58, 0.24, 1.0), smooth=True)
                if capture_camera
                else None,
            )
            camera = None
            if capture_camera:
                span = max(*housing_size[:2], housing_size[2] + height + 2 * radius_m)
                camera = scene.add_camera(
                    res=(800, 700),
                    pos=(1.3 * span, -1.7 * span, 1.27 * span),
                    lookat=(0, 0, (height - housing_size[2]) / 2),
                    fov=32,
                    near=0.04 * span,
                    far=8 * span,
                    GUI=False,
                )
            build_scene(scene, capture_camera=capture_camera)
            link = stage.get_link("indenter")
            recorder.track_link(link)
            surface = bind_gel(gel, spec, backing.base_link, fixed=True, patch=patch)
            yield BenchScene(
                scene,
                stage,
                camera,
                rest=surface.rest,
                sample_positions=lambda: surface.positions(gel),
                sample_contacts=recorder.sample_contacts,
                start=(x0, y0, start_z),
                sample_backend_positions=lambda: _particles(gel).copy(),
                metadata={
                    "surface_faces": surface.faces,
                    "housing_size_m": np.asarray(housing_size),
                    "housing_center_m": np.asarray(housing_center),
                    "backend_info": {
                        "source": "Genesis Legacy MPM grid-node momentum change on the final substep",
                        "substep_s": dt_s / substeps,
                        "substeps": substeps,
                        "material_model": _model(spec),
                        "particle_spacing_m": particle,
                        "particle_count": len(surface.rest_particles),
                        "grid_spacing_m": grid,
                        "coupling_softness_m": softness,
                        "bond": "basal particles attached to fixed backing link",
                        "bond_stiffness_n_m": BOND_STIFFNESS_N_M,
                        "surface": "fixed affine-weighted particle displacement interpolation",
                    },
                },
            )
        finally:
            scene.destroy()
