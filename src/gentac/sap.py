"""固定台架 FEM + SAP 仿真与接触采样。

TODO：后续考虑重新命名本模块，使文件名更清楚地表达其职责。
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import genesis as gs
import numpy as np
from numpy.typing import NDArray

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

SUBSTEPS = 2
SAP_ITERATIONS = 12


def _sample_contacts(scene: gs.Scene, substep_s: float) -> tuple[NDArray, NDArray]:
    """Read the last substep's rigid–FEM contact centroids and forces on the gel."""
    # Genesis 1.4.6 RigidFemTriTetContactHandler.add_Jt_x applies +basis @ gamma
    # to FEM and its negative to the rigid body. Only the tool collides here.
    handler = scene.sim.coupler.rigid_fem_contact
    count = int(handler.n_contact_pairs[None])
    if count == 0:
        return np.empty((0, 3)), np.empty((0, 3))
    if count > handler.max_contact_pairs:
        raise RuntimeError("SAP contact buffer overflow")
    pairs = handler.contact_pairs
    basis = np.stack(
        [
            axis.to_numpy()[:count]
            for axis in (pairs.tangent0, pairs.tangent1, pairs.normal)
        ],
        axis=2,
    )
    impulse = np.einsum("nij,nj->ni", basis, pairs.sap_info.gamma.to_numpy()[:count])
    return pairs.contact_pos.to_numpy()[:count].copy(), impulse / substep_s


def simulate(
    spec: GelSpec,
    *,
    depth_m: float | None,
    control: ForceControl | None = None,
    steps: int,
    save_every: int,
    radius_m: float,
    hydroelastic_modulus_pa: float,
    capture_camera: bool = False,
    housing: HousingSpec = MINI_HOUSING,
    slide_m: float = 0.0,
    offset_m: tuple[float, float] = (0.0, 0.0),
    release: bool = False,
    shape: str = "sphere",
    patch: ContactPatch | None = None,
    motion: Motion | None = None,
    dt_s: float = STEP_S,
    clearance_m: float | None = None,
) -> dict[str, NDArray]:
    """Return a tool-press trajectory in the fixed sensor frame.

    The stationary mount places the sensor frame at the world origin and
    anchors the gel's bonded face.
    """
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
        hydroelastic_modulus_pa=hydroelastic_modulus_pa,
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
    hydroelastic_modulus_pa: float,
    capture_camera: bool = False,
    housing: HousingSpec = MINI_HOUSING,
    offset_m: tuple[float, float] = (0.0, 0.0),
    release: bool = False,
    shape: str = "sphere",
    patch: ContactPatch | None = None,
    xyz: bool = False,
    free: bool = False,
    yaw: bool = False,
    dt_s: float = STEP_S,
    clearance_m: float | None = None,
) -> Iterator[BenchScene]:
    """Build the fixed bench and release Genesis resources on exit."""
    height = spec.size_m[2]
    x0, y0 = offset_m
    if clearance_m is None:
        clearance_m = RELEASE_GAP_M if release and not free else GAP_M
    if not np.isfinite(hydroelastic_modulus_pa) or hydroelastic_modulus_pa <= 0:
        raise ValueError("Hydroelastic modulus must be positive")

    substeps = max(SUBSTEPS, int(np.ceil(dt_s / (STEP_S / SUBSTEPS))))
    mesh = make_gel_mesh(spec, patch)
    one_cell_volume = spec.volume_m3 / (spec.surface_grid - 1) ** 2
    init_bench_device()
    with TemporaryDirectory(prefix="gentac-sap-") as scratch:
        mesh_path = Path(scratch) / "gel.obj"
        mesh.export(mesh_path)
        scene = gs.Scene(
            show_viewer=False,
            renderer=gs.renderers.Rasterizer() if capture_camera else None,
            vis_options=gs.options.VisOptions(
                shadow=False, ambient_light=(0.28, 0.28, 0.28)
            )
            if capture_camera
            else None,
            sim_options=gs.options.SimOptions(
                dt=dt_s, substeps=substeps, gravity=(0.0, 0.0, 0.0)
            ),
            # TODO：FEM 隐式求解器的设置和效果需要进一步研究。
            fem_options=gs.options.FEMOptions(
                use_implicit_solver=True,
                enable_vertex_constraints=True,
                damping_alpha=2.0,
                damping_beta=0.005,
            ),
            # TODO：SAP 接触求解参数及其效果需要进一步研究。
            coupler_options=gs.options.SAPCouplerOptions(
                enable_rigid_fem_contact=True,
                enable_fem_self_tet_contact=False,
                rigid_floor_contact_type="none",
                fem_floor_contact_type="none",
                rigid_rigid_contact_type="none",
                sap_taud=0.001,
                n_sap_iterations=SAP_ITERATIONS,
                # The absolute solver tolerances otherwise swallow millimeter-scale impulses.
                sap_convergence_atol=1e-14,
                pcg_threshold=1e-14,
            ),
        )
        try:
            # TODO：后续统一封装传感器实体的添加流程，供不同物理后端共用。
            backing, housing_size, housing_center = add_backing(
                scene, spec, housing, Path(scratch), capture_camera
            )
            gel = scene.add_entity(
                gs.morphs.Mesh(
                    file=str(mesh_path),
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
                    # 隐式 FEM + SAP 仅支持二次型能量本构（linear / linear_corotated），
                    # 不支持 stable_neohookean；默认 linear_corotated 兼顾大旋转与 MPM 对照。
                    model=spec.model,
                    hydroelastic_modulus=hydroelastic_modulus_pa,
                ),
                surface=gs.surfaces.Default(color=spec.exterior_rgba, smooth=True)
                if capture_camera
                else None,
            )
            start_z = contact_height(spec, shape, y0, radius_m) + radius_m + clearance_m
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
                material=gs.materials.Rigid(coup_friction=spec.friction),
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
            rest = gel.get_state().pos.detach().cpu().numpy().reshape(-1, 3).copy()
            tets = gel.get_el2v().detach().cpu().numpy().copy()
            bonded = np.flatnonzero(np.isclose(rest[:, 2], 0.0, atol=1e-9)).astype(
                np.int32
            )
            if not bonded.size:
                raise RuntimeError("The FEM mesh has no vertices on the bonded face")
            gel.set_vertex_constraints(bonded, link=backing.base_link)

            yield BenchScene(
                scene,
                stage,
                camera,
                rest=rest,
                sample_positions=lambda: (
                    gel.get_state().pos.detach().cpu().numpy().reshape(-1, 3).copy()
                ),
                sample_contacts=lambda: _sample_contacts(scene, dt_s / substeps),
                start=(x0, y0, start_z),
                metadata={
                    "tets": tets,
                    "substep_s": dt_s / substeps,
                    "housing_size_m": np.asarray(housing_size),
                    "housing_center_m": np.asarray(housing_center),
                    "sphere_radius": np.asarray(radius_m),
                },
            )
        finally:
            scene.destroy()
