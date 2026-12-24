"""Unified fixed-stage indentation runner built on ContactBackend and SensorInstaller."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy.spatial.transform import Rotation

from ..backends import (
    BACKENDS,
    ContactBackend,
    FemIpcBackend,
    FemSapBackend,
    MpmLegacyBackend,
    RigidRole,
    create_backend,
    require_ipc,
)
from ..rendering.base import render_tactile
from ..rendering.camera import CameraSpec
from ..sensors.markers import contact_face_mask
from ..sensors.mount import FixedBenchMount, MountedSensor, SensorInstaller
from ..sensors.presets import SensorSpec, get_sensor
from ..sensors.readings import contact_metadata, contact_series, surface_force_map
from ..sensors.spec import ContactPatch, GelSpec, HousingSpec, MarkerGrid
from ..stage.force_control import HOLD, ForceControl, summarize_loads
from ..stage.indenter import PRIMITIVES, tool_mesh
from ..stage.motion import Motion, compile_motion
from .session import build_scene, init_device
from .stage_rig import (
    GAP_M,
    RELEASE_GAP_M,
    STAGE_KP,
    STAGE_KV,
    STAGE_LINK_MASS_KG,
    STAGE_MAX_FORCE_N,
    STAGE_MAX_TORQUE_NM,
    STAGE_YAW_KP,
    STAGE_YAW_KV,
    STEP_S,
    StageSession,
    add_stage_camera,
    contact_height,
    stage_morph,
    surface_overlap,
    validate_stage,
)

DEFAULT_RADIUS_M = 0.003
DEFAULT_HYDROELASTIC_MODULUS_PA = 2_000_000.0


def _swept_footprint(
    path: NDArray[np.floating], yaw: NDArray[np.floating], shape: str, radius: float
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if shape in ("sphere", "cylinder"):
        return path.min(axis=0) - radius, path.max(axis=0) + radius
    if shape == "box":
        span = radius * (np.abs(np.cos(yaw)) + np.abs(np.sin(yaw)))
        return (path - span[:, None]).min(axis=0), (path + span[:, None]).max(axis=0)
    footprint = np.unique(tool_mesh(shape, radius).vertices[:, :2], axis=0)
    lower, upper = np.full(2, np.inf), np.full(2, -np.inf)
    for center, angle in zip(path, yaw, strict=True):
        cosine, sine = np.cos(angle), np.sin(angle)
        vertices = center + footprint @ [[cosine, sine], [-sine, cosine]]
        np.minimum(lower, vertices.min(axis=0), out=lower)
        np.maximum(upper, vertices.max(axis=0), out=upper)
    return lower, upper


def _effective_sensor_spec(
    preset: SensorSpec,
    gel: GelSpec,
    housing: HousingSpec,
    markers: MarkerGrid,
    tactile_camera: CameraSpec | None,
) -> SensorSpec:
    camera = (
        tactile_camera
        if tactile_camera is not None
        else (
            preset.camera
            if preset.camera.plate == housing.plate
            else replace(preset.camera, plate=housing.plate)
        )
    )
    return replace(
        preset,
        gel=gel,
        housing=housing,
        markers=markers,
        camera=camera,
    )


def save_run(
    output: Path,
    arrays: dict[str, Any],
    report: dict[str, Any],
    camera: CameraSpec | None,
    overwrite: bool,
) -> dict[str, Any]:
    """Persist ``state.npz``, ``run.json``, and optional tactile renders atomically."""
    gel = report.get("gel", {})
    if camera and camera.profile in ("raster", "pathtrace") and "plate" in report:
        recorded = report["plate"]
        if bool(recorded) != bool(camera.plate) or (
            recorded and recorded["thickness_m"] != camera.plate.thickness_m
        ):
            raise ValueError("Optical support plate must match the saved geometry")
    if report.get("plate"):
        # Measure the recorded bond in the current plate frame. Do not snap
        # reconstructed particles or time-staggered link constraints to the plate.
        rest = arrays["surface_rest_m"]
        bottom = np.isclose(rest[:, 2], 0.0, atol=1e-8)
        if not bottom.any():
            raise ValueError("The plate requires a bonded gel surface at z=0")
        delta = arrays["surface_xyz_m"][:, bottom] - rest[bottom]
        report.setdefault("surface_diagnostics", {}).update(
            max_bond_displacement_m=float(np.linalg.norm(delta, axis=-1).max()),
            max_bond_normal_error_m=float(np.abs(delta[..., 2]).max()),
        )
    if gel.get("crown_m") and "contact_force_map_n" in arrays:
        arrays.update(
            surface_force_map(
                arrays["contact_force_map_n"], gel["size_m"][1], gel["crown_m"]
            )
        )
        report["contact"]["surface_channels"] = ["Tx_N", "Ty_N", "N_outward_N"]
        report["contact"]["surface_basis"] = (
            "Rows of local axes in sensor XYZ at each rest grid row center"
        )
    if camera is not None:
        tactile, report["tactile_camera"] = render_tactile(
            arrays["surface_rest_m"],
            arrays["surface_xyz_m"],
            arrays["surface_faces"],
            arrays["marker_xyz_m"],
            camera,
            marker_rest=arrays["marker_rest_m"],
        )
        arrays.update(tactile)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp)
        np.savez_compressed(staging / "state.npz", **arrays)
        if "tactile_rgb" in arrays:
            rgb = arrays["tactile_rgb"]
            indices = [0, len(rgb) - 1]
            if "motion" in report or "sensor_world_xyz_m" in arrays:
                loaded = int(np.argmin(arrays["contact_wrench"][:, 2]))
                if 0 < loaded < len(rgb) - 1:
                    indices.insert(1, loaded)
            elif report.get("release"):
                # The final frame has no contact. Include the loaded frame just
                # before withdrawal so the preview also shows shear.
                loaded = (
                    np.searchsorted(
                        arrays["step"], 0.7 * arrays["step"][-1], side="right"
                    )
                    - 1
                )
                if loaded > 0:
                    indices.insert(1, int(loaded))
            report["tactile_camera"]["preview_frames"] = indices
            Image.fromarray(np.concatenate(rgb[indices], axis=1)).save(
                staging / "tactile-preview.png"
            )
        (staging / "run.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        output.mkdir(exist_ok=overwrite)
        for artifact in staging.iterdir():
            artifact.replace(output / artifact.name)
    return report


_save_run = save_run


def _make_contact_backend(
    backend_name: str,
    *,
    hydroelastic_modulus_pa: float | None,
    particle_spacing_m: float | None,
    grid_spacing_m: float | None,
) -> ContactBackend:
    if backend_name == "fem":
        modulus = (
            DEFAULT_HYDROELASTIC_MODULUS_PA
            if hydroelastic_modulus_pa is None
            else hydroelastic_modulus_pa
        )
        if not np.isfinite(modulus) or modulus <= 0:
            raise ValueError("Hydroelastic modulus must be positive")
        return create_backend("fem", hydroelastic_modulus_pa=modulus)
    if backend_name == "mpm":
        return create_backend(
            "mpm",
            particle_spacing_m=particle_spacing_m,
            grid_spacing_m=grid_spacing_m,
        )
    if backend_name == "ipc":
        kwargs: dict[str, Any] = {}
        if hydroelastic_modulus_pa is not None:
            if not np.isfinite(hydroelastic_modulus_pa) or hydroelastic_modulus_pa <= 0:
                raise ValueError("Hydroelastic modulus must be positive")
            kwargs["hydroelastic_modulus_pa"] = hydroelastic_modulus_pa
        return create_backend("ipc", **kwargs)
    raise ValueError(f"Unknown backend {backend_name!r}")


class BenchPressRunner:
    """Backend-agnostic fixed-stage press runner built on ``ContactBackend``."""

    def __init__(
        self,
        *,
        backend: str = "fem",
        sensor: str = "gelsight_mini",
        shape: str = "sphere",
        gel: GelSpec | None = None,
        markers: MarkerGrid | None = None,
        housing: HousingSpec | None = None,
        radius_m: float = DEFAULT_RADIUS_M,
        hydroelastic_modulus_pa: float | None = None,
        refine_levels: int | None = None,
        particle_spacing_m: float | None = None,
        grid_spacing_m: float | None = None,
        capture_camera: bool = False,
        tactile_camera: CameraSpec | None | bool = True,
        force_resolution: tuple[int, int] = (32, 24),
        reference_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        offset_m: tuple[float, float] = (0.0, 0.0),
        dt_s: float = STEP_S,
        clearance_m: float | None = None,
    ) -> None:
        if not np.isfinite(dt_s) or dt_s <= 0:
            raise ValueError("dt_s must be positive and finite")
        if clearance_m is not None and (
            not np.isfinite(clearance_m) or clearance_m < 0
        ):
            raise ValueError("clearance_m must be nonnegative and finite")

        self.preset = get_sensor(sensor)
        self.sensor = sensor
        self.shape = shape
        self.gel = gel or self.preset.gel
        self.markers = markers or self.preset.markers
        self.housing = housing or self.preset.housing
        if isinstance(tactile_camera, bool):
            tactile_camera = self.preset.camera if tactile_camera else None
        if (
            tactile_camera
            and tactile_camera.profile in ("raster", "pathtrace")
            and tactile_camera.plate != self.housing.plate
        ):
            raise ValueError("Physical and optical support plates must match")
        self.tactile_camera = tactile_camera

        if backend not in BACKENDS:
            raise ValueError(f"Unknown backend {backend!r}")
        self.backend_name = backend
        if backend == "mpm" and hydroelastic_modulus_pa is not None:
            raise ValueError("Hydroelastic modulus is specific to FEM + SAP")
        if backend == "mpm":
            if particle_spacing_m is None:
                particle_spacing_m = self.preset.bench_particle_spacing_m
            if grid_spacing_m is None:
                grid_spacing_m = self.preset.bench_grid_spacing_m
        if backend != "mpm" and (
            particle_spacing_m is not None or grid_spacing_m is not None
        ):
            raise ValueError(
                "Particle spacing and grid spacing require the MPM backend"
            )
        if len(force_resolution) != 2 or any(
            not isinstance(n, int) or n < 1 for n in force_resolution
        ):
            raise ValueError("Force map width and height must be positive integers")
        if np.shape(reference_m) != (3,) or not np.isfinite(reference_m).all():
            raise ValueError("Wrench reference must be a finite 3D point")

        self.radius_m = radius_m
        self.hydroelastic_modulus_pa = (
            DEFAULT_HYDROELASTIC_MODULUS_PA
            if backend == "fem" and hydroelastic_modulus_pa is None
            else hydroelastic_modulus_pa
        )
        self.refine_levels = (
            self.preset.bench_refine_levels if refine_levels is None else refine_levels
        )
        self.particle_spacing_m = particle_spacing_m
        self.grid_spacing_m = grid_spacing_m
        self.capture_camera = capture_camera
        self.force_resolution = force_resolution
        self.reference_m = reference_m
        self.offset_m = offset_m
        self.dt_s = dt_s
        self.clearance_m = clearance_m

    @contextmanager
    def open_session(
        self,
        patch: ContactPatch,
        *,
        release: bool = False,
        free: bool = False,
        xyz: bool = False,
        yaw: bool = False,
    ) -> Iterator[tuple[StageSession, MountedSensor, ContactBackend]]:
        """Build the unified Genesis fixed-stage scene and release it on exit."""
        import genesis as gs

        gel = self.gel
        height = gel.size_m[2]
        x0, y0 = self.offset_m
        clearance_m = (
            (RELEASE_GAP_M if release and not free else GAP_M)
            if self.clearance_m is None
            else self.clearance_m
        )
        start_z = (
            contact_height(gel, self.shape, y0, self.radius_m)
            + self.radius_m
            + clearance_m
        )
        contact_backend = _make_contact_backend(
            self.backend_name,
            hydroelastic_modulus_pa=self.hydroelastic_modulus_pa,
            particle_spacing_m=self.particle_spacing_m,
            grid_spacing_m=self.grid_spacing_m,
        )
        active_device = init_device()
        if contact_backend.requires_cuda:
            require_ipc(active_device)
        substeps = contact_backend.substeps(gel, self.dt_s)
        solver_opts = contact_backend.solver_options(gel, self.dt_s)
        effective_spec = _effective_sensor_spec(
            self.preset, gel, self.housing, self.markers, self.tactile_camera
        )

        with TemporaryDirectory(prefix=f"gentac-{self.backend_name}-") as scratch:
            scratch_dir = Path(scratch)
            scene = gs.Scene(
                show_viewer=False,
                renderer=gs.renderers.Rasterizer() if self.capture_camera else None,
                vis_options=gs.options.VisOptions(
                    shadow=False, ambient_light=(0.28, 0.28, 0.28)
                )
                if self.capture_camera
                else None,
                sim_options=gs.options.SimOptions(
                    dt=self.dt_s, substeps=substeps, gravity=(0.0, 0.0, 0.0)
                ),
                **solver_opts,
            )
            try:
                contact_backend.on_scene_created(scene)
                installer = SensorInstaller(scene, contact_backend, scratch_dir)
                mount = FixedBenchMount(
                    self.housing, capture_camera=self.capture_camera
                )
                installer.add(
                    effective_spec,
                    mount,
                    patch=patch,
                    force_resolution=self.force_resolution,
                    reference_m=self.reference_m,
                    name="press",
                    visible=self.capture_camera,
                )
                stage = scene.add_entity(
                    stage_morph(
                        scratch_dir,
                        self.shape,
                        self.radius_m,
                        (x0, y0, start_z),
                        free=free,
                        xyz=xyz,
                        yaw=yaw,
                    ),
                    material=contact_backend.rigid_material(
                        RigidRole.TOOL, coup_friction=gel.friction
                    ),
                    surface=gs.surfaces.Default(
                        color=(0.94, 0.58, 0.24, 1.0), smooth=True
                    )
                    if self.capture_camera
                    else None,
                )
                assert mount.housing_size_m is not None
                assert mount.housing_center_m is not None
                camera = (
                    add_stage_camera(scene, mount.housing_size_m, height, self.radius_m)
                    if self.capture_camera
                    else None
                )
                build_scene(scene, capture_camera=self.capture_camera)
                mounted = installer.finalize()["press"]
                tool_link = stage.get_link("indenter")
                if isinstance(contact_backend, MpmLegacyBackend):
                    contact_backend.track_link(tool_link)
                contact_backend.mark_ready()

                bound = mounted.bound
                metadata: dict[str, Any] = {
                    "substep_s": self.dt_s / substeps,
                    "substeps": substeps,
                    "housing_size_m": np.asarray(mount.housing_size_m),
                    "housing_center_m": np.asarray(mount.housing_center_m),
                    "sphere_radius": np.asarray(self.radius_m),
                    "surface_faces": bound.surface_faces,
                }
                if "tets" in bound.metadata:
                    metadata["tets"] = bound.metadata["tets"]
                if "backend_info" in bound.metadata:
                    info = dict(bound.metadata["backend_info"])
                    info.setdefault("substeps", substeps)
                    if (
                        isinstance(contact_backend, MpmLegacyBackend)
                        and contact_backend._grid_spacing_m is not None
                    ):
                        info.setdefault(
                            "coupling_softness_m",
                            0.15 * contact_backend._grid_spacing_m,
                        )
                    metadata["backend_info"] = info

                session = StageSession(
                    scene=scene,
                    stage=stage,
                    camera=camera,
                    rest=bound.rest_surface_m,
                    sample_positions=bound.sample_world_surface,
                    sample_contacts=lambda: contact_backend.sample_contacts(
                        [tool_link]
                    )[0],
                    start=(x0, y0, start_z),
                    metadata=metadata,
                    sample_backend_positions=bound.sample_backend_nodes,
                )
                yield session, mounted, contact_backend
            finally:
                scene.destroy()

    def run(
        self,
        output: Path,
        *,
        depth_m: float | None = None,
        control: ForceControl | None = None,
        steps: int | None = None,
        save_every: int,
        slide_m: float = 0.0,
        release: bool = False,
        motion: list[dict[str, Any]] | None = None,
        control_mode: str = "position",
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Execute one fixed-stage press experiment and save sensor-frame outputs."""
        if motion is None and steps is None:
            raise ValueError("Legacy trajectories require a step count")
        if motion is not None and (
            control is not None or depth_m is not None or slide_m or release
        ):
            raise ValueError(
                "Motion actions cannot be combined with legacy trajectory options"
            )
        if motion is None and control is None and depth_m is None:
            depth_m = 0.0005
        if control is not None and (depth_m is not None or slide_m):
            raise ValueError("Force control does not accept depth or slide targets")

        x, y = self.offset_m
        compiled: Motion | None = None
        path = np.asarray([(x, y), (x + slide_m, y)])
        patch_lower = path.min(axis=0) - self.radius_m
        patch_upper = path.max(axis=0) + self.radius_m
        if motion is not None:
            validate_stage(
                self.gel,
                None,
                2,
                save_every,
                self.radius_m,
                0.0,
                self.offset_m,
                self.shape,
            )
            clearance_m = GAP_M if self.clearance_m is None else self.clearance_m
            initial_contact_z = contact_height(self.gel, self.shape, y, self.radius_m)

            def relative_contact_z(dy: float, yaw: float) -> float:
                return (
                    contact_height(self.gel, self.shape, y + dy, self.radius_m, yaw=yaw)
                    - initial_contact_z
                )

            compiled = compile_motion(
                motion,
                control_mode,
                self.dt_s,
                contact_z=relative_contact_z,
                gap_m=clearance_m,
                max_depth_m=min(float(self.gel.height_at(y)), self.radius_m),
            )
            steps = compiled.steps
            if control_mode == "position":
                path = compiled.targets[:, :2] + (x, y)
                patch_lower, patch_upper = _swept_footprint(
                    path, compiled.targets[:, 3], self.shape, self.radius_m
                )
                half_size = np.asarray(self.gel.size_m[:2]) / 2
                if np.any(patch_lower < -half_size) or np.any(patch_upper > half_size):
                    raise ValueError("The tool footprint must stay within the gel")
                minimum_bottom = (
                    initial_contact_z + clearance_m + compiled.targets[:, 2].min()
                )
                if minimum_bottom <= 0:
                    raise ValueError(
                        "The tool cannot pass through the gel's bonded face"
                    )
        else:
            assert steps is not None
            validate_stage(
                self.gel,
                depth_m,
                steps,
                save_every,
                self.radius_m,
                slide_m,
                self.offset_m,
                self.shape,
            )

        patch = ContactPatch(
            tuple(patch_lower),
            tuple(patch_upper),
            self.refine_levels,
        )
        if output.exists() and not overwrite:
            raise FileExistsError(
                f"{output} already exists. Choose a new directory or pass --overwrite."
            )
        if output.exists() and not output.is_dir():
            raise NotADirectoryError(output)

        assert steps is not None
        free = compiled.mode == "force" if compiled is not None else control is not None
        xyz = compiled is not None and compiled.mode == "position"
        yaw = compiled is not None and compiled.mode == "position"

        with self.open_session(patch, release=release, free=free, xyz=xyz, yaw=yaw) as (
            session,
            mounted,
            contact_backend,
        ):
            state = session.run(
                steps=steps,
                save_every=save_every,
                depth_m=depth_m,
                slide_m=slide_m,
                release=release,
                control=control,
                motion=compiled,
                dt_s=self.dt_s,
            )
            bound = mounted.bound
            backend_nodes_count = (
                len(bound.sample_backend_nodes())
                if bound.sample_backend_nodes is not None
                else len(bound.rest_surface_m)
            )
            backend_id = contact_backend.backend_id
            info = _build_contact_info(
                contact_backend, bound, state, backend_nodes_count
            )

        offsets = state["contact_offsets"]
        loads = contact_series(
            state["contact_points_m"],
            state["contact_forces_n"],
            offsets,
            self.gel.size_m,
            self.force_resolution,
            self.reference_m,
        )
        surface_rest = state["rest"]
        surface_xyz = state["positions"]
        surface_faces = state["surface_faces"]
        binding = bound.marker_binding
        markers_xyz = np.einsum(
            "fkvi,kv->fki", surface_xyz[:, binding.faces], binding.weights
        )
        marker_disp = markers_xyz - markers_xyz[0]

        centers = state["indenter_center"]
        radius = self.radius_m
        if not np.isfinite(surface_xyz).all() or not np.isfinite(markers_xyz).all():
            raise RuntimeError("Solver returned non-finite positions")
        top_faces = surface_faces[contact_face_mask(surface_rest, surface_faces)]
        contact_face = np.unique(top_faces)
        if "indenter_quat_wxyz" in state and self.shape != "sphere":
            rotation = Rotation.from_quat(
                state["indenter_quat_wxyz"][:, [1, 2, 3, 0]]
            ).as_matrix()
            local = (surface_xyz - centers[:, None, :]) @ rotation
            overlap = [
                surface_overlap(v, top_faces, np.zeros(3), radius, self.shape)
                for v in local
            ]
        else:
            overlap = [
                surface_overlap(vertices, top_faces, center, radius, self.shape)
                for vertices, center in zip(surface_xyz, centers, strict=True)
            ]
        max_down = float(
            np.max(
                surface_rest[None, contact_face, 2] - surface_xyz[:, contact_face, 2]
            )
        )
        peak_marker_xy = float(np.max(np.linalg.norm(marker_disp[..., :2], axis=-1)))
        if motion is None and max_down <= 1e-7:
            raise RuntimeError("The contact face did not measurably deform")

        xy = surface_xyz[:, top_faces, :2]
        u = xy[:, :, 1] - xy[:, :, 0]
        v = xy[:, :, 2] - xy[:, :, 0]
        folds = np.count_nonzero(
            u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0] <= 0, axis=1
        )
        mesh = tool_mesh(self.shape, radius) if self.shape not in PRIMITIVES else None
        tool_size = mesh.extents.tolist() if mesh is not None else [2 * radius] * 3

        report: dict[str, Any] = {
            "refinement": {
                **asdict(patch),
                "target": "FEM boundary before tetrahedralization"
                if self.backend_name != "mpm"
                else "MPM material surface readout",
                "top_vertices": len(contact_face),
                "patch_vertices": int(
                    np.sum(
                        np.all(
                            (surface_rest[contact_face, :2] >= patch.lower_m)
                            & (surface_rest[contact_face, :2] <= patch.upper_m),
                            axis=1,
                        )
                    )
                ),
            },
            "surface_diagnostics": {
                "max_nonpositive_xy_faces": int(folds.max()),
                "final_marker_displacement_m": float(
                    np.linalg.norm(marker_disp[-1], axis=-1).max()
                ),
                "final_force_n": loads["contact_wrench"][-1, :3].tolist(),
            },
            "backend": backend_id,
            "sensor": self.sensor,
            "indenter_shape": self.shape,
            "indenter_size_m": tool_size,
            "indenter_geometry": "procedural UniVTAC category approximation, no convexification"
            if mesh is not None
            else "primitive",
            "overlap_method": "sampled lower mesh against contact triangles"
            if mesh is not None
            else "nearest triangle"
            if self.shape == "sphere"
            else "flat bottom grid, rim and surface vertices",
            "frame": "sensor",
            "mount": {
                "parent": "world",
                "translation_m": [0.0, 0.0, 0.0],
                "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
            },
            "gel": asdict(self.gel),
            "plate": self.housing.plate.metadata(self.gel)
            if self.housing.plate
            else None,
            "bond_target": "plate" if self.housing.plate else "housing",
            "housing": {
                "size_m": state["housing_size_m"].tolist(),
                "center_m": state["housing_center_m"].tolist(),
                "bonded_face": self.gel.bonded_face,
                "shape": "tapered envelope" if self.housing.tapered else "box",
                **(
                    {"normalized_sections": self.housing.sections}
                    if self.housing.sections
                    else {}
                ),
            },
            "gel_volume_m3": self.gel.volume_m3,
            "marker_layout": asdict(self.markers),
            "preset_dimensions_and_marker_counts_reference": self.preset.reference
            if self.gel.size_m == self.preset.gel.size_m
            and self.markers == self.preset.markers
            else None,
            "preset_assumptions": self.preset.model_notes
            or "bottom-only bonding, provisional marker layout, optics and mechanics",
            "surface_profile": "parabolic Y crown, estimated from thickness range"
            if self.gel.crown_m
            else "plane",
            "initial_gap_m": float(
                centers[0, 2]
                - radius
                - contact_height(self.gel, self.shape, self.offset_m[1], self.radius_m)
            ),
            "requested_depth_m": depth_m,
            "steps": steps,
            "step_s": self.dt_s,
            "save_every": save_every,
            "requested_slide_m": slide_m,
            "offset_m": self.offset_m,
            "release": release,
            "contact": {
                **info,
                **contact_metadata(
                    loads["contact_wrench"], self.force_resolution, self.reference_m
                ),
            },
            "actual_final_depth_m": float(
                contact_height(self.gel, self.shape, self.offset_m[1], self.radius_m)
                + radius
                - centers[-1, 2]
            ),
            "actual_final_slide_m": float(centers[-1, 0] - centers[0, 0]),
            **({"sphere_radius_m": radius} if self.shape == "sphere" else {}),
            "stage": {
                "kp_n_m": STAGE_KP,
                "kv_n_s_m": STAGE_KV,
                "max_force_n_per_axis": STAGE_MAX_FORCE_N,
                "effective_mass_kg_per_moving_link": STAGE_LINK_MASS_KG,
            },
            **(
                {"hydroelastic_modulus_pa": self.hydroelastic_modulus_pa}
                if self.backend_name == "fem"
                else {}
            ),
            "max_surface_down_m": max_down,
            "max_marker_in_plane_m": peak_marker_xy,
            "max_surface_overlap_m": max(overlap),
        }
        arrays: dict[str, Any] = dict(
            step=state["step"],
            time_s=state["time_s"],
            surface_rest_m=surface_rest,
            surface_xyz_m=surface_xyz,
            surface_faces=surface_faces,
            marker_id=binding.ids,
            marker_rest_m=markers_xyz[0],
            marker_xyz_m=markers_xyz,
            marker_disp_m=marker_disp,
            indenter_center_m=centers,
            indenter_velocity_m_s=state["indenter_velocity"],
            indenter_shape=self.shape,
            indenter_size_m=tool_size,
            indenter_radius_m=radius,
            indenter_height_m=tool_size[2],
            **(
                {"indenter_vertices_m": mesh.vertices, "indenter_faces": mesh.faces}
                if mesh is not None
                else {}
            ),
            surface_overlap_m=overlap,
            contact_offsets=offsets,
            contact_points_m=state["contact_points_m"],
            contact_forces_n=state["contact_forces_n"],
            wrench_reference_m=self.reference_m,
            **loads,
            **({"camera_rgb": state["camera_rgb"]} if self.capture_camera else {}),
        )
        if compiled is not None:
            arrays.update(
                action_index=state["action_index"],
                action_name=state["action_name"],
                action_phase=state["action_phase"],
                backend_xyz_m=state["backend_xyz_m"],
                indenter_quat_wxyz=state["indenter_quat_wxyz"],
                indenter_angular_velocity_rad_s=state[
                    "indenter_angular_velocity_rad_s"
                ],
            )
            if "tets" in state:
                arrays["backend_tets"] = state["tets"]
            report["stage"]["control"] = compiled.mode
            report["motion"] = motion
            report["release"] = bool(np.any(compiled.action_name == "release"))
            report["action_end_steps"] = compiled.boundaries.tolist()
            report["actual_final_slide_xy_m"] = (
                centers[-1, :2] - centers[0, :2]
            ).tolist()
            if compiled.mode == "position":
                press_depths = [
                    float(action["depth_mm"]) * 1e-3
                    for action in motion
                    if action.get("action", action.get("type")) == "press"
                ]
                report["requested_depth_m"] = max(press_depths, default=None)
                report["requested_slide_m"] = float(compiled.targets[-1, 0])
                report["requested_slide_xy_m"] = compiled.targets[-1, :2].tolist()
                w, _, _, z = state["indenter_quat_wxyz"][-1]
                yaw_angle = 2 * np.arctan2(z, w)
                report["actual_final_depth_m"] = float(
                    contact_height(
                        self.gel, self.shape, centers[-1, 1], radius, yaw=yaw_angle
                    )
                    + radius
                    - centers[-1, 2]
                )
                arrays["indenter_target_center_m"] = state["indenter_target_center"]
                arrays["indenter_target_quat_wxyz"] = state["indenter_target_quat_wxyz"]
                report["stage"].update(
                    yaw_kp_nm_rad=STAGE_YAW_KP,
                    yaw_kv_nm_s_rad=STAGE_YAW_KV,
                    max_yaw_torque_nm=STAGE_MAX_TORQUE_NM,
                    yaw_rotor_inertia_kg_m2=0.0,
                )
            else:
                report["requested_slide_m"] = None
                arrays["command_wrench"] = state["command_wrench"]
                applied = state["command_wrench"].copy()
                applied[:, 3:] += np.cross(centers - self.reference_m, applied[:, :3])
                mask = state["quiet_hold"]
                arrays.update(applied_wrench=applied, quasistatic_mask=mask)
                residual = loads["contact_wrench"][mask] - applied[mask]
                report["stage"] = {
                    "control": "force",
                    "tool_mass_kg": float(state["tool_mass_kg"]),
                    "gravity_m_s2": 0.0,
                    "application": "sensor axes at free tool datum (COM)",
                    "reference": "applied_wrench about wrench_reference_m",
                    "criteria": asdict(HOLD),
                    "hold_samples": int(mask.sum()),
                    "missing_contact_samples": int(
                        (mask & (np.diff(offsets) == 0)).sum()
                    ),
                    "mean_error": residual.mean(axis=0).tolist()
                    if mask.any()
                    else None,
                    "rmse": np.sqrt(np.mean(residual**2, axis=0)).tolist()
                    if mask.any()
                    else None,
                }
            if self.shape != "sphere":
                report["overlap_axis"] = "tool local Z (lower envelope only)"
        elif control is not None:
            extra, report["stage"] = summarize_loads(
                control, state, self.reference_m, loads["contact_wrench"]
            )
            arrays.update(extra)
            report["requested_slide_m"] = None
            report["overlap_axis"] = (
                "tool local Z (lower envelope only)"
                if self.shape != "sphere"
                else "radial"
            )
            report["actual_final_slide_xy_m"] = (
                centers[-1, :2] - centers[0, :2]
            ).tolist()
        else:
            report["stage"]["control"] = "position"
            arrays["indenter_target_center_m"] = state["indenter_target_center"]

        return save_run(output, arrays, report, self.tactile_camera, overwrite)


def _build_contact_info(
    contact_backend: ContactBackend,
    bound: Any,
    state: dict[str, Any],
    volume_vertices: int,
) -> dict[str, Any]:
    if isinstance(contact_backend, FemSapBackend):
        return {
            "source": "Genesis 1.4.6 rigid-FEM SAP gamma on gel / last substep duration",
            "substep_s": state["substep_s"],
            "sap_iterations": contact_backend.config.sap_iterations,
            "tetrahedra": len(state["tets"]),
            "volume_vertices": volume_vertices,
        }
    if isinstance(contact_backend, MpmLegacyBackend):
        return dict(state["backend_info"])
    if isinstance(contact_backend, FemIpcBackend):
        return {
            "source": bound.metadata["contact_source"],
            "substep_s": state["substep_s"],
            "tetrahedra": len(state["tets"]),
            "volume_vertices": volume_vertices,
            "bond": bound.metadata["bond"],
            "bond_strength": bound.metadata["bond_strength"],
        }
    return {"substep_s": state["substep_s"]}


def run(
    output: Path,
    *,
    depth_m: float | None = None,
    control: ForceControl | None = None,
    steps: int | None = None,
    save_every: int,
    backend: str = "fem",
    sensor: str = "gelsight_mini",
    shape: str = "sphere",
    gel: GelSpec | None = None,
    markers: MarkerGrid | None = None,
    radius_m: float = DEFAULT_RADIUS_M,
    hydroelastic_modulus_pa: float | None = None,
    refine_levels: int | None = None,
    particle_spacing_m: float | None = None,
    grid_spacing_m: float | None = None,
    overwrite: bool = False,
    capture_camera: bool = False,
    housing: HousingSpec | None = None,
    slide_m: float = 0.0,
    tactile_camera: CameraSpec | None | bool = True,
    force_resolution: tuple[int, int] = (32, 24),
    reference_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    offset_m: tuple[float, float] = (0.0, 0.0),
    release: bool = False,
    motion: list[dict[str, Any]] | None = None,
    control_mode: str = "position",
    dt_s: float = STEP_S,
    clearance_m: float | None = None,
) -> dict[str, Any]:
    """Simulate a fixed, world-aligned sensor and save its surface and marker trajectories."""
    runner = BenchPressRunner(
        backend=backend,
        sensor=sensor,
        shape=shape,
        gel=gel,
        markers=markers,
        housing=housing,
        radius_m=radius_m,
        hydroelastic_modulus_pa=hydroelastic_modulus_pa,
        refine_levels=refine_levels,
        particle_spacing_m=particle_spacing_m,
        grid_spacing_m=grid_spacing_m,
        capture_camera=capture_camera,
        tactile_camera=tactile_camera,
        force_resolution=force_resolution,
        reference_m=reference_m,
        offset_m=offset_m,
        dt_s=dt_s,
        clearance_m=clearance_m,
    )
    return runner.run(
        output,
        depth_m=depth_m,
        control=control,
        steps=steps,
        save_every=save_every,
        slide_m=slide_m,
        release=release,
        motion=motion,
        control_mode=control_mode,
        overwrite=overwrite,
    )


def rerender(
    source: Path,
    output: Path,
    camera: CameraSpec,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Render saved geometry with new optics, preserving all physical readings."""
    if output.resolve() == source.resolve():
        raise ValueError(
            "Choose a separate output directory to preserve the source run"
        )
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} already exists. Pass --overwrite to reuse it.")
    report = json.loads((source / "run.json").read_text(encoding="utf-8"))
    report["rendered_from"] = str(source.resolve())
    if report.get("scenario") == "franka_grasp":
        if output.resolve().is_relative_to(
            source.resolve()
        ) or source.resolve().is_relative_to(output.resolve()):
            raise ValueError("Use separate input and output directories for a grasp")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as scratch:
            stage = Path(scratch)
            for side in ("left", "right"):
                rerender(source / side, stage / side, camera)
            shutil.copyfile(source / "state.npz", stage / "state.npz")
            (stage / "run.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
            if output.exists() and overwrite:
                shutil.copytree(stage, output, dirs_exist_ok=True)
            else:
                stage.rename(output)
        return report
    with np.load(source / "state.npz", allow_pickle=False) as saved:
        arrays = {
            key: saved[key] for key in saved.files if not key.startswith("tactile_")
        }
    return save_run(output, arrays, report, camera, overwrite)
