"""Synchronous XYZ fixed-bench environment built on ContactBackend and TactileRenderer."""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any, Self

import numpy as np
from numpy.typing import NDArray

from ..backends import (
    BACKENDS,
    ContactBackend,
    FemSapBackend,
    MpmLegacyBackend,
    RigidRole,
    create_backend,
    require_ipc,
)
from ..rendering.base import TactileRenderer, create_renderer
from ..sensors.markers import contact_face_mask
from ..sensors.mount import FixedBenchMount, MountedSensor, SensorInstaller
from ..sensors.presets import camera_for, get_sensor
from ..sensors.readings import contact_metadata
from ..sensors.spec import ContactPatch
from ..stage.indenter import PRIMITIVES, tool_mesh
from .press_runner import DEFAULT_HYDROELASTIC_MODULUS_PA, save_run
from .session import build_scene, init_device
from .stage_rig import (
    GAP_M,
    STEP_S,
    add_stage_camera,
    configure_slides,
    contact_height,
    stage_morph,
    surface_overlap,
    validate_stage,
)


@dataclass(frozen=True)
class Observation:
    """One synchronized sample, in sensor XYZ, metres, seconds, N and N m."""

    step: int
    time_s: float
    center: NDArray[np.float64]
    target: NDArray[np.float64]
    surface: NDArray[np.float64]
    markers: NDArray[np.float64]
    marker_disp: NDArray[np.float64]
    force_map: NDArray[np.float64]
    wrench: NDArray[np.float64]
    rgb: NDArray[np.uint8]
    depth: NDArray[np.float32]
    camera_rgb: NDArray[np.uint8] | None
    physics_s: float
    render_s: float


class BenchEnv:
    """Own a live fixed bench. Call reset before step, and close after use."""

    def __init__(
        self,
        sensor: str = "gelsight_mini",
        backend: str = "fem",
        shape: str = "sphere",
        *,
        radius_m: float = 0.003,
        renderer: str = "raster",
        optics: Path | None = None,
        texture: Path | None = None,
        spp: int | None = None,
        width_px: int | None = None,
        capture_camera: bool = False,
        record: bool = False,
        refine_levels: int | None = None,
    ) -> None:
        self.preset = get_sensor(sensor)
        if backend not in BACKENDS:
            raise ValueError(f"Unknown backend {backend!r}")
        if not np.isfinite(radius_m):
            raise ValueError("Tool radius must be finite")
        validate_stage(self.preset.gel, None, 2, 1, radius_m, 0, (0, 0), shape)
        self.backend, self.shape, self.radius = backend, shape, radius_m
        self.record = record
        self.capture_camera = capture_camera
        camera = camera_for(sensor, renderer, optics, spp, texture)
        if width_px is not None:
            if width_px < 16:
                raise ValueError("Preview width must be at least 16 pixels")
            scale = width_px / camera.width_px
            camera = replace(
                camera,
                width_px=width_px,
                height_px=round(camera.height_px * scale),
                focal_length_px=camera.focal_length_px * scale
                if camera.focal_length_px
                else None,
                blur_sigma_px=camera.blur_sigma_px * scale,
            )
        self.camera = camera
        self.patch = ContactPatch(
            (-radius_m, -radius_m),
            (radius_m, radius_m),
            self.preset.bench_refine_levels if refine_levels is None else refine_levels,
        )
        self._stack = ExitStack()
        self._scene: Any = None
        self._stage: Any = None
        self._ext_camera: Any = None
        self._tool: Any = None
        self._contact_backend: ContactBackend | None = None
        self._installer: SensorInstaller | None = None
        self._mounted: MountedSensor | None = None
        self._renderer: TactileRenderer | None = None
        self._start = np.zeros(3, dtype=np.float64)
        self._dofs: list[int] = []
        self._frames: list[
            tuple[dict[str, Any], NDArray[np.float64], NDArray[np.float64]]
        ] = []
        self._overlaps: list[int] = []
        self._info: dict[str, Any] = {}
        self._closed = False
        self._substeps = 1

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the scene and temporary files, including on early exit."""
        self._closed = True
        self._scene = None
        self._stage = None
        self._ext_camera = None
        self._tool = None
        self._contact_backend = None
        self._installer = None
        self._mounted = None
        self._renderer = None
        self._frames.clear()
        self._stack.close()

    def _build(self) -> None:
        import genesis as gs

        preset = self.preset
        gel = preset.gel
        if self.backend == "fem":
            contact_backend = create_backend(
                "fem", hydroelastic_modulus_pa=DEFAULT_HYDROELASTIC_MODULUS_PA
            )
        elif self.backend == "mpm":
            contact_backend = create_backend(
                "mpm",
                particle_spacing_m=preset.bench_particle_spacing_m,
                grid_spacing_m=preset.bench_grid_spacing_m,
            )
        else:
            contact_backend = create_backend("ipc")

        active_device = init_device()
        if contact_backend.requires_cuda:
            require_ipc(active_device)
        substeps = contact_backend.substeps(gel, STEP_S)
        solver_opts = contact_backend.solver_options(gel, STEP_S)

        scratch_dir = Path(
            self._stack.enter_context(TemporaryDirectory(prefix="gentac-env-"))
        )
        scene = gs.Scene(
            show_viewer=False,
            renderer=gs.renderers.Rasterizer() if self.capture_camera else None,
            vis_options=gs.options.VisOptions(
                shadow=False, ambient_light=(0.28, 0.28, 0.28)
            )
            if self.capture_camera
            else None,
            sim_options=gs.options.SimOptions(
                dt=STEP_S, substeps=substeps, gravity=(0.0, 0.0, 0.0)
            ),
            **solver_opts,
        )
        self._stack.callback(scene.destroy)

        contact_backend.on_scene_created(scene)
        installer = SensorInstaller(scene, contact_backend, scratch_dir)
        mount = FixedBenchMount(preset.housing, capture_camera=self.capture_camera)
        installer.add(
            preset,
            mount,
            patch=self.patch,
            force_resolution=(32, 24),
            reference_m=(0.0, 0.0, 0.0),
            name="bench",
            visible=self.capture_camera,
        )
        start_z = (
            contact_height(gel, self.shape, 0.0, self.radius) + self.radius + GAP_M
        )
        start = (0.0, 0.0, start_z)
        stage = scene.add_entity(
            stage_morph(scratch_dir, self.shape, self.radius, start, xyz=True),
            material=contact_backend.rigid_material(
                RigidRole.TOOL, coup_friction=gel.friction
            ),
            surface=gs.surfaces.Default(color=(0.94, 0.58, 0.24, 1.0), smooth=True)
            if self.capture_camera
            else None,
        )
        assert mount.housing_size_m is not None
        ext_camera = (
            add_stage_camera(scene, mount.housing_size_m, gel.size_m[2], self.radius)
            if self.capture_camera
            else None
        )
        build_scene(scene, capture_camera=self.capture_camera)
        mounted = installer.finalize()["bench"]
        tool = stage.get_link("indenter")
        if isinstance(contact_backend, MpmLegacyBackend):
            contact_backend.track_link(tool)
        contact_backend.mark_ready()

        self._scene = scene
        self._stage = stage
        self._ext_camera = ext_camera
        self._tool = tool
        self._contact_backend = contact_backend
        self._installer = installer
        self._mounted = mounted
        self._substeps = substeps
        self._start = np.array(start, dtype=np.float64)
        self._dofs = configure_slides(stage, "xyz")

        bound = mounted.bound
        self.rest = bound.rest_surface_m
        self.faces = bound.surface_faces
        self.top_faces = self.faces[contact_face_mask(self.rest, self.faces)]
        self.marker_rest = bound.marker_binding.rest_xyz
        self.marker_id = bound.marker_binding.ids
        self._renderer = create_renderer(
            self.rest, self.faces, self.marker_rest, self.camera
        )

    def reset(self) -> Observation:
        """Return the unloaded frame and start a new recording if enabled."""
        if self._closed:
            raise RuntimeError("This bench has been closed")
        try:
            if self._scene is None:
                self._build()
            else:
                self._scene.reset()
                assert self._contact_backend is not None
                self._contact_backend.reset()
                self._dofs = configure_slides(self._stage, "xyz")
                assert self._mounted is not None
                empty = np.empty((0, 3), dtype=np.float64)
                self._mounted.set_world_contacts(empty, empty)
            self._step = self._index = 0
            self._target = self._start.copy()
            self._frames.clear()
            self._overlaps = []
            return self._observe(0.0)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def move(dx: float = 0, dy: float = 0, dz: float = 0) -> tuple[float, float, float]:
        """Make an XYZ target increment in metres. Negative Z presses down."""
        return dx, dy, dz

    def step(
        self, action: tuple[float, float, float] = (0.0, 0.0, 0.0), *, steps: int = 1
    ) -> Observation:
        """Ramp one relative XYZ command over ``steps`` physics ticks and observe once."""
        if self._scene is None or self._installer is None:
            raise RuntimeError("Call reset() on an open bench before step()")
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        delta = np.asarray(action, dtype=float)
        if delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError("Expected a finite XYZ increment in meters")
        bounds = np.asarray(self.preset.gel.size_m[:2]) / 2 - self.radius
        target = self._target + delta
        if (
            np.any(np.abs(target[:2]) > bounds + 1e-12)
            or not self.radius < target[2] <= self._start[2] + 0.005
        ):
            raise ValueError("Target outside the sensor footprint or vertical travel")
        start_time = perf_counter()
        for i in range(1, steps + 1):
            command = self._target + delta * (i / steps) - self._start
            self._stage.control_dofs_position(command.tolist(), self._dofs)
            self._scene.step()
            self._step += 1
        self._installer.update_contacts([self._tool])
        self._target = target
        self._index += 1
        return self._observe(perf_counter() - start_time)

    def _observe(self, physics_s: float) -> Observation:
        assert self._mounted is not None and self._renderer is not None
        reading = self._mounted.read()
        if self._step == 0:
            surface = self.rest
            markers = self.marker_rest
            marker_disp = np.zeros_like(self.marker_rest)
            xyz = np.empty((0, 3), dtype=np.float64)
            force = np.empty((0, 3), dtype=np.float64)
            force_map = np.zeros((24, 32, 3), dtype=np.float64)
            wrench = np.zeros(6, dtype=np.float64)
        else:
            surface = reading.surface_xyz_m
            markers = reading.marker_xyz_m
            marker_disp = reading.marker_disp_m
            xyz = reading.contact_points_local_m
            force = reading.contact_forces_local_n
            force_map = reading.force_map_n
            wrench = reading.wrench
        center = self._tool.get_pos().detach().cpu().numpy().reshape(3).copy()
        start_time = perf_counter()
        tactile, info = self._renderer.render_batch(
            surface[None], markers[None], first_frame=self._index
        )
        render_s = perf_counter() - start_time
        frame: dict[str, Any] = {k: v[0] for k, v in tactile.items()}
        rgb = frame["tactile_rgb"]
        depth = frame["tactile_depth_m"]
        uv = frame["tactile_marker_uv_px"]
        if not self._step:
            self._depth0, self._uv0 = depth.copy(), uv.copy()
        external = (
            np.asarray(self._ext_camera.render(rgb=True)[0]).copy()
            if self._ext_camera is not None
            else None
        )
        obs = Observation(
            self._step,
            self._step * STEP_S,
            center,
            self._target.copy(),
            surface,
            markers,
            marker_disp,
            force_map,
            wrench,
            rgb,
            depth,
            external,
            physics_s,
            render_s,
        )
        if self.record:
            if info["z_buffer_frames"]:
                self._overlaps.append(self._index)
            self._info = info
            frame["tactile_depth_delta_m"] = depth - self._depth0
            frame["tactile_marker_disp_px"] = uv - self._uv0
            if external is not None:
                frame["camera_rgb"] = external
            velocity = (
                self._stage.get_dofs_velocity(self._dofs)
                .detach()
                .cpu()
                .numpy()
                .reshape(3)
                .copy()
            )
            frame.update(
                contact_force_map_n=force_map,
                contact_wrench=wrench,
                step=self._step,
                time_s=obs.time_s,
                surface_xyz_m=surface,
                marker_xyz_m=markers,
                marker_disp_m=obs.marker_disp,
                indenter_center_m=center,
                indenter_target_center_m=obs.target,
                indenter_velocity_m_s=velocity,
                surface_overlap_m=surface_overlap(
                    surface, self.top_faces, center, self.radius, self.shape
                ),
            )
            self._frames.append((frame, xyz, force))
        return obs

    def save(self, output: Path, *, overwrite: bool = False) -> dict[str, Any]:
        """Write this episode in the offline bench format without rendering again."""
        if not self._frames or self._scene is None or self._contact_backend is None:
            raise RuntimeError("Use record=True and save before resetting or closing")
        output = Path(output)
        if output.exists() and not overwrite:
            raise FileExistsError(output)
        frames, points, forces = zip(*self._frames, strict=True)
        arrays: dict[str, Any] = {
            key: np.stack([f[key] for f in frames]) for key in frames[0]
        }
        size = np.full(3, 2 * self.radius)
        if self.shape not in PRIMITIVES:
            mesh = tool_mesh(self.shape, self.radius)
            size = mesh.extents
            arrays.update(indenter_vertices_m=mesh.vertices, indenter_faces=mesh.faces)
        arrays.update(
            surface_rest_m=self.rest,
            surface_faces=self.faces,
            marker_id=self.marker_id,
            marker_rest_m=self.marker_rest,
            indenter_shape=self.shape,
            indenter_size_m=size,
            indenter_height_m=size[2],
            indenter_radius_m=self.radius,
            wrench_reference_m=np.zeros(3),
            contact_offsets=np.cumsum([0, *map(len, points)]),
            contact_points_m=np.concatenate(points),
            contact_forces_n=np.concatenate(forces),
        )
        preset = self.preset
        contact = contact_metadata(arrays["contact_wrench"], (32, 24), (0, 0, 0))
        assert self._mounted is not None
        contact.update(self._mounted.bound.metadata.get("backend_info", {}))
        if isinstance(self._contact_backend, FemSapBackend):
            contact.update(
                substep_s=STEP_S / self._substeps,
                sap_iterations=self._contact_backend.config.sap_iterations,
                hydroelastic_modulus_pa=DEFAULT_HYDROELASTIC_MODULUS_PA,
            )
        report: dict[str, Any] = {
            "scenario": "online_bench",
            "sensor": preset.name,
            "backend": self._contact_backend.backend_id,
            "steps": self._step,
            "step_s": STEP_S,
            "samples": len(frames),
            "contact": contact,
            "indenter_shape": self.shape,
            "indenter_size_m": size.tolist(),
            "gel": asdict(preset.gel),
            "housing": asdict(preset.housing),
            "refinement": asdict(self.patch),
            "plate": preset.plate.metadata(preset.gel) if preset.plate else None,
            "bond_target": "plate" if preset.plate else "housing",
            "marker_layout": asdict(preset.markers),
            "stage": {"control": "relative_xyz"},
            "max_surface_overlap_m": float(arrays["surface_overlap_m"].max()),
            "tactile_camera": {**self._info, "z_buffer_frames": self._overlaps.copy()},
        }
        return save_run(output, arrays, report, None, overwrite)
