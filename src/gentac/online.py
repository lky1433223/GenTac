"""Synchronous XYZ bench control. Only explicit recordings retain past frames."""

from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Self

import numpy as np
from numpy.typing import NDArray

from .bench import STEP_S, configure_slides, surface_overlap, validate_bench
from .indentation import BACKENDS, DEFAULT_HYDROELASTIC_MODULUS_PA, _save_run
from .sensors.markers import bind_markers, bind_surface_markers, contact_face_mask
from .sensors.presets import camera_for, get_sensor
from .sensors.readings import contact_metadata, contact_readings
from .sensors.spec import ContactPatch
from .stage.indenter import PRIMITIVES, tool_mesh
from .tactile_camera import prepare_tactile


@dataclass(frozen=True)
class Observation:
    """One synchronized sample, in sensor XYZ, meters, seconds, N and N m."""

    step: int
    time_s: float
    center: NDArray
    target: NDArray
    surface: NDArray
    markers: NDArray
    marker_disp: NDArray
    force_map: NDArray
    wrench: NDArray
    rgb: NDArray
    depth: NDArray
    camera_rgb: NDArray | None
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
        validate_bench(self.preset.gel, None, 2, 1, radius_m, 0, (0, 0), shape)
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
        self._live = None
        self._frames = []
        self._closed = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the scene, including on early exit."""
        self._closed = True
        self._live = None
        self._tool = None
        self._frames.clear()
        self._render = None
        self._stack.close()

    def _build(self) -> None:
        preset = self.preset
        if self.backend == "fem":
            from .sap import open_bench

            opts = {"hydroelastic_modulus_pa": DEFAULT_HYDROELASTIC_MODULUS_PA}
        else:
            from .mpm import open_bench

            opts = {
                "particle_spacing_m": preset.bench_particle_spacing_m,
                "grid_spacing_m": preset.bench_grid_spacing_m,
            }
        live = self._stack.enter_context(
            open_bench(
                preset.gel,
                housing=preset.housing,
                radius_m=self.radius,
                shape=self.shape,
                xyz=True,
                patch=self.patch,
                capture_camera=self.capture_camera,
                **opts,
            )
        )
        self._live = live
        self._tool = live.stage.get_link("indenter")
        self._dofs = configure_slides(live.stage, "xyz")
        markers = preset.markers.positions(preset.gel)
        if self.backend == "fem":
            faces, ids, weights = bind_markers(
                live.rest, live.metadata["tets"], markers
            )
        else:
            faces = live.metadata["surface_faces"]
            ids, weights = bind_surface_markers(live.rest, faces, markers)
        self._vertices, inverse = np.unique(faces, return_inverse=True)
        self.faces = inverse.reshape(faces.shape)
        self.rest = live.rest[self._vertices]
        self.top_faces = self.faces[contact_face_mask(self.rest, self.faces)]
        self._ids, self._weights = ids, weights
        self.marker_rest = self._markers(live.rest)
        self.marker_id = np.arange(len(markers))
        self._render = prepare_tactile(
            self.rest, self.faces, self.marker_rest, self.camera
        )

    def _markers(self, points: NDArray) -> NDArray:
        return np.einsum("kvi,kv->ki", points[self._ids], self._weights)

    def reset(self) -> Observation:
        """Return the unloaded frame and start a new recording if enabled."""
        if self._closed:
            raise RuntimeError("This bench has been closed")
        try:
            if self._live is None:
                self._build()
            else:
                self._live.scene.reset()
                self._dofs = configure_slides(self._live.stage, "xyz")
            self._step = self._index = 0
            self._target = np.array(self._live.start)
            self._frames.clear()
            self._overlaps = []
            return self._observe(0.0)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def move(dx: float = 0, dy: float = 0, dz: float = 0) -> tuple[float, float, float]:
        """Make an XYZ target increment in meters. Negative Z presses down."""
        return dx, dy, dz

    def step(
        self, action: tuple[float, float, float] = (0.0, 0.0, 0.0), *, steps: int = 1
    ) -> Observation:
        """Ramp one relative XYZ command over steps physics ticks and observe once."""
        from time import perf_counter

        if self._live is None:
            raise RuntimeError("Call reset() on an open bench before step()")
        if type(steps) is not int or steps < 1:
            raise ValueError("steps must be a positive integer")
        delta = np.asarray(action, dtype=float)
        if delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError("Expected a finite XYZ increment in meters")
        live = self._live
        bounds = np.asarray(self.preset.gel.size_m[:2]) / 2 - self.radius
        target = self._target + delta
        if (
            np.any(abs(target[:2]) > bounds + 1e-12)
            or not self.radius < target[2] <= live.start[2] + 0.005
        ):
            raise ValueError("Target outside the sensor footprint or vertical travel")
        start = perf_counter()
        for i in range(1, steps + 1):
            command = self._target + delta * (i / steps) - live.start
            live.stage.control_dofs_position(command.tolist(), self._dofs)
            live.scene.step()
            self._step += 1
        self._target = target
        self._index += 1
        return self._observe(perf_counter() - start)

    def _observe(self, physics_s: float) -> Observation:
        from time import perf_counter

        live = self._live
        points = live.sample_positions() if self._step else live.rest
        surface = points[self._vertices]
        markers = self._markers(points)
        center = self._tool.get_pos().detach().cpu().numpy().reshape(3).copy()
        xyz, force = (
            live.sample_contacts()
            if self._step
            else (np.empty((0, 3)), np.empty((0, 3)))
        )
        loads = contact_readings(
            xyz, force, self.preset.gel.size_m, (32, 24), (0, 0, 0)
        )
        start = perf_counter()
        tactile, info = self._render(surface[None], markers[None], self._index)
        render_s = perf_counter() - start
        frame = {k: v[0] for k, v in tactile.items()}
        rgb = frame["tactile_rgb"]
        depth = frame["tactile_depth_m"]
        uv = frame["tactile_marker_uv_px"]
        if not self._step:
            self._depth0, self._uv0 = depth.copy(), uv.copy()
        external = (
            np.asarray(live.camera.render(rgb=True)[0]).copy()
            if live.camera is not None
            else None
        )
        obs = Observation(
            self._step,
            self._step * STEP_S,
            center,
            self._target.copy(),
            surface,
            markers,
            markers - self.marker_rest,
            loads["contact_force_map_n"],
            loads["contact_wrench"],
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
                live.stage.get_dofs_velocity(self._dofs)
                .detach()
                .cpu()
                .numpy()
                .reshape(3)
                .copy()
            )
            frame.update(
                loads,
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

    def save(self, output: Path, *, overwrite: bool = False) -> dict:
        """Write this episode in the offline bench format without rendering again."""
        if not self._frames or self._live is None:
            raise RuntimeError("Use record=True and save before resetting or closing")
        output = Path(output)
        if output.exists() and not overwrite:
            raise FileExistsError(output)
        frames, points, forces = zip(*self._frames, strict=True)
        arrays = {key: np.stack([f[key] for f in frames]) for key in frames[0]}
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
        contact.update(self._live.metadata.get("backend_info", {}))
        if self.backend == "fem":
            from .sap import SAP_ITERATIONS, SUBSTEPS

            contact.update(
                substep_s=STEP_S / SUBSTEPS,
                sap_iterations=SAP_ITERATIONS,
                hydroelastic_modulus_pa=DEFAULT_HYDROELASTIC_MODULUS_PA,
            )
        report = {
            "scenario": "online_bench",
            "sensor": preset.name,
            "backend": "genesis-fem-sap"
            if self.backend == "fem"
            else "genesis-mpm-legacy",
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
        return _save_run(output, arrays, report, None, overwrite)
