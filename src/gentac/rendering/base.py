"""Abstract tactile renderer interface, frame container, and backend factory."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from ..io.progress import progress
from .camera import CameraSpec, PreparedOptics
from .imager import distort
from .refraction import project

if TYPE_CHECKING:
    import torch


@dataclass
class TactileFrame:
    """Single rendered tactile frame with aligned optical geometry."""

    rgb: NDArray[np.uint8]
    depth_m: NDArray[np.float32]
    normal: NDArray[np.float32]
    shading_normal: NDArray[np.float32]
    overlap: bool = False


class TactileRenderer(ABC):
    """Abstract base class for tactile optical renderers sharing ``PreparedOptics``."""

    def __init__(self, optics: PreparedOptics) -> None:
        """Bind this renderer to precomputed sensor optics."""
        self.optics = optics

    def validate_frame(self, contact_vertices: NDArray) -> None:
        """Verify the deformed contact surface does not cross camera or emitter planes."""
        cam = self.optics.camera
        z = contact_vertices[:, 2] - self.optics.camera_z
        if np.any(z <= 0):
            raise ValueError("The contact surface crosses the tactile camera plane")
        if self.optics.physical and contact_vertices[:, 2].min() <= (
            0.0
            if cam.plate
            else max(led.position_m[2] for led in cam.leds) + cam.led_radius_m
        ):
            raise ValueError("Surface intersects the LED layer")

    @abstractmethod
    def render_frame(
        self, contact_vertices: NDArray, frame_index: int = 0
    ) -> TactileFrame:
        """Render one frame given the deformed contact-surface vertices."""

    def _project_points(self, points: NDArray) -> NDArray[np.float64]:
        """Project 3D sensor-frame points into normalized camera-side XY slopes."""
        cam = self.optics.camera
        if self.optics.physical:
            return project(
                points,
                self.optics.camera_z,
                cam.interface_z_m,
                cam.ior,
                cam.plate,
            )
        return points[..., :2] / (points[..., 2:] - self.optics.camera_z)

    def project_markers(self, markers: NDArray) -> NDArray[np.float64]:
        """Project 3D marker trajectories into pixel coordinates with distortion and mirroring."""
        cam = self.optics.camera
        marker_xy = self._project_points(markers)
        if self.optics.distortion_grid is not None:
            marker_xy = distort(marker_xy, cam.radial_k1, cam.radial_k2)
        marker_uv = self.optics.focal_px * marker_xy + self.optics.principal_px
        if cam.mirror_y:
            # Pixel centers are at half-integer coordinates.
            marker_uv[..., 1] = self.optics.height_px - marker_uv[..., 1]
        return marker_uv

    def metadata(self, overlap_frames: list[int]) -> dict[str, Any]:
        """Build the recording-compatible camera metadata dictionary."""
        optics = self.optics
        camera = optics.camera
        settings = asdict(camera)
        if not camera.plate or camera.profile != "raster":
            settings.pop("edge_sample_pitch_m", None)
            settings.pop("edge_samples_wh", None)
        if not camera.plate:
            settings.pop("plate", None)
            settings.pop("edge_lights", None)
        if optics.physical:
            for unused in ("ambient_rgb", "specular_rgb", "shininess", "lights"):
                settings.pop(unused, None)
        settings["texture_path"] = (
            str(camera.texture_path) if camera.texture_path else None
        )
        return {
            "model": (
                (
                    "Mitsuba volpath"
                    if camera.profile == "pathtrace"
                    else "refractive raster, direct quadrature"
                )
                + ", side-coupled rectangles, acrylic, silicone and GGX"
                if camera.plate
                else "Mitsuba volpath, dielectric window, scattering medium, disk LEDs and GGX"
                if camera.profile == "pathtrace"
                else "refractive raster, direct cosine LEDs, shadow rays and GGX"
                if optics.physical
                else "pinhole, textured Lambertian diffuse and Blinn-Phong specular"
            ),
            "profile": camera.profile,
            "image_size_px": [optics.width_px, optics.height_px],
            "focal_length_px": float(optics.focal_px),
            "principal_point_px": optics.principal_px.tolist(),
            "position_m": [0.0, 0.0, optics.camera_z],
            "axes": {
                "right": "+X",
                "down": "-Y" if camera.mirror_y else "+Y",
                "forward": "+Z",
            },
            "marker_diameter_m": camera.marker_diameter_m,
            "settings": settings,
            **(
                {
                    "edge_grids_wh": {
                        led.edge: camera.edge_grid(led) for led in camera.edge_lights
                    }
                }
                if camera.plate and camera.profile == "raster"
                else {}
            ),
            "z_buffer_frames": overlap_frames,
            "texture_size_px": [optics.texture.shape[1], optics.texture.shape[0]],
            "texture_bounds_m": [
                optics.material_low.tolist(),
                (optics.material_low + optics.material_span).tolist(),
            ],
            **optics.texture_metadata,
        }

    def render_batch(
        self,
        surface: NDArray,
        markers: NDArray,
        *,
        first_frame: int = 0,
    ) -> tuple[dict[str, NDArray], dict[str, Any]]:
        """Render a sequence of deformed surfaces and aligned marker tracks."""
        optics = self.optics
        if markers.shape != (len(surface), *optics.marker_rest.shape):
            raise ValueError("Rest marker positions must match the marker tracks")
        rgb_frames: list[NDArray[np.uint8]] = []
        depth_frames: list[NDArray[np.float32]] = []
        normals_frames: list[NDArray[np.float32]] = []
        shading_frames: list[NDArray[np.float32]] = []
        overlap_frames: list[int] = []

        frames = surface[:, optics.vertices]
        sequence = (
            progress(
                frames, total=len(frames), desc=f"Optics · {optics.camera.profile}"
            )
            if len(frames) > 1
            else frames
        )
        for index_frame, frame in enumerate(sequence, start=first_frame):
            rendered = self.render_frame(frame, index_frame)
            if rendered.overlap:
                overlap_frames.append(index_frame)
            rgb_frames.append(rendered.rgb)
            depth_frames.append(rendered.depth_m)
            normals_frames.append(rendered.normal)
            shading_frames.append(rendered.shading_normal)

        marker_uv = self.project_markers(markers)
        depth = np.stack(depth_frames)
        return (
            {
                "tactile_rgb": np.stack(rgb_frames),
                "tactile_depth_m": depth,
                "tactile_depth_delta_m": depth - depth[0],
                "tactile_shading_normal": np.stack(shading_frames),
                "tactile_normal": np.stack(normals_frames),
                "tactile_marker_uv_px": marker_uv,
                "tactile_marker_disp_px": marker_uv - marker_uv[0],
            },
            self.metadata(overlap_frames),
        )

    def __call__(
        self,
        surface: NDArray,
        markers: NDArray,
        first_frame: int = 0,
    ) -> tuple[dict[str, NDArray], dict[str, Any]]:
        """Render a batch using the legacy callable signature."""
        return self.render_batch(surface, markers, first_frame=first_frame)


def create_renderer(
    rest: NDArray,
    faces: NDArray,
    marker_rest: NDArray,
    camera: CameraSpec,
    *,
    device: str | torch.device = "cpu",
) -> TactileRenderer:
    """Instantiate the appropriate tactile renderer for ``camera`` and ``device``."""
    optics = PreparedOptics.build(rest, faces, marker_rest, camera)
    is_cpu_str = isinstance(device, str) and device == "cpu"

    if camera.profile == "pathtrace":
        if not is_cpu_str:
            raise ValueError(f"--device {device} requires the raster renderer")
        from .pathtrace import MitsubaPathtraceRenderer

        return MitsubaPathtraceRenderer(optics)

    if camera.profile == "analytic":
        if not is_cpu_str:
            raise ValueError(f"--device {device} requires the raster renderer")
        from .cpu_raster import CpuRasterRenderer

        return CpuRasterRenderer(optics)

    if camera.profile == "raster":
        if is_cpu_str:
            from .cpu_raster import CpuRasterRenderer

            return CpuRasterRenderer(optics)
        if isinstance(device, str) and not (
            device in ("cuda", "mps", "torch", "torch-cpu")
            or device.startswith(("cuda:", "mps:"))
        ):
            raise ValueError(
                f"Unsupported device {device!r}; expected 'cpu', 'cuda', 'cuda:N', 'mps', 'torch', or 'torch-cpu'"
            )
        from .torch_raster import TorchRasterRenderer

        return TorchRasterRenderer(optics, device=device)

    raise ValueError(f"Unknown camera profile {camera.profile!r}")


def prepare_tactile(
    rest: NDArray,
    faces: NDArray,
    marker_rest: NDArray,
    camera: CameraSpec,
    *,
    device: str | torch.device = "cpu",
) -> Callable[[NDArray, NDArray, int], tuple[dict[str, NDArray], dict[str, Any]]]:
    """Cache rest UVs, texture, and camera rays for successive frame batches."""
    renderer = create_renderer(rest, faces, marker_rest, camera, device=device)

    def render(
        surface: NDArray, markers: NDArray, first_frame: int = 0
    ) -> tuple[dict[str, NDArray], dict[str, Any]]:
        return renderer.render_batch(surface, markers, first_frame=first_frame)

    return render


def render_tactile(
    rest: NDArray,
    surface: NDArray,
    faces: NDArray,
    markers: NDArray,
    camera: CameraSpec,
    *,
    marker_rest: NDArray | None = None,
    device: str | torch.device = "cpu",
) -> tuple[dict[str, NDArray], dict[str, Any]]:
    """Render RGB and aligned geometry, using ``marker_rest`` to place ink in the texture."""
    renderer = create_renderer(
        rest,
        faces,
        markers[0] if marker_rest is None else marker_rest,
        camera,
        device=device,
    )
    return renderer.render_batch(surface, markers, first_frame=0)
