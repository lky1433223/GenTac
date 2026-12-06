"""Render a deforming contact mesh from a virtual GelSight-style internal camera."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
from numbers import Integral
from pathlib import Path

import numpy as np
from matplotlib.tri import LinearTriInterpolator, Triangulation
from numpy.typing import NDArray
from PIL import Image

Vector3 = tuple[float, float, float]


def _vector3(value: Vector3, name: str) -> Vector3:
    vector = np.asarray(value, dtype=float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain three finite numbers")
    return float(vector[0]), float(vector[1]), float(vector[2])


def _rgb(value: Vector3, name: str) -> Vector3:
    channels = _vector3(value, name)
    if min(channels) < 0:
        raise ValueError(f"{name} must be nonnegative")
    return channels


@dataclass(frozen=True)
class DirectionalLight:
    """Direction toward a light in sensor axes and its linear RGB intensity."""

    direction: Vector3
    rgb: Vector3

    def __post_init__(self) -> None:
        """Validate and normalize the input representation."""
        direction = _vector3(self.direction, "Light direction")
        if not np.any(direction):
            raise ValueError("Light direction must be nonzero")
        object.__setattr__(self, "direction", direction)
        object.__setattr__(self, "rgb", _rgb(self.rgb, "Light RGB"))


_DEFAULT_LIGHTS = (
    DirectionalLight((0.8, 0.0, -0.6), (1.0, 0.0, 0.0)),
    DirectionalLight((-0.4, 0.4 * np.sqrt(3), -0.6), (0.0, 1.0, 0.0)),
    DirectionalLight((-0.4, -0.4 * np.sqrt(3), -0.6), (0.0, 0.0, 1.0)),
)


@dataclass(frozen=True)
class CameraSpec:
    """Prototype optical parameters in sensor coordinates and SI units."""

    width_px: int = 320
    height_px: int = 240
    standoff_m: float = 0.020
    marker_diameter_m: float = 0.0007

    texture_path: Path | None = None
    texture_has_markers: bool = False
    ambient_rgb: Vector3 = (0.18, 0.18, 0.18)
    diffuse_rgb: Vector3 = (0.74, 0.74, 0.74)
    specular_rgb: Vector3 = (0.0, 0.0, 0.0)
    shininess: float = 24.0
    lights: tuple[DirectionalLight, ...] = _DEFAULT_LIGHTS

    def __post_init__(self) -> None:
        """Reject camera settings that cannot produce a valid image."""
        if any(
            isinstance(size, bool) or not isinstance(size, Integral) or size < 1
            for size in (self.width_px, self.height_px)
        ):
            raise ValueError("Tactile camera image size must use positive integers")
        object.__setattr__(self, "width_px", int(self.width_px))
        object.__setattr__(self, "height_px", int(self.height_px))
        lengths = np.asarray((self.standoff_m, self.marker_diameter_m))
        if not np.isfinite(lengths).all() or np.any(lengths <= 0):
            raise ValueError(
                "Tactile camera standoff and marker diameter must be finite and positive"
            )

        if not np.isfinite(self.shininess) or self.shininess <= 0:
            raise ValueError("Shininess must be finite and positive")
        for name in ("ambient_rgb", "diffuse_rgb", "specular_rgb"):
            object.__setattr__(self, name, _rgb(getattr(self, name), name))
        lights = tuple(self.lights)
        if not all(isinstance(light, DirectionalLight) for light in lights):
            raise ValueError("Lights must be DirectionalLight instances")
        object.__setattr__(self, "lights", lights)
        if self.texture_path is not None:
            object.__setattr__(self, "texture_path", Path(self.texture_path).resolve())
        if type(self.texture_has_markers) is not bool or (
            self.texture_has_markers and self.texture_path is None
        ):
            raise ValueError(
                "texture_has_markers requires true or false and a texture if true"
            )

    @classmethod
    def from_json(cls, path: Path) -> "CameraSpec":
        """Read settings from JSON and resolve any texture relative to the config."""
        path = Path(path)
        settings = json.loads(path.read_text(encoding="utf-8"))
        try:
            if not isinstance(settings, dict):
                raise TypeError("Expected a JSON object")
            if settings.get("texture_path") is not None:
                settings["texture_path"] = (
                    path.resolve().parent / settings["texture_path"]
                )
            if "lights" in settings:
                settings["lights"] = tuple(
                    DirectionalLight(**light) for light in settings["lights"]
                )
            camera = cls(**settings)
        except TypeError as error:
            raise ValueError(
                f"Invalid tactile camera configuration: {error}"
            ) from error
        if camera.texture_path is not None:
            with Image.open(camera.texture_path) as image:
                image.verify()
        return camera


def _material_texture(
    camera: CameraSpec, low: NDArray, span: NDArray, marker_xy: NDArray
) -> tuple[NDArray, dict]:
    # Generate the base and paint the actual marker layout into the same albedo.
    # Oversample both image axes so circular ink boundaries can be filtered.
    tex_width = max(512, camera.width_px * 2)
    tex_height = max(512, camera.height_px * 2)
    metadata = {"texture_source": "procedural"}
    if camera.texture_path is None:
        u = np.linspace(0.0, 1.0, tex_width)
        v = np.linspace(0.0, 1.0, tex_height)
        pattern = 0.96 + 0.04 * np.cos(12 * np.pi * v[:, None]) * np.cos(12 * np.pi * u)
        texture = np.repeat(pattern[..., None], 3, axis=-1).astype(np.float32)
    else:
        data = camera.texture_path.read_bytes()
        with Image.open(BytesIO(data)) as image:
            tex_width = max(tex_width, image.width)
            tex_height = max(tex_height, image.height)
            image = image.convert("RGB").resize(
                (tex_width, tex_height), Image.Resampling.BILINEAR
            )
            texture = np.asarray(image, dtype=np.float32) / 255.0
        metadata = {
            "texture_source": "image",
            "texture_sha256": sha256(data).hexdigest(),
        }
    max_index = np.array([tex_width - 1, tex_height - 1])
    pitch = span / max_index
    radius = camera.marker_diameter_m / 2
    texel_edge = np.linalg.norm(pitch) / 2
    extent = (radius + texel_edge) / pitch
    for point in marker_xy:
        center = (point - low) / pitch
        x0, y0 = np.maximum(0, np.floor(center - extent).astype(int))
        x1, y1 = np.minimum(max_index + 1, np.ceil(center + extent).astype(int) + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        x = (np.arange(x0, x1) - center[0]) * pitch[0]
        y = (np.arange(y0, y1) - center[1]) * pitch[1]
        distance = np.hypot(x, y[:, None])
        clear = np.clip((distance - radius + texel_edge) / (2 * texel_edge), 0, 1)
        texture[y0:y1, x0:x1] *= clear[..., None]
    return texture, metadata


def _sample_texture(texture: NDArray, uv: NDArray) -> NDArray:
    height, width, _ = texture.shape
    x, y = (np.clip(uv, 0, 1) * [width - 1, height - 1]).T
    x0, y0 = x.astype(int), y.astype(int)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    dx, dy = (x - x0)[:, None], (y - y0)[:, None]
    top = (1 - dx) * texture[y0, x0] + dx * texture[y0, x1]
    bottom = (1 - dx) * texture[y1, x0] + dx * texture[y1, x1]
    return (1 - dy) * top + dy * bottom


def _unit_vectors(vectors: NDArray) -> NDArray:
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, lengths, out=np.zeros_like(vectors), where=lengths > 0)


def render_tactile(
    rest: NDArray,
    surface: NDArray,
    faces: NDArray,
    markers: NDArray,
    camera: CameraSpec,
    *,
    marker_rest: NDArray | None = None,
) -> tuple[dict[str, NDArray], dict]:
    """Render RGB and aligned geometry, using marker_rest to place ink in the texture."""
    top = np.isclose(rest[:, 2], rest[:, 2].max(), rtol=0, atol=1e-8)
    vertices, triangles = np.unique(faces[top[faces].all(axis=1)], return_inverse=True)
    if not vertices.size:
        raise ValueError("The tactile camera requires a planar rest contact surface")
    triangles = triangles.reshape(-1, 3)
    material_xy = rest[vertices, :2]
    rest_triangles = material_xy[triangles]
    edge_a = rest_triangles[:, 1] - rest_triangles[:, 0]
    edge_b = rest_triangles[:, 2] - rest_triangles[:, 0]
    reversed_winding = (edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0]) < 0
    triangles[reversed_winding] = triangles[reversed_winding, ::-1]
    material_low = material_xy.min(axis=0)
    material_span = np.ptp(material_xy, axis=0)
    if np.any(material_span <= 0):
        raise ValueError("Tactile camera contact surface must span both material axes")
    material_uv = (material_xy - material_low) / material_span
    marker_rest = markers[0] if marker_rest is None else marker_rest
    if marker_rest.shape != markers.shape[1:] or not np.isfinite(marker_rest).all():
        raise ValueError("Rest marker positions must match the marker tracks")
    marker_xy = (
        marker_rest[:0, :2] if camera.texture_has_markers else marker_rest[:, :2]
    )
    texture, texture_metadata = _material_texture(
        camera, material_low, material_span, marker_xy
    )
    width, height = camera.width_px, camera.height_px
    principal = np.array([width / 2, height / 2])
    camera_z = -camera.standoff_m
    focal = (
        0.94
        * (rest[:, 2].max() - camera_z)
        * np.min(np.array([width, height]) / material_span)
    )
    px, py = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    directions = np.asarray([light.direction for light in camera.lights]).reshape(-1, 3)
    directions = _unit_vectors(directions)
    light_rgb = np.asarray([light.rgb for light in camera.lights]).reshape(-1, 3)
    view_vectors = _unit_vectors(
        np.stack(
            (
                (principal[0] - px) / focal,
                (principal[1] - py) / focal,
                -np.ones_like(px),
            ),
            axis=-1,
        )
    )
    rgb_frames, depth_frames, normals_frames = [], [], []
    for frame in surface[:, vertices]:
        z = frame[:, 2] - camera_z
        if np.any(z <= 0):
            raise ValueError("The contact surface crosses the tactile camera plane")
        projected = focal * frame[:, :2] / z[:, None] + principal
        mesh = Triangulation(*projected.T, triangles)
        sample = mesh.get_trifinder()(px, py)
        valid = sample >= 0

        def interpolate(values: NDArray, mesh: Triangulation = mesh) -> NDArray:
            return LinearTriInterpolator(mesh, values)(px, py).filled(np.nan)

        inv_depth = interpolate(1 / z)
        depth = 1 / inv_depth
        face_xyz = frame[triangles]
        normals = np.cross(
            face_xyz[:, 2] - face_xyz[:, 0], face_xyz[:, 1] - face_xyz[:, 0]
        )
        surface_normals = np.zeros_like(frame)
        np.add.at(surface_normals, triangles.ravel(), np.repeat(normals, 3, axis=0))
        smooth = np.stack([interpolate(n / z) for n in surface_normals.T], axis=-1)
        smooth = _unit_vectors(smooth[valid])
        diffuse = np.clip(smooth @ directions.T, 0, 1)
        shading = camera.ambient_rgb + (diffuse @ light_rgb) * camera.diffuse_rgb
        if any(camera.specular_rgb):
            specular = np.zeros_like(diffuse)
            view = view_vectors[valid]
            for index, direction in enumerate(directions):
                halfway = _unit_vectors(view + direction)
                alignment = np.einsum("ij,ij->i", smooth, halfway)
                specular[:, index] = np.where(
                    diffuse[:, index] > 0,
                    np.clip(alignment, 0, 1) ** camera.shininess,
                    0,
                )
            shading += (specular @ light_rgb) * camera.specular_rgb
        uv = (
            np.stack(
                [interpolate(coord / z)[valid] for coord in material_uv.T], axis=-1
            )
            / inv_depth[valid, None]
        )
        shaded = _sample_texture(texture, uv) * shading
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        rgb[valid] = np.rint(np.clip(shaded, 0, 1) * 255).astype(np.uint8)

        normal_image = np.full((height, width, 3), np.nan, dtype=np.float32)
        normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
        normal_image[valid] = normals[sample[valid]]
        rgb_frames.append(rgb)
        depth_frames.append(depth.astype(np.float32))
        normals_frames.append(normal_image)

    marker_uv = focal * markers[..., :2] / (markers[..., 2:] - camera_z) + principal
    depth = np.stack(depth_frames)
    settings = asdict(camera)
    settings["texture_path"] = str(camera.texture_path) if camera.texture_path else None
    return (
        {
            "tactile_rgb": np.stack(rgb_frames),
            "tactile_depth_m": depth,
            "tactile_depth_delta_m": depth - depth[0],
            "tactile_normal": np.stack(normals_frames),
            "tactile_marker_uv_px": marker_uv,
            "tactile_marker_disp_px": marker_uv - marker_uv[0],
        },
        {
            "model": "pinhole, textured Lambertian diffuse and Blinn-Phong specular",
            "image_size_px": [width, height],
            "focal_length_px": float(focal),
            "principal_point_px": principal.tolist(),
            "position_m": [0.0, 0.0, camera_z],
            "axes": {"right": "+X", "down": "+Y", "forward": "+Z"},
            "marker_diameter_m": camera.marker_diameter_m,
            "settings": settings,
            "texture_size_px": [texture.shape[1], texture.shape[0]],
            "texture_bounds_m": [
                material_low.tolist(),
                (material_low + material_span).tolist(),
            ],
            **texture_metadata,
        },
    )
