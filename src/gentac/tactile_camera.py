"""Render a deforming contact mesh from a virtual GelSight-style internal camera."""

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from io import BytesIO
from math import ceil
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import yaml
from numpy.typing import NDArray
from PIL import Image

from .imager import distort, inverse_grid, readout, resample
from .markers import contact_face_mask
from .photometry import PROFILES, REVISION, background, optical_delta
from .progress import progress
from .raster import rasterize
from .refraction import project, rays
from .sensor import PlateSpec
from .transport import direct_light, trace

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


@dataclass(frozen=True)
class Led:
    """Near-field emitter with RGB irradiance specified on axis at 10 mm."""

    position_m: Vector3
    axis: Vector3
    rgb: Vector3
    order: float = 1.0

    def __post_init__(self) -> None:
        """Check sensor-frame placement and normalize the emission axis."""
        axis = np.asarray(_vector3(self.axis, "LED axis"))
        if not np.any(axis) or not np.isfinite(self.order) or self.order < 0:
            raise ValueError(
                "LEDs require a nonzero axis and nonnegative emission order"
            )
        object.__setattr__(
            self, "position_m", _vector3(self.position_m, "LED position")
        )
        object.__setattr__(self, "axis", tuple(axis / np.linalg.norm(axis)))
        object.__setattr__(self, "rgb", _rgb(self.rgb, "LED RGB"))


@dataclass(frozen=True)
class EdgeLight:
    """Centered rectangular output face optically coupled to one plate edge."""

    edge: str
    width_m: float
    height_m: float
    rgb: Vector3

    def __post_init__(self) -> None:
        """Validate the aperture and its integrated relative RGB power."""
        if (
            self.edge not in ("+x", "-x", "+y", "-y")
            or not np.isfinite((self.width_m, self.height_m)).all()
            or min(self.width_m, self.height_m) <= 0
        ):
            raise ValueError(
                "Expected a signed plate edge and positive aperture dimensions"
            )
        object.__setattr__(self, "rgb", _rgb(self.rgb, "Edge RGB"))

    def frame(
        self, span: NDArray, thickness: float
    ) -> tuple[NDArray, NDArray, NDArray]:
        """Return center, inward normal and horizontal tangent in sensor axes."""
        axis = int(self.edge[1] == "y")
        if self.width_m > span[1 - axis] + 1e-8 or self.height_m > thickness:
            raise ValueError("Emitter must fit its plate edge")
        normal = np.eye(3)[axis] * (-1 if self.edge[0] == "+" else 1)
        center = -normal * span[axis] / 2
        center[2] = -thickness / 2
        return center, normal, np.cross([0.0, 0.0, 1.0], normal)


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
    draw_markers: bool = True
    texture_srgb: bool = False
    ambient_rgb: Vector3 = (0.18, 0.18, 0.18)
    diffuse_rgb: Vector3 = (0.74, 0.74, 0.74)
    specular_rgb: Vector3 = (0.0, 0.0, 0.0)
    shininess: float = 24.0
    lights: tuple[DirectionalLight, ...] = _DEFAULT_LIGHTS
    leds: tuple[Led, ...] = ()
    plate: PlateSpec | None = None
    edge_lights: tuple[EdgeLight, ...] = ()
    edge_sample_pitch_m: float = 0.001
    edge_samples_wh: tuple[int, int] | None = None
    mirror_y: bool = False
    profile: str = "analytic"
    marker_reflectance: float = 0.0
    blur_sigma_px: float = 0.0
    interface_z_m: float = 0.0
    ior: float = 1.41
    absorption_m_inv: float = 0.0
    scattering_m_inv: float = 0.0
    roughness: float = 0.5
    gloss: float = 0.04
    exposure: float = 1.0
    gamma: float = 2.2
    led_radius_m: float = 0.0005
    spp: int = 8
    max_depth: int = 8
    seed: int = 42
    focal_length_px: float | None = None
    radial_k1: float = 0.0
    radial_k2: float = 0.0
    white_balance: Vector3 = (1.0, 1.0, 1.0)
    full_well_e: float = 0.0
    read_noise_e: float = 0.0
    aperture_radius_m: float = 0.0
    focus_distance_m: float | None = None

    def __post_init__(self) -> None:
        """Reject camera settings that cannot produce a valid image."""
        if not isinstance(self.mirror_y, bool):
            raise TypeError("mirror_y must be a boolean")
        pitch = self.edge_sample_pitch_m
        if (
            isinstance(pitch, bool)
            or not isinstance(pitch, Real)
            or not np.isfinite(pitch)
            or pitch <= 0
        ):
            raise ValueError("edge_sample_pitch_m must be finite and positive")
        counts = self.edge_samples_wh
        if counts is not None:
            if (
                not isinstance(counts, (list, tuple))
                or len(counts) != 2
                or any(
                    isinstance(n, bool) or not isinstance(n, Integral) or n < 1
                    for n in counts
                )
            ):
                raise ValueError("edge_samples_wh requires two positive integers")
            object.__setattr__(self, "edge_samples_wh", tuple(map(int, counts)))
        if any(
            isinstance(size, bool) or not isinstance(size, Integral) or size < 1
            for size in (self.width_px, self.height_px)
        ):
            raise ValueError("Tactile camera image size must use positive integers")
        object.__setattr__(self, "width_px", int(self.width_px))
        object.__setattr__(self, "height_px", int(self.height_px))
        if self.profile not in ("analytic", "raster", "pathtrace", *PROFILES):
            raise ValueError(f"Unknown camera profile {self.profile!r}")
        if self.focal_length_px is not None and (
            not np.isfinite(self.focal_length_px) or self.focal_length_px <= 0
        ):
            raise ValueError("Invalid focal length")
        object.__setattr__(
            self, "white_balance", _rgb(self.white_balance, "White balance")
        )
        if self.aperture_radius_m and (
            self.profile != "pathtrace"
            or not self.focus_distance_m
            or not np.isfinite(self.focus_distance_m)
            or self.focus_distance_m <= 0
        ):
            raise ValueError(
                "A finite aperture requires pathtrace and positive focus_distance_m"
            )
        if self.plate is not None:
            if not isinstance(self.plate, PlateSpec) or self.profile not in (
                "raster",
                "pathtrace",
            ):
                raise ValueError("A plate requires physical optics")
            if self.profile == "pathtrace" and self.max_depth < 5:
                raise ValueError(
                    "Side-lit plate requires max_depth >= 5 for the direct coating path"
                )
            object.__setattr__(self, "interface_z_m", -self.plate.thickness_m)
            if (
                not self.edge_lights
                or self.leds
                or any(
                    not isinstance(l, EdgeLight) or l.height_m > self.plate.thickness_m
                    for l in self.edge_lights
                )
                or len({l.edge for l in self.edge_lights}) != len(self.edge_lights)
            ):
                raise ValueError(
                    "Use one fitted rectangular emitter per illuminated plate edge"
                )
            object.__setattr__(self, "edge_lights", tuple(self.edge_lights))
        elif self.edge_lights:
            raise ValueError("Edge lights require a support plate")
        if self.profile in ("raster", "pathtrace"):
            args = (
                self.ior,
                self.roughness,
                self.gloss,
                self.exposure,
                self.gamma,
                self.led_radius_m,
                self.absorption_m_inv,
                self.scattering_m_inv,
                self.interface_z_m,
                self.radial_k1,
                self.radial_k2,
                self.full_well_e,
                self.read_noise_e,
                self.aperture_radius_m,
            )
            if (
                not np.isfinite(args).all()
                or self.ior < 1
                or min(self.full_well_e, self.read_noise_e, self.aperture_radius_m) < 0
                or (self.read_noise_e and not self.full_well_e)
                or not 0 < self.roughness <= 1
                or not 0 <= self.gloss <= 1
                or min(self.absorption_m_inv, self.scattering_m_inv) < 0
                or min(self.exposure, self.gamma, self.led_radius_m) <= 0
                or not -self.standoff_m < self.interface_z_m
                or max(self.diffuse_rgb) > 1
            ):
                raise ValueError(
                    "Invalid physical optics or interface outside camera frustum"
                )
            if self.lights or not (self.leds or self.edge_lights):
                raise ValueError(
                    "Physical rendering requires LEDs without directional lights"
                )
            if any(
                led.position_m[2] - self.led_radius_m <= self.interface_z_m
                or led.order != 1
                for led in self.leds
            ):
                raise ValueError("Use cosine LEDs entirely inside the medium")
            if (
                any(type(n) is not int for n in (self.spp, self.max_depth, self.seed))
                or self.spp < 1
                or self.max_depth < 3
                or not 0 <= self.seed < 2**32
            ):
                raise ValueError("Invalid sample count, path depth or seed")
        if (
            not 0 <= self.marker_reflectance <= 1
            or not np.isfinite(self.blur_sigma_px)
            or self.blur_sigma_px < 0
        ):
            raise ValueError("Invalid marker reflectance or optical blur")
        lengths = np.asarray((self.standoff_m, self.marker_diameter_m))
        if not np.isfinite(lengths).all() or np.any(lengths <= 0):
            raise ValueError(
                "Tactile camera standoff and marker diameter must be finite and positive"
            )

        if not np.isfinite(self.shininess) or self.shininess <= 0:
            raise ValueError("Shininess must be finite and positive")
        for name in ("ambient_rgb", "diffuse_rgb", "specular_rgb"):
            object.__setattr__(self, name, _rgb(getattr(self, name), name))
        if not all(isinstance(led, Led) for led in self.leds):
            raise ValueError("Invalid near-field LED")
        if self.leds and self.profile in PROFILES:
            raise ValueError("Calibrated profiles cannot have explicit LEDs")
        object.__setattr__(self, "leds", tuple(self.leds))
        lights = tuple(self.lights)
        if not all(isinstance(light, DirectionalLight) for light in lights):
            raise ValueError("Lights must be DirectionalLight instances")
        object.__setattr__(self, "lights", lights)
        if self.texture_path is not None:
            object.__setattr__(self, "texture_path", Path(self.texture_path).resolve())
        if type(self.draw_markers) is not bool or type(self.texture_srgb) is not bool:
            raise ValueError("draw_markers and texture_srgb require boolean values")
        if type(self.texture_has_markers) is not bool or (
            self.texture_has_markers and self.texture_path is None
        ):
            raise ValueError(
                "texture_has_markers requires true or false and a texture if true"
            )

    def edge_grid(self, light: EdgeLight) -> tuple[int, int]:
        """Return midpoint counts across the width and height of one emitter."""
        if self.edge_samples_wh is not None:
            return self.edge_samples_wh
        pitch = self.edge_sample_pitch_m
        return max(1, ceil(light.width_m / pitch)), max(1, ceil(light.height_m / pitch))

    @classmethod
    def from_json(
        cls,
        path: Path,
        *,
        base: "CameraSpec | None" = None,
        plate: PlateSpec | None = None,
    ) -> "CameraSpec":
        """Read settings from JSON and resolve any texture relative to the config."""
        # 从传感器光学配置文件读取灯光、相机和材质参数，构造成 CameraSpec。
        path = Path(path)
        text = path.read_text(encoding="utf-8")
        try:
            settings = (
                yaml.safe_load(text)
                if path.suffix.lower() in (".yaml", ".yml")
                else json.loads(text)
            )
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid optics file {path}: {exc}") from exc
        try:
            if not isinstance(settings, dict):
                raise TypeError("Expected a JSON object")
            if plate is not None:
                settings["plate"] = plate
            elif "plate" in settings:
                raise ValueError(
                    "Set plate geometry on the sensor, not in an optical override"
                )
            if "edge_lights" in settings:
                settings["edge_lights"] = tuple(
                    EdgeLight(**item) for item in settings["edge_lights"]
                )
                settings.setdefault("leds", [])
            if (
                base
                and base.plate
                and "interface_z_m" in settings
                and settings["interface_z_m"] != -base.plate.thickness_m
            ):
                raise ValueError("The acrylic thickness determines the air interface")
            if settings.get("texture_path") is not None:
                settings["texture_path"] = (
                    path.resolve().parent / settings["texture_path"]
                )
            if {
                "lights",
                "ambient_rgb",
                "specular_rgb",
                "shininess",
            } & settings.keys() and settings.setdefault(
                "profile", "analytic"
            ) != "analytic":
                raise ValueError(
                    "Directional/ambient/Phong settings require analytic optics"
                )
            if settings.get("profile") in PROFILES:
                if {"leds", "diffuse_rgb"} & settings.keys():
                    raise ValueError(
                        "Calibrated optics cannot take lighting parameters"
                    )
                settings["leds"] = []
                settings.update(plate=None, edge_lights=(), mirror_y=False)
            if settings.get("profile") == "analytic":
                settings.update(plate=None, edge_lights=(), mirror_y=False)
            if "lights" in settings:
                settings.setdefault("leds", [])
            if "leds" in settings:
                settings["leds"] = tuple(Led(**item) for item in settings["leds"])
                settings.setdefault("lights", [])
            if "lights" in settings:
                settings["lights"] = tuple(
                    DirectionalLight(**light) for light in settings["lights"]
                )
            camera = replace(base, **settings) if base is not None else cls(**settings)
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
        texture = np.ones((tex_height, tex_width, 3), dtype=np.float32)
    else:
        data = camera.texture_path.read_bytes()
        with Image.open(BytesIO(data)) as image:
            tex_width = max(tex_width, image.width)
            tex_height = max(tex_height, image.height)
            if image.has_transparency_data:
                rgba = image.convert("RGBA")
                image = Image.alpha_composite(
                    Image.new("RGBA", rgba.size, "white"), rgba
                )
            image = image.convert("RGB").resize(
                (tex_width, tex_height), Image.Resampling.BILINEAR
            )
            texture = np.asarray(image, dtype=np.float32) / 255.0
            if camera.texture_srgb:
                texture = np.where(
                    texture <= 0.04045,
                    texture / 12.92,
                    ((texture + 0.055) / 1.055) ** 2.4,
                )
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
        texture[y0:y1, x0:x1] *= (
            camera.marker_reflectance
            + (1 - camera.marker_reflectance) * clear[..., None]
        )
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


# 将投影后的三角面栅格化到像素网格，记录像素命中的表面三角面并提供插值函数。
def _project_surface(
    projected: NDArray, triangles: NDArray, z: NDArray, px: NDArray, py: NDArray
) -> tuple[NDArray, Callable[[NDArray], NDArray], bool]:
    """Use the fast planar interpolator unless the projection folds over itself."""
    from matplotlib.tri import LinearTriInterpolator, Triangulation

    corners = projected[triangles]
    u, v = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    if np.all(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0] > 1e-12):
        try:
            mesh = Triangulation(*projected.T, triangles.copy())
            sample = mesh.get_trifinder()(px, py)
        except RuntimeError:
            pass
        else:

            def interpolate(values: NDArray) -> NDArray:
                return LinearTriInterpolator(mesh, values)(px, py).filled(np.nan)

            return sample, interpolate, False

    height, width = px.shape
    sample, weights = rasterize(projected, triangles, 1 / z, width, height)
    valid = sample >= 0
    indices = triangles[sample[valid]]
    barycentric = weights[valid]

    def visible(values: NDArray) -> NDArray:
        output = np.full(px.shape, np.nan)
        output[valid] = np.einsum("ij,ij->i", barycentric, values[indices])
        return output

    return sample, visible, True


def _refracted_samples(
    frame, triangles, face_ids, normals, surface_normals, material_uv, start, ray
):
    # Use the refracted ray and the selected triangle plane for the
    # actual shading point. Camera-side Z alone is not optical range.
    ids = triangles[face_ids]
    face = normals[face_ids]
    denom = np.einsum("ij,ij->i", ray, face)
    distance = np.einsum("ij,ij->i", frame[ids[:, 0]] - start, face) / denom
    if not np.isfinite(distance).all() or np.any(distance <= 0):
        raise ValueError("Degenerate refracted ray intersection")
    xyz = start + distance[:, None] * ray
    local = frame[ids]
    weights = np.empty_like(xyz)
    for corner in range(3):
        cross = np.cross(
            local[:, (corner + 2) % 3] - xyz, local[:, (corner + 1) % 3] - xyz
        )
        weights[:, corner] = np.einsum("ij,ij->i", cross, face)
    weights = np.maximum(weights, 0)
    weights /= weights.sum(axis=1, keepdims=True)
    uv = np.einsum("ij,ijk->ik", weights, material_uv[ids])
    vertex_n = _unit_vectors(surface_normals)
    smooth = _unit_vectors(np.einsum("ij,ijk->ik", weights, vertex_n[ids]))
    return xyz, distance, uv, vertex_n, smooth


def render_tactile(
    rest: NDArray,
    surface: NDArray,
    faces: NDArray,
    markers: NDArray,
    camera: CameraSpec,
    *,
    marker_rest: NDArray | None = None,
    device: str = "cpu",
) -> tuple[dict[str, NDArray], dict]:
    """Render RGB and aligned geometry, using marker_rest to place ink in the texture."""
    renderer = prepare_tactile(
        rest,
        faces,
        markers[0] if marker_rest is None else marker_rest,
        camera,
        device=device,
    )
    return renderer(surface, markers, 0)


def prepare_tactile(
    rest: NDArray,
    faces: NDArray,
    marker_rest: NDArray,
    camera: CameraSpec,
    *,
    device: str = "cpu",
) -> Callable[[NDArray, NDArray, int], tuple[dict[str, NDArray], dict]]:
    """Cache rest UVs, texture and camera rays for successive frame batches."""
    # 从静止网格筛出凝胶上表面，并提取唯一顶点、重建连续编号的三角面索引供渲染使用。
    vertices, triangles = np.unique(
        faces[contact_face_mask(rest, faces)], return_inverse=True
    )
    if not vertices.size:
        raise ValueError("The tactile camera requires an upper contact surface")
    triangles = triangles.reshape(-1, 3)
    material_xy = rest[vertices, :2]
    # 统一静止表面三角形的绕序，保证后续计算的表面法线方向一致。
    rest_triangles = material_xy[triangles]
    edge_a = rest_triangles[:, 1] - rest_triangles[:, 0]
    edge_b = rest_triangles[:, 2] - rest_triangles[:, 0]
    reversed_winding = (edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0]) < 0
    triangles[reversed_winding] = triangles[reversed_winding, ::-1]
    material_low = material_xy.min(axis=0)
    material_span = np.ptp(material_xy, axis=0)
    if np.any(material_span <= 0):
        raise ValueError("Tactile camera contact surface must span both material axes")
    if camera.plate:
        if not np.allclose(material_low, -material_span / 2, atol=1e-7):
            raise ValueError("The plate footprint must be centered on the sensor axis")
        for edge_light in camera.edge_lights:
            edge_light.frame(material_span, camera.plate.thickness_m)
    # 将传感器材料坐标范围归一化到 [0, 1]，建立表面顶点到纹理的 UV 映射。
    material_uv = (material_xy - material_low) / material_span
    if (
        marker_rest.ndim != 2
        or marker_rest.shape[1] != 3
        or not np.isfinite(marker_rest).all()
    ):
        raise ValueError("Rest marker positions must match the marker tracks")
    marker_xy = (
        marker_rest[:0, :2]
        if camera.texture_has_markers or not camera.draw_markers
        else marker_rest[:, :2]
    )
    # TODO：后续将纹理准备独立封装，避免与相机和投影准备流程混在一起。
    texture, texture_metadata = _material_texture(
        camera, material_low, material_span, marker_xy
    )
    width, height = camera.width_px, camera.height_px
    principal = np.array([width / 2, height / 2])
    camera_z = -camera.standoff_m
    focal = camera.focal_length_px or (
        0.94
        * (rest[vertices, 2].min() - camera_z)
        * np.min(np.array([width, height]) / material_span)
    )
    px, py = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    # 根据传入的传感器相机配置判断是否启用物理光栅或光追成像。
    physical = camera.profile in ("raster", "pathtrace")

    def project_xy(points):
        if physical:
            return project(
                points, camera_z, camera.interface_z_m, camera.ior, camera.plate
            )
        return points[..., :2] / (points[..., 2:] - camera_z)

    grid = None
    if physical:
        if camera.focal_length_px is None:
            extent = np.abs(project_xy(rest[vertices])).max(axis=0)
            focal = float(0.94 * np.min(principal / extent))
        slopes = (np.stack((px, py), axis=-1) - principal) / focal
        if camera.radial_k1 or camera.radial_k2:
            grid = inverse_grid(slopes, focal, camera.radial_k1, camera.radial_k2)
        if device != "cuda":
            # 按相机射线、界面位置和折射率预计算进入凝胶后的射线方向及透射率。
            origins, refracted, power = rays(
                slopes, camera_z, camera.interface_z_m, camera.ior, camera.plate
            )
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
    flat = (
        None
        if camera.profile not in PROFILES
        else background(camera.profile, width, height)
    )
    pixels = np.stack((px / width, py / height), axis=-1)

    gpu = None
    if device == "cuda":
        if camera.profile != "raster":
            raise ValueError("--device cuda requires the raster renderer")
        from .torch_raster import TorchRaster

        gpu = TorchRaster(
            camera, material_span, triangles, material_uv, texture, slopes, grid, focal
        )
    elif device != "cpu":
        raise ValueError("Expected cpu or cuda")

    def render(
        surface: NDArray, markers: NDArray, first_frame: int
    ) -> tuple[dict[str, NDArray], dict]:
        if markers.shape != (len(surface), *marker_rest.shape):
            raise ValueError("Rest marker positions must match the marker tracks")
        rgb_frames, depth_frames, normals_frames = [], [], []
        shading_frames = []
        overlap_frames = []
        frames = surface[:, vertices]
        sequence = (
            progress(frames, total=len(frames), desc=f"Optics · {camera.profile}")
            if len(frames) > 1
            else frames
        )
        for index_frame, frame in enumerate(sequence, start=first_frame):
            # 检查凝胶表面是否穿过相机平面，或与 LED 层发生几何冲突。
            z = frame[:, 2] - camera_z
            if np.any(z <= 0):
                raise ValueError("The contact surface crosses the tactile camera plane")
            if physical and frame[:, 2].min() <= (
                0.0
                if camera.plate
                else max(led.position_m[2] for led in camera.leds) + camera.led_radius_m
            ):
                raise ValueError("Surface intersects the LED layer")
            # 有 GPU 渲染器时，将当前帧交给 TorchRaster 处理并跳过 CPU 成像路径。
            if gpu is not None:
                rgb, depth, normal, smooth, overlap = gpu(frame, index_frame)
                if overlap:
                    overlap_frames.append(index_frame)
                rgb_frames.append(rgb)
                depth_frames.append(depth)
                normals_frames.append(normal)
                shading_frames.append(smooth)
                continue
            projected = focal * project_xy(frame) + principal
            # 建立图像像素与当前帧表面三角面的对应关系，供后续深度和光学采样使用。
            sample, interpolate, overlap = _project_surface(
                projected, triangles, z, px, py
            )
            if overlap:
                overlap_frames.append(index_frame)
            valid = sample >= 0
            inv_depth = interpolate(1 / z)
            depth = 1 / inv_depth
            face_xyz = frame[triangles]
            normals = np.cross(
                face_xyz[:, 2] - face_xyz[:, 0], face_xyz[:, 1] - face_xyz[:, 0]
            )
            surface_normals = np.zeros_like(frame)
            np.add.at(surface_normals, triangles.ravel(), np.repeat(normals, 3, axis=0))
            if physical:
                # 只取命中凝胶表面的像素对应的折射射线。
                ray = refracted[valid]
                # 求折射射线与命中三角面的交点，并插值纹理坐标和法线。
                xyz, distance, uv, vertex_n, smooth = _refracted_samples(
                    frame,
                    triangles,
                    sample[valid],
                    normals,
                    surface_normals,
                    material_uv,
                    origins[valid],
                    ray,
                )
                depth[valid] = xyz[:, 2] - camera_z
                if camera.profile == "raster":
                    # 计算各光源对表面采样点的照明，再按 UV 采样纹理颜色并合成像素颜色。
                    shading = direct_light(
                        camera,
                        frame,
                        triangles,
                        xyz,
                        smooth,
                        -ray,
                        distance,
                        power[valid],
                        material_span,
                    )
                    shaded = _sample_texture(texture, uv) * shading
                else:
                    shaded = trace(
                        camera,
                        frame,
                        triangles,
                        vertex_n,
                        material_uv,
                        texture,
                        focal,
                        material_span,
                    )[valid]
                shaded = shaded * camera.exposure
            # 非物理成像模式：按表面法线和预设光照/平场响应生成简化图像。
            else:
                smooth = np.stack(
                    [interpolate(n / z) for n in surface_normals.T], axis=-1
                )
                smooth = _unit_vectors(smooth[valid])
                if flat is not None:
                    change = optical_delta(camera.profile, pixels[valid], smooth)
                    shading = (flat[valid] + change) / 255.0
                else:
                    diffuse = np.clip(smooth @ directions.T, 0, 1)
                    shading = (
                        camera.ambient_rgb + (diffuse @ light_rgb) * camera.diffuse_rgb
                    )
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
                    if camera.leds:
                        view = view_vectors[valid]
                        # Back-project the visible point using axial depth rather than
                        # range along the ray. Lights stay in the sensor frame.
                        xyz = view * (depth[valid] / view[:, 2])[:, None]
                        xyz[:, 2] += camera_z
                        for led in camera.leds:
                            ray = np.asarray(led.position_m) - xyz
                            range2 = np.einsum("ij,ij->i", ray, ray)
                            light = _unit_vectors(ray)
                            cosine = -(light @ led.axis)
                            flux = np.where(
                                cosine > 0, np.maximum(cosine, 0) ** led.order, 0
                            )
                            flux *= 0.01**2 / np.maximum(range2, 1e-12)
                            incident = np.maximum(
                                0, np.einsum("ij,ij->i", smooth, light)
                            )
                            half = _unit_vectors(view + light)
                            highlight = (
                                np.maximum(0, np.einsum("ij,ij->i", smooth, half))
                                ** camera.shininess
                            )
                            brdf = (
                                camera.diffuse_rgb
                                + highlight[:, None] * camera.specular_rgb
                            )
                            shading += (flux * incident)[:, None] * led.rgb * brdf
                uv = (
                    np.stack(
                        [interpolate(coord / z)[valid] for coord in material_uv.T],
                        axis=-1,
                    )
                    / inv_depth[valid, None]
                )
                shaded = _sample_texture(texture, uv) * shading
            # 对当前帧着色结果做图像后处理，并收集 RGB、深度和法线输出。
            # Blur after material modulation, in camera space. Keep invalid depth
            # pixels black and do not introduce stationary dots in the flat field.
            signal = np.zeros((height, width, 3), dtype=np.float32)
            signal[valid] = shaded
            if camera.blur_sigma_px:
                from scipy.ndimage import gaussian_filter

                signal = gaussian_filter(
                    signal, (camera.blur_sigma_px, camera.blur_sigma_px, 0)
                )
                signal[~valid] = 0
            normal_image = np.full((height, width, 3), np.nan, dtype=np.float32)
            normal_image[valid] = _unit_vectors(normals)[sample[valid]]
            smooth_image = np.full_like(normal_image, np.nan)
            smooth_image[valid] = smooth
            if grid is not None:
                signal = resample(signal, grid, linear=True)
                depth = resample(depth, grid)
                normal_image = resample(normal_image, grid)
                smooth_image = resample(smooth_image, grid)
                valid = np.isfinite(depth)
            if physical:
                signal = readout(signal, valid, camera, index_frame)
            if camera.mirror_y:
                # Unfold a single planar reflection into a virtual camera. Only
                # image indexing changes; normal components stay in sensor axes.
                signal, depth = signal[::-1], depth[::-1]
                normal_image, smooth_image = normal_image[::-1], smooth_image[::-1]
            rgb_frames.append(np.rint(np.clip(signal, 0, 1) * 255).astype(np.uint8))
            depth_frames.append(depth.astype(np.float32))
            normals_frames.append(normal_image)
            shading_frames.append(smooth_image)

        marker_xy = gpu.project(markers) if gpu is not None else project_xy(markers)
        if grid is not None:
            marker_xy = distort(marker_xy, camera.radial_k1, camera.radial_k2)
        marker_uv = focal * marker_xy + principal
        if camera.mirror_y:
            # Pixel centers are at half-integer coordinates.
            marker_uv[..., 1] = height - marker_uv[..., 1]
        depth = np.stack(depth_frames)
        settings = asdict(camera)
        if not camera.plate or camera.profile != "raster":
            settings.pop("edge_sample_pitch_m")
            settings.pop("edge_samples_wh")
        if not camera.plate:
            settings.pop("plate")
            settings.pop("edge_lights")
        if physical:
            for unused in ("ambient_rgb", "specular_rgb", "shininess", "lights"):
                settings.pop(unused)
        if flat is not None:
            for unused in (
                "ambient_rgb",
                "diffuse_rgb",
                "specular_rgb",
                "shininess",
                "lights",
                "leds",
            ):
                settings.pop(unused)
        settings["texture_path"] = (
            str(camera.texture_path) if camera.texture_path else None
        )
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
            {
                "model": (
                    "Mitsuba volpath"
                    if camera.profile == "pathtrace"
                    else "refractive raster, direct quadrature"
                )
                + ", side-coupled rectangles, acrylic, silicone and GGX"
                if camera.plate
                else "Mitsuba volpath, dielectric window, scattering medium, disk LEDs and GGX"
                if camera.profile == "pathtrace"
                else "refractive raster, direct cosine LEDs, shadow rays and GGX"
                if physical
                else "pinhole, textured Lambertian diffuse and Blinn-Phong specular"
                if flat is None
                else f"pinhole, {camera.profile} flat field and position-dependent normal response",
                "profile": camera.profile,
                "calibration_revision": REVISION if flat is not None else None,
                "image_size_px": [width, height],
                "focal_length_px": float(focal),
                "principal_point_px": principal.tolist(),
                "position_m": [0.0, 0.0, camera_z],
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
                            led.edge: camera.edge_grid(led)
                            for led in camera.edge_lights
                        }
                    }
                    if camera.plate and camera.profile == "raster"
                    else {}
                ),
                "z_buffer_frames": overlap_frames,
                "texture_size_px": [texture.shape[1], texture.shape[0]],
                "texture_bounds_m": [
                    material_low.tolist(),
                    (material_low + material_span).tolist(),
                ],
                **texture_metadata,
            },
        )

    return render
