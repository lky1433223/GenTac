"""Optical camera specifications, illumination primitives, and precomputed optics state."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from io import BytesIO
from math import ceil
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray
from PIL import Image

from ..sensors.markers import contact_face_mask
from ..sensors.spec import PlateSpec
from .imager import inverse_grid
from .refraction import project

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
        """Return center, inward normal, and horizontal tangent in sensor axes."""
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
    """Optical camera and illumination parameters in sensor coordinates and SI units."""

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
        if self.profile not in ("analytic", "raster", "pathtrace"):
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
                    not isinstance(light, EdgeLight)
                    or light.height_m > self.plate.thickness_m
                    for light in self.edge_lights
                )
                or len({light.edge for light in self.edge_lights})
                != len(self.edge_lights)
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
        base: CameraSpec | None = None,
        plate: PlateSpec | None = None,
    ) -> CameraSpec:
        """Read settings from JSON/YAML and resolve any texture relative to the config."""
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
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    """Build the oversampled linear RGB surface texture with optional marker ink."""
    tex_width = max(512, camera.width_px * 2)
    tex_height = max(512, camera.height_px * 2)
    metadata: dict[str, Any] = {"texture_source": "procedural"}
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


@dataclass(frozen=True)
class PreparedOptics:
    """Precomputed rest-mesh topology, texture, camera geometry, and lens maps."""

    camera: CameraSpec
    camera_z: float
    width_px: int
    height_px: int
    focal_px: float
    principal_px: NDArray[np.float64]
    vertices: NDArray[np.intp]
    triangles: NDArray[np.intp]
    rest_contact: NDArray[np.float64]
    material_low: NDArray[np.float64]
    material_uv: NDArray[np.float64]
    material_span: NDArray[np.float64]
    texture: NDArray[np.float32]
    texture_metadata: dict[str, Any]
    px: NDArray[np.float64]
    py: NDArray[np.float64]
    slopes: NDArray[np.float64]
    distortion_grid: NDArray[np.float64] | None
    marker_rest: NDArray[np.float64]
    marker_radius_px: float
    physical: bool

    @classmethod
    def build(
        cls,
        rest: NDArray,
        faces: NDArray,
        marker_rest: NDArray,
        camera: CameraSpec,
    ) -> PreparedOptics:
        """Build cached rest UVs, linear texture, and camera rays once per sensor."""
        vertices, triangles = np.unique(
            faces[contact_face_mask(rest, faces)], return_inverse=True
        )
        if not vertices.size:
            raise ValueError("The tactile camera requires an upper contact surface")
        triangles = triangles.reshape(-1, 3)
        rest_contact = np.asarray(rest[vertices], dtype=np.float64)
        material_xy = rest_contact[:, :2]
        # Normalize resting surface winding so all outward normals agree.
        rest_triangles = material_xy[triangles]
        edge_a = rest_triangles[:, 1] - rest_triangles[:, 0]
        edge_b = rest_triangles[:, 2] - rest_triangles[:, 0]
        reversed_winding = (
            edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0]
        ) < 0
        triangles[reversed_winding] = triangles[reversed_winding, ::-1]
        material_low = material_xy.min(axis=0)
        material_span = np.ptp(material_xy, axis=0)
        if np.any(material_span <= 0):
            raise ValueError(
                "Tactile camera contact surface must span both material axes"
            )
        if camera.plate:
            if not np.allclose(material_low, -material_span / 2, atol=1e-7):
                raise ValueError(
                    "The plate footprint must be centered on the sensor axis"
                )
            for edge_light in camera.edge_lights:
                edge_light.frame(material_span, camera.plate.thickness_m)
        material_uv = (material_xy - material_low) / material_span
        marker_rest_arr = np.asarray(marker_rest, dtype=np.float64)
        if (
            marker_rest_arr.ndim != 2
            or marker_rest_arr.shape[1] != 3
            or not np.isfinite(marker_rest_arr).all()
        ):
            raise ValueError("Rest marker positions must match the marker tracks")
        marker_xy = (
            marker_rest_arr[:0, :2]
            if camera.texture_has_markers or not camera.draw_markers
            else marker_rest_arr[:, :2]
        )
        texture, texture_metadata = _material_texture(
            camera, material_low, material_span, marker_xy
        )
        width, height = camera.width_px, camera.height_px
        principal = np.array([width / 2, height / 2], dtype=np.float64)
        camera_z = -camera.standoff_m
        focal = float(
            camera.focal_length_px
            or (
                0.94
                * (rest_contact[:, 2].min() - camera_z)
                * np.min(np.array([width, height]) / material_span)
            )
        )
        px, py = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
        physical = camera.profile in ("raster", "pathtrace")

        if physical and camera.focal_length_px is None:
            extent = np.abs(
                project(
                    rest_contact,
                    camera_z,
                    camera.interface_z_m,
                    camera.ior,
                    camera.plate,
                )
            ).max(axis=0)
            focal = float(0.94 * np.min(principal / extent))

        slopes = (np.stack((px, py), axis=-1) - principal) / focal
        distortion_grid = (
            inverse_grid(slopes, focal, camera.radial_k1, camera.radial_k2)
            if physical and (camera.radial_k1 or camera.radial_k2)
            else None
        )
        mean_depth = float(rest_contact[:, 2].mean() - camera_z)
        marker_radius_px = float(
            0.5 * camera.marker_diameter_m * focal / max(mean_depth, 1e-9)
        )
        return cls(
            camera=camera,
            camera_z=camera_z,
            width_px=width,
            height_px=height,
            focal_px=focal,
            principal_px=principal,
            vertices=vertices,
            triangles=triangles,
            rest_contact=rest_contact,
            material_low=material_low,
            material_uv=material_uv,
            material_span=material_span,
            texture=texture,
            texture_metadata=texture_metadata,
            px=px,
            py=py,
            slopes=slopes,
            distortion_grid=distortion_grid,
            marker_rest=marker_rest_arr,
            marker_radius_px=marker_radius_px,
            physical=physical,
        )
