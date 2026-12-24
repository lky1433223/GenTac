"""Base tactile sensor class, built-in sensor presets, and sensor registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import ClassVar, TypeVar

from ..tactile_camera import CameraSpec
from .spec import (
    MINI_GEL,
    MINI_HOUSING,
    MINI_MARKERS,
    GelSpec,
    HousingSpec,
    MarkerGrid,
    PlateSpec,
)

_OPTICS = Path(__file__).resolve().parents[1] / "optics"

_SOURCE = (
    "https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/"
    "third_party/TacEx/source/tacex_assets/tacex_assets/sensors/"
)

RENDERERS: tuple[str, ...] = ("raster", "pathtrace")

T = TypeVar("T", bound="TactileSensor")


@dataclass(frozen=True)
class SensorSpec:
    """Nominal sensor in a local frame with local X and Y along the sensing area."""

    name: str
    gel: GelSpec
    housing: HousingSpec
    markers: MarkerGrid
    camera: CameraSpec
    reference: str | None = None
    bench_refine_levels: int = 2
    bench_particle_spacing_m: float | None = None
    bench_grid_spacing_m: float | None = None
    model_notes: str = ""

    def __post_init__(self) -> None:
        """Keep the mechanical stack and both physical renderers in agreement."""
        if (
            self.camera.profile in RENDERERS
            and self.camera.plate != self.housing.plate
        ):
            raise ValueError("Sensor housing and optics must share the support plate")

    @property
    def plate(self) -> PlateSpec | None:
        """Rigid plate between the housing and the bonded gel, if present."""
        return self.housing.plate


class TactileSensor(ABC):
    """Abstract base class for visuotactile sensor definitions.

    Subclass ``TactileSensor`` and decorate with ``@register_sensor`` to add a
    new sensor model with its own gel, housing, marker grid, and optics JSON.
    """

    name: ClassVar[str]
    optics_file: ClassVar[str]
    reference: ClassVar[str | None] = None
    bench_refine_levels: ClassVar[int] = 2
    bench_particle_spacing_m: ClassVar[float | None] = None
    bench_grid_spacing_m: ClassVar[float | None] = None
    model_notes: ClassVar[str] = ""

    @abstractmethod
    def build_gel(self) -> GelSpec:
        """Return the nominal rest gel geometry and material parameters."""

    @abstractmethod
    def build_housing(self) -> HousingSpec:
        """Return the rigid backing and optional support plate specification."""

    @abstractmethod
    def build_markers(self) -> MarkerGrid:
        """Return the nominal marker layout on the undeformed contact surface."""

    @cached_property
    def gel(self) -> GelSpec:
        """Nominal gel specification for this sensor."""
        return self.build_gel()

    @cached_property
    def housing(self) -> HousingSpec:
        """Rigid housing and optional support plate specification."""
        return self.build_housing()

    @cached_property
    def markers(self) -> MarkerGrid:
        """Nominal surface marker grid specification."""
        return self.build_markers()

    @property
    def plate(self) -> PlateSpec | None:
        """Rigid support plate between the housing and bonded gel, if present."""
        return self.housing.plate

    @property
    def optics_path(self) -> Path:
        """Resolved path to this sensor's default optical configuration JSON."""
        path = Path(self.optics_file)
        return path if path.is_absolute() else _OPTICS / path

    @cached_property
    def camera(self) -> CameraSpec:
        """Default physical camera and illumination configuration."""
        return self.build_camera()

    def build_camera(
        self,
        renderer: str | None = None,
        optics: Path | None = None,
        spp: int | None = None,
        texture: Path | None = None,
    ) -> CameraSpec:
        """Load the sensor's physical optics configuration and apply overrides."""
        camera = CameraSpec.from_json(self.optics_path, plate=self.plate)
        if camera.profile not in RENDERERS:
            raise ValueError(
                f"Unsupported optical profile {camera.profile!r}; "
                f"choose from {', '.join(RENDERERS)}"
            )
        if renderer is not None:
            if renderer not in RENDERERS:
                raise ValueError(
                    f"Unknown renderer {renderer!r}, choose from {', '.join(RENDERERS)}"
                )
            camera = replace(camera, profile=renderer)
        if optics is not None:
            configured = CameraSpec.from_json(optics, base=camera)
            if configured.profile not in RENDERERS:
                raise ValueError(
                    f"Unsupported optical profile {configured.profile!r}; "
                    f"choose from {', '.join(RENDERERS)}"
                )
            if renderer in RENDERERS:
                configured = replace(configured, profile=renderer)
            camera = configured
        if texture is not None:
            from PIL import Image

            with Image.open(texture) as image:
                image.verify()
            camera = replace(camera, texture_path=texture)
        if spp is not None:
            if camera.profile != "pathtrace":
                raise ValueError("--spp requires pathtrace")
            camera = replace(camera, spp=spp)
        return camera

    def to_spec(self) -> SensorSpec:
        """Materialize an immutable ``SensorSpec`` for this sensor."""
        return SensorSpec(
            name=self.name,
            gel=self.gel,
            housing=self.housing,
            markers=self.markers,
            camera=self.camera,
            reference=self.reference,
            bench_refine_levels=self.bench_refine_levels,
            bench_particle_spacing_m=self.bench_particle_spacing_m,
            bench_grid_spacing_m=self.bench_grid_spacing_m,
            model_notes=self.model_notes,
        )


class SensorRegistry:
    """Registry mapping sensor names to ``TactileSensor`` subclasses."""

    def __init__(self) -> None:
        self._classes: dict[str, type[TactileSensor]] = {}
        self._instances: dict[str, TactileSensor] = {}
        self._specs: dict[str, SensorSpec] = {}

    def register(self, cls: type[T]) -> type[T]:
        """Register a ``TactileSensor`` subclass under its declared ``name``."""
        if not isinstance(cls, type) or not issubclass(cls, TactileSensor):
            raise TypeError(f"{cls!r} must be a TactileSensor subclass")
        sensor_name = getattr(cls, "name", "")
        if not isinstance(sensor_name, str) or not sensor_name:
            raise ValueError(
                f"{cls.__name__} must define a non-empty class attribute 'name'"
            )
        if sensor_name in self._classes and self._classes[sensor_name] is not cls:
            raise ValueError(f"Sensor {sensor_name!r} is already registered")
        self._classes[sensor_name] = cls
        self._instances.pop(sensor_name, None)
        self._specs.pop(sensor_name, None)
        return cls

    def names(self) -> tuple[str, ...]:
        """Return registered sensor names in registration order."""
        return tuple(self._classes)

    def get_model(self, name: str) -> TactileSensor:
        """Look up the ``TactileSensor`` instance for ``name``."""
        if name not in self._classes:
            raise ValueError(
                f"Unknown sensor {name!r}, choose from {', '.join(self._classes)}"
            )
        if name not in self._instances:
            self._instances[name] = self._classes[name]()
        return self._instances[name]

    def get_spec(self, name: str) -> SensorSpec:
        """Look up the immutable ``SensorSpec`` for ``name``."""
        if name not in self._specs:
            self._specs[name] = self.get_model(name).to_spec()
        return self._specs[name]

    def __contains__(self, name: object) -> bool:
        return name in self._classes

    def __iter__(self) -> Iterator[str]:
        return iter(self._classes)

    def __len__(self) -> int:
        return len(self._classes)


_REGISTRY = SensorRegistry()
SENSORS: tuple[str, ...] = ()


def register_sensor(cls: type[T]) -> type[T]:
    """Class decorator registering a ``TactileSensor`` subclass globally."""
    global SENSORS
    registered = _REGISTRY.register(cls)
    SENSORS = _REGISTRY.names()
    return registered


def get_sensor_model(name: str) -> TactileSensor:
    """Return the registered ``TactileSensor`` instance for ``name``."""
    return _REGISTRY.get_model(name)


def get_sensor(name: str) -> SensorSpec:
    """Look up a shared sensor preset as an immutable ``SensorSpec``."""
    return _REGISTRY.get_spec(name)


def camera_for(
    sensor: str | TactileSensor,
    renderer: str | None = None,
    optics: Path | None = None,
    spp: int | None = None,
    texture: Path | None = None,
) -> CameraSpec:
    """Select the sensor's own physical optical design, then apply explicit overrides."""
    model = sensor if isinstance(sensor, TactileSensor) else get_sensor_model(sensor)
    return model.build_camera(
        renderer=renderer, optics=optics, spp=spp, texture=texture
    )


@register_sensor
class GelSightMiniSensor(TactileSensor):
    """GelSight Mini flat elastomer preset with a 4 mm PMMA support plate."""

    name = "gelsight_mini"
    optics_file = "gelsight_mini.json"
    reference = _SOURCE + "gelsight_mini/gsmini_cfg.py"

    def build_gel(self) -> GelSpec:
        """Return the GelSight Mini gel parameters."""
        return MINI_GEL

    def build_housing(self) -> HousingSpec:
        """Return the GelSight Mini backing and 4 mm PMMA support plate."""
        return MINI_HOUSING

    def build_markers(self) -> MarkerGrid:
        """Return the 11 x 9 GelSight Mini marker grid."""
        return MINI_MARKERS


@register_sensor
class GF225Sensor(TactileSensor):
    """GF225 flat elastomer preset with a 3 mm PMMA plate and mirrored optics."""

    name = "gf225"
    optics_file = "gf225.json"
    reference = _SOURCE + "gf225/gf225_cfg.py"

    def build_gel(self) -> GelSpec:
        """Return the GF225 gel parameters."""
        return replace(MINI_GEL, size_m=(0.027, 0.029, 0.002))

    def build_housing(self) -> HousingSpec:
        """Keep the 24 mm backing envelope with a provisional 3 mm PMMA plate."""
        return HousingSpec(
            overhang_m=0.0005,
            thickness_m=0.021,
            overhang_y_m=0.0015,
            plate=PlateSpec(0.003, 1.49, absorption_m_inv=0.2),
        )

    def build_markers(self) -> MarkerGrid:
        """Return the 15 x 15 GF225 marker grid."""
        return MarkerGrid(columns=15, rows=15, margin_m=0.0015)


@register_sensor
class XenseN1Sensor(TactileSensor):
    """Xense Quark N1 curved parabolic gel preset with a tapered housing."""

    name = "xense_n1"
    optics_file = "xense_n1.json"
    reference = "https://www.xenserobotics.com/zh/product/367/detail/10"

    def build_gel(self) -> GelSpec:
        """Return the curved Xense N1 gel parameters."""
        return replace(MINI_GEL, size_m=(0.018, 0.033, 0.005), crown_m=0.003)

    def build_housing(self) -> HousingSpec:
        """Return the tapered Xense N1 backing without a separate support plate."""
        return HousingSpec(
            overhang_m=0.00435,
            thickness_m=0.017,
            overhang_y_m=0.01065,
            center_y_m=-0.01065,
            tapered=True,
        )

    def build_markers(self) -> MarkerGrid:
        """Return the 18 x 33 Xense N1 marker grid."""
        return MarkerGrid(columns=18, rows=33, margin_m=0.0005)


@register_sensor
class XensePhotonSensor(TactileSensor):
    """Xense Photon flat gel preset with a five-section tapered housing."""

    name = "xense_photon"
    optics_file = "xense_photon.json"
    reference = "https://www.xenserobotics.com/zh/product/367/detail/9"
    bench_particle_spacing_m = 0.0004
    bench_grid_spacing_m = 0.00045
    model_notes = (
        "Photon nominal footprint and envelope. Flat gel thickness from UniVTAC "
        "XenseWS, approximate G1-WS housing. Marker grid inferred from density. "
        "Plate, camera, RGB edge emitters and material properties are provisional."
    )

    def build_gel(self) -> GelSpec:
        """Return the Xense Photon flat gel parameters."""
        return GelSpec(
            size_m=(0.0175, 0.0295, 0.002168),
            young_pa=50_000.0,
            poisson=0.45,
            density=1000.0,
            friction=0.6,
            surface_grid=17,
        )

    def build_housing(self) -> HousingSpec:
        """Return the G1-WS tapered housing profile and provisional 3 mm PMMA plate."""
        return HousingSpec(
            overhang_m=0.00475,
            overhang_y_m=0.01165,
            center_y_m=-0.00888,
            thickness_m=0.016832,
            tapered=True,
            sections=(
                (0, 1, 1),
                (0.35, 1, 1),
                (0.48, 0.785, 0.73),
                (0.98, 0.785, 0.15),
                (1, 0.71, 0.12),
            ),
            plate=PlateSpec(0.003, 1.49, absorption_m_inv=0.2),
        )

    def build_markers(self) -> MarkerGrid:
        """Return the 19 x 33 Xense Photon marker grid."""
        return MarkerGrid(columns=19, rows=33, margin_m=0.00045)


@register_sensor
class LabWhiteSensor(TactileSensor):
    """Square white-light experimental fixture with a 4 mm PMMA plate."""

    name = "lab_white"
    optics_file = "lab_white.json"
    reference = "GenTac square test fixture with a GelSight Mini-style support plate"
    model_notes = (
        "Provisional 4 mm PMMA plate with four equal white edge emitters. "
        "The replaceable surface texture has no printed tracking dots."
    )

    def build_gel(self) -> GelSpec:
        """Return the 24 x 24 x 4 mm lab fixture gel parameters."""
        return replace(MINI_GEL, size_m=(0.024, 0.024, 0.004))

    def build_housing(self) -> HousingSpec:
        """Preserve the 22 mm backing depth including the 4 mm PMMA plate."""
        return HousingSpec(
            overhang_m=0.001,
            thickness_m=0.018,
            plate=PlateSpec(0.004, 1.49, absorption_m_inv=0.2),
        )

    def build_markers(self) -> MarkerGrid:
        """Return the 13 x 13 material tracking grid."""
        return MarkerGrid(columns=13, rows=13, margin_m=0.001)
