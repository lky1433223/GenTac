"""Sensor definitions shared by fixed benches and robot fingers."""

from dataclasses import dataclass, replace
from pathlib import Path

from .sensor import (
    MINI_GEL,
    MINI_HOUSING,
    MINI_MARKERS,
    GelSpec,
    HousingSpec,
    MarkerGrid,
    PlateSpec,
)
from .tactile_camera import CameraSpec

_OPTICS = Path(__file__).with_name("optics")

_SOURCE = (
    "https://github.com/univtac/UniVTAC/blob/0dafa10262e22f486f160a55d6f11aeab12d8e7b/"
    "third_party/TacEx/source/tacex_assets/tacex_assets/sensors/"
)


@dataclass(frozen=True)
class SensorSpec:
    """Nominal sensor in a local frame with local X and Y along the sensing area."""

    name: str
    gel: GelSpec
    housing: HousingSpec
    markers: MarkerGrid
    camera: CameraSpec
    reference: str
    bench_refine_levels: int = 2
    bench_particle_spacing_m: float | None = None
    bench_grid_spacing_m: float | None = None
    model_notes: str = ""

    def __post_init__(self) -> None:
        """Keep the mechanical stack and both physical renderers in agreement."""
        if (
            self.camera.profile in ("raster", "pathtrace")
            and self.camera.plate != self.housing.plate
        ):
            raise ValueError("Sensor housing and optics must share the support plate")

    @property
    def plate(self) -> PlateSpec | None:
        """Rigid plate between the housing and the bonded gel, if present."""
        return self.housing.plate


# Keep the original 24 mm backing envelope. The PMMA thickness is provisional.
_GF225_HOUSING = HousingSpec(
    overhang_m=0.0005,
    thickness_m=0.021,
    overhang_y_m=0.0015,
    plate=PlateSpec(0.003, 1.49, absorption_m_inv=0.2),
)


# Photon product envelope and active area. G1-WS STEP vertices approximate the
# heel, shoulder and sloping back. The internal plate and optics are provisional.
_PHOTON_HOUSING = HousingSpec(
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

# Preserve the lab fixture's 22 mm backing depth including the PMMA plate.
_LAB_WHITE_HOUSING = HousingSpec(
    overhang_m=0.001,
    thickness_m=0.018,
    plate=PlateSpec(0.004, 1.49, absorption_m_inv=0.2),
)

NO_LEGACY = ("lab_white", "xense_photon")

SENSORS = {
    "gelsight_mini": SensorSpec(
        "gelsight_mini",
        MINI_GEL,
        MINI_HOUSING,
        MINI_MARKERS,
        # 在传感器预设中加载对应光学 JSON，后续渲染从 camera.lights 等字段取配置。
        CameraSpec.from_json(_OPTICS / "gelsight_mini.json", plate=MINI_HOUSING.plate),
        _SOURCE + "gelsight_mini/gsmini_cfg.py",
    ),
    "xense_photon": SensorSpec(
        "xense_photon",
        GelSpec(
            size_m=(0.0175, 0.0295, 0.002168),
            young_pa=50_000.0,
            poisson=0.45,
            density=1000.0,
            friction=0.6,
            surface_grid=17,
        ),
        _PHOTON_HOUSING,
        MarkerGrid(columns=19, rows=33, margin_m=0.00045),
        CameraSpec.from_json(
            _OPTICS / "xense_photon.json", plate=_PHOTON_HOUSING.plate
        ),
        "https://www.xenserobotics.com/zh/product/367/detail/9",
        bench_particle_spacing_m=0.0004,
        bench_grid_spacing_m=0.00045,
        model_notes=(
            "Photon nominal footprint and envelope. Flat gel thickness from UniVTAC "
            "XenseWS, approximate G1-WS housing. Marker grid inferred from density. "
            "Plate, camera, RGB edge emitters and material properties are provisional."
        ),
    ),
    "xense_n1": SensorSpec(
        "xense_n1",
        replace(MINI_GEL, size_m=(0.018, 0.033, 0.005), crown_m=0.003),
        HousingSpec(
            overhang_m=0.00435,
            thickness_m=0.017,
            overhang_y_m=0.01065,
            center_y_m=-0.01065,
            tapered=True,
        ),
        MarkerGrid(columns=18, rows=33, margin_m=0.0005),
        CameraSpec.from_json(_OPTICS / "xense_n1.json"),
        "https://www.xenserobotics.com/zh/product/367/detail/10",
    ),
    "gf225": SensorSpec(
        "gf225",
        replace(MINI_GEL, size_m=(0.027, 0.029, 0.002)),
        _GF225_HOUSING,
        MarkerGrid(columns=15, rows=15, margin_m=0.0015),
        CameraSpec.from_json(_OPTICS / "gf225.json", plate=_GF225_HOUSING.plate),
        _SOURCE + "gf225/gf225_cfg.py",
    ),
    "lab_white": SensorSpec(
        "lab_white",
        replace(MINI_GEL, size_m=(0.024, 0.024, 0.004)),
        _LAB_WHITE_HOUSING,
        MarkerGrid(columns=13, rows=13, margin_m=0.001),
        CameraSpec.from_json(
            _OPTICS / "lab_white.json", plate=_LAB_WHITE_HOUSING.plate
        ),
        "GenTac square test fixture with a GelSight Mini-style support plate",
        model_notes=(
            "Provisional 4 mm PMMA plate with four equal white edge emitters. "
            "The replaceable surface texture has no printed tracking dots."
        ),
    ),
}


def get_sensor(name: str) -> SensorSpec:
    """Look up a shared sensor preset, including its calibration defaults."""
    if name not in SENSORS:
        raise ValueError(f"Unknown sensor {name!r}, choose from {', '.join(SENSORS)}")
    return SENSORS[name]


RENDERERS = ("raster", "pathtrace", "legacy", "analytic")


def camera_for(
    sensor: str,
    renderer: str | None = None,
    optics: Path | None = None,
    spp: int | None = None,
    texture: Path | None = None,
) -> CameraSpec:
    """Select the sensor's own optical design, then apply explicit overrides."""
    # 取得传感器默认光学配置，并按命令行选项应用渲染器、光学文件和纹理覆盖。
    camera = get_sensor(sensor).camera
    if sensor in NO_LEGACY and renderer == "legacy":
        raise ValueError(f"{sensor} has no calibrated legacy renderer")
    if renderer == "legacy":
        if sensor == "xense_n1":
            camera = CameraSpec.from_json(_OPTICS / "xense_n1_legacy.json")
        else:
            camera = replace(
                camera,
                profile=sensor,
                leds=(),
                plate=None,
                edge_lights=(),
                mirror_y=False,
            )
    elif renderer == "analytic":
        camera = replace(
            camera,
            profile="analytic",
            mirror_y=False,
            plate=None,
            edge_lights=(),
            leds=(),
            lights=tuple(
                replace(light, rgb=(0.33,) * 3) for light in CameraSpec().lights
            )
            if sensor == "lab_white"
            else CameraSpec().lights,
        )
    elif renderer in ("raster", "pathtrace"):
        camera = replace(camera, profile=renderer)
    elif renderer is not None:
        raise ValueError(f"Unknown renderer {renderer}")
    if optics:
        configured = CameraSpec.from_json(optics, base=camera)
        if renderer in ("raster", "pathtrace") and configured.profile in (
            "raster",
            "pathtrace",
        ):
            configured = replace(configured, profile=renderer)
        if renderer and configured.profile != camera.profile:
            raise ValueError("Renderer conflicts with the optics file profile")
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
