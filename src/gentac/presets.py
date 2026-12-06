"""Sensor definitions shared by fixed benches and robot fingers."""

from dataclasses import dataclass, replace

from .sensor import (
    MINI_GEL,
    MINI_HOUSING,
    MINI_MARKERS,
    GelSpec,
    HousingSpec,
    MarkerGrid,
)
from .tactile_camera import CameraSpec, Led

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


SENSORS = {
    "gelsight_mini": SensorSpec(
        "gelsight_mini",
        MINI_GEL,
        MINI_HOUSING,
        MINI_MARKERS,
        CameraSpec(profile="gelsight_mini", marker_reflectance=0.1, blur_sigma_px=0.65),
        _SOURCE + "gelsight_mini/gsmini_cfg.py",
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
        # Effective light gains fitted to a low-frequency OmniVTA demo frame.
        # These virtual emitters do not specify the physical N1 LED assembly.
        CameraSpec(
            width_px=400,
            height_px=700,
            standoff_m=0.017,
            marker_diameter_m=0.00026,
            marker_reflectance=0.12,
            blur_sigma_px=0.85,
            lights=(),
            ambient_rgb=(0.066, 0.261, 0.431),
            diffuse_rgb=(0.72, 0.72, 0.72),
            specular_rgb=(0.08, 0.08, 0.08),
            shininess=24,
            leds=tuple(
                Led((x, y, -0.009), (-x, -0.55 * y, 0.013), color)
                for x, y, color in (
                    (-0.012, -0.00495, (0.535, 0, 0)),
                    (-0.012, 0.00495, (0.270, 0.774, 0.109)),
                    (0.012, -0.00495, (1.187, 0, 0)),
                    (0.012, 0.00495, (0.697, 0, 0)),
                    (0, -0.019, (0.235, 0.542, 0.895)),
                    (0, 0.019, (0.319, 0.622, 1.284)),
                )
            ),
        ),
        "https://www.xenserobotics.com/zh/product/367/detail/10",
    ),
    "gf225": SensorSpec(
        "gf225",
        replace(MINI_GEL, size_m=(0.027, 0.029, 0.002)),
        HousingSpec(overhang_m=0.0005, thickness_m=0.024, overhang_y_m=0.0015),
        MarkerGrid(columns=15, rows=15, margin_m=0.0015),
        CameraSpec(
            width_px=480,
            height_px=480,
            standoff_m=0.024,
            profile="gf225",
            marker_reflectance=0.1,
            blur_sigma_px=0.85,
        ),
        _SOURCE + "gf225/gf225_cfg.py",
    ),
}


def get_sensor(name: str) -> SensorSpec:
    """Look up a shared sensor preset, including its calibration defaults."""
    if name not in SENSORS:
        raise ValueError(f"Unknown sensor {name!r}, choose from {', '.join(SENSORS)}")
    return SENSORS[name]
