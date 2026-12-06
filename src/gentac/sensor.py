"""Static geometry and material parameters for GenTac sensors."""

from dataclasses import dataclass

import numpy as np
import trimesh
from numpy.typing import NDArray


@dataclass(frozen=True)
class GelSpec:
    """SI parameters for a gel with a rectangular footprint and planar bonded face."""

    size_m: tuple[float, float, float]
    young_pa: float
    poisson: float
    density: float
    friction: float
    surface_grid: int
    model: str = "linear_corotated"
    bonded_face: str = "bottom"
    crown_m: float = 0.0

    @property
    def exterior_rgba(self) -> tuple[float, float, float, float]:
        """Return an external scene color independent of the internal photometry."""
        return (0.27, 0.29, 0.32, 1.0) if self.crown_m else (0.25, 0.8, 0.72, 1.0)

    def height_at(self, y: NDArray | float) -> NDArray:
        """Interpolate the longitudinal crown on the same strips as the volume mesh."""
        _, length, peak = self.size_m
        if not 0 <= self.crown_m < peak:
            raise ValueError(
                "Crown must be nonnegative and below maximum gel thickness"
            )
        t = np.linspace(-1, 1, self.surface_grid)
        return np.interp(2 * np.asarray(y) / length, t, peak - self.crown_m * t * t)

    @property
    def volume_m3(self) -> float:
        """Return the volume of the undeformed gel."""
        if self.crown_m:
            return float(make_gel_mesh(self).volume)
        return float(np.prod(self.size_m))


@dataclass(frozen=True)
class HousingSpec:
    """Dimensions of the rigid backing below the sensor-frame origin, in meters."""

    overhang_m: float
    thickness_m: float
    overhang_y_m: float | None = None
    center_y_m: float = 0.0
    tapered: bool = False

    def size_m(self, gel: GelSpec) -> tuple[float, float, float]:
        """Return the backing size for the given gel footprint."""
        overhang_y = self.overhang_m if self.overhang_y_m is None else self.overhang_y_m
        if (
            not np.isfinite(
                (self.overhang_m, overhang_y, self.thickness_m, self.center_y_m)
            ).all()
            or overhang_y < abs(self.center_y_m)
            or self.overhang_m < 0
            or self.thickness_m <= 0
        ):
            raise ValueError(
                "Housing must cover the gel footprint and have positive thickness"
            )
        width, length, _ = gel.size_m
        return (
            width + 2 * self.overhang_m,
            length + 2 * overhang_y,
            self.thickness_m,
        )


@dataclass(frozen=True)
class MarkerGrid:
    """Rectangular layout of material points on the undeformed contact face."""

    columns: int
    rows: int
    margin_m: float

    def positions(self, gel: GelSpec) -> NDArray[np.float64]:
        """Return marker centers in row-major order in the sensor frame."""
        width, length, _ = gel.size_m
        if (
            self.columns < 2
            or self.rows < 2
            or not 0 < self.margin_m < min(width, length) / 2
        ):
            raise ValueError(
                "Marker grid needs at least two points per axis and a margin inside the gel"
            )
        x = np.linspace(
            -width / 2 + self.margin_m, width / 2 - self.margin_m, self.columns
        )
        y = np.linspace(
            -length / 2 + self.margin_m, length / 2 - self.margin_m, self.rows
        )
        xx, yy = np.meshgrid(x, y)
        return np.column_stack((xx.ravel(), yy.ravel(), gel.height_at(yy.ravel())))


# Dimensions and grid counts follow UniVTAC's TacEx GelSightMiniCfg.
# Shape, bonding, marker margin, and material values are provisional.
MINI_GEL = GelSpec(
    size_m=(0.02525, 0.02075, 0.00450),
    young_pa=50_000.0,
    poisson=0.45,
    density=1_000.0,
    friction=0.6,
    surface_grid=17,
)
MINI_MARKERS = MarkerGrid(columns=11, rows=9, margin_m=0.002)
# Provisional backing dimensions for the fixed bench.
MINI_HOUSING = HousingSpec(overhang_m=0.002, thickness_m=0.006)


def make_gel_mesh(spec: GelSpec) -> trimesh.Trimesh:
    """Create a closed gel volume with refined contact and bonded faces for tetrahedralization."""
    width, length, _ = spec.size_m
    n = spec.surface_grid
    if n < 2 or not np.isfinite(spec.size_m).all() or min(spec.size_m) <= 0:
        raise ValueError(
            "Gel dimensions must be finite and positive, and surface_grid at least two"
        )
    x, y = np.meshgrid(
        np.linspace(-width / 2, width / 2, n), np.linspace(-length / 2, length / 2, n)
    )
    z = np.zeros(n * n)
    bottom = np.arange(n * n).reshape(n, n)
    top = bottom + n * n
    vertices = np.column_stack(
        (
            np.tile(x.ravel(), 2),
            np.tile(y.ravel(), 2),
            np.r_[z, spec.height_at(y.ravel())],
        )
    )

    a, b = bottom[:-1, :-1].ravel(), bottom[:-1, 1:].ravel()
    c, d = bottom[1:, :-1].ravel(), bottom[1:, 1:].ravel()
    floor = np.concatenate((np.column_stack((a, d, b)), np.column_stack((a, c, d))))
    ceiling = floor[:, ::-1] + n * n
    walls = []
    for edge, upper in (
        (bottom[0], top[0]),
        (bottom[:, -1], top[:, -1]),
        (bottom[-1, ::-1], top[-1, ::-1]),
        (bottom[::-1, 0], top[::-1, 0]),
    ):
        walls.extend(
            (
                np.column_stack((edge[:-1], edge[1:], upper[1:])),
                np.column_stack((edge[:-1], upper[1:], upper[:-1])),
            )
        )

    return trimesh.Trimesh(
        vertices=vertices, faces=np.concatenate((floor, ceiling, *walls)), process=False
    )


def make_tapered_housing(size_m: tuple[float, float, float]) -> trimesh.Trimesh:
    """Build a chamfered sensor envelope with a wider heel and sloping underside."""
    width, length, depth = size_m
    sections = []
    for along, span, thickness in (
        (0, 1, 1),
        (0.26, 1, 1),
        (0.38, 0.85, 0.95),
        (0.88, 0.85, 0.62),
        (1, 0.77, 0.54),
    ):
        x, y, z = width * span / 2, (along - 0.5) * length, depth / 2
        bottom = z - depth * thickness
        bevel = 0.045 * width
        sections.extend(
            (a, y, b)
            for a, b in (
                (-x + bevel, z),
                (x - bevel, z),
                (x, z - bevel),
                (x, bottom + bevel),
                (x - bevel, bottom),
                (-x + bevel, bottom),
                (-x, bottom + bevel),
                (-x, z - bevel),
            )
        )
    faces = []
    for start in range(0, len(sections) - 8, 8):
        for k in range(8):
            a, b = start + k, start + (k + 1) % 8
            faces.extend(((a, b, b + 8), (a, b + 8, a + 8)))
    end = len(sections) - 8
    for k in range(1, 7):
        faces.extend(((0, k + 1, k), (end, end + k, end + k + 1)))
    mesh = trimesh.Trimesh(vertices=sections, faces=faces, process=False)
    if mesh.volume < 0:
        mesh.invert()
    return mesh
