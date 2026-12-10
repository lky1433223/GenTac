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
class PlateSpec:
    """Rigid acrylic bonded at z=0. Its footprint follows the gel."""

    thickness_m: float
    ior: float
    absorption_m_inv: float = 0.0
    scattering_m_inv: float = 0.0
    density_kg_m3: float = 1180.0

    def __post_init__(self) -> None:
        """Validate positive dimensions and passive optical coefficients."""
        if (
            not np.isfinite(list(vars(self).values())).all()
            or self.thickness_m <= 0
            or self.ior < 1
            or self.density_kg_m3 <= 0
            or min(self.absorption_m_inv, self.scattering_m_inv) < 0
        ):
            raise ValueError("Invalid plate dimensions or material")

    def size_m(self, gel: GelSpec) -> tuple[float, float, float]:
        """Return the dimensions of the rigid support in sensor axes."""
        return (*gel.size_m[:2], self.thickness_m)

    def metadata(self, gel: GelSpec) -> dict:
        """Report the rigid stack independently of camera capture."""
        return {
            **vars(self),
            "size_m": self.size_m(gel),
            "center_m": (0.0, 0.0, -self.thickness_m / 2),
            "material": "PMMA",
            "parent": "housing",
            "joint": "fixed",
            "mass_kg": float(np.prod(self.size_m(gel)) * self.density_kg_m3),
            "assumptions": "provisional material and thickness, optically bonded without air gap",
        }


@dataclass(frozen=True)
class HousingSpec:
    """Dimensions of the rigid backing below the sensor-frame origin, in meters."""

    overhang_m: float
    thickness_m: float
    overhang_y_m: float | None = None
    center_y_m: float = 0.0
    tapered: bool = False
    plate: PlateSpec | None = None
    # Optional normalized (longitudinal position, width, depth) stations.
    sections: tuple[tuple[float, float, float], ...] = ()

    def __post_init__(self) -> None:
        """Reject discontinuous or invalid housing profiles."""
        if not self.sections:
            return
        profile = np.asarray(self.sections)
        if (
            not self.tapered
            or profile.shape != (len(self.sections), 3)
            or not np.isfinite(profile).all()
            or profile[0, 0] != 0
            or profile[-1, 0] != 1
            or np.any(np.diff(profile[:, 0]) <= 0)
            or np.any((profile[:, 1:] <= 0) | (profile[:, 1:] > 1))
        ):
            raise ValueError("Invalid normalized housing sections")

    @property
    def plate_depth_m(self) -> float:
        """Return housing setback below the gel bonding plane."""
        return self.plate.thickness_m if self.plate else 0.0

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
MINI_HOUSING = HousingSpec(
    overhang_m=0.002,
    thickness_m=0.006,
    plate=PlateSpec(0.004, 1.49, absorption_m_inv=0.2),
)


@dataclass(frozen=True)
class ContactPatch:
    """Static refinement region in the undeformed sensor plane."""

    lower_m: tuple[float, float]
    upper_m: tuple[float, float]
    levels: int

    def __post_init__(self) -> None:
        """Check bounds before allocating any refined surface."""
        bounds = np.asarray((self.lower_m, self.upper_m))
        if (
            bounds.shape != (2, 2)
            or not np.isfinite(bounds).all()
            or np.any(bounds[0] >= bounds[1])
            or not isinstance(self.levels, int)
            or self.levels < 0
        ):
            raise ValueError("Invalid contact patch bounds or subdivision count")

    @classmethod
    def full_surface(cls, spec: GelSpec, levels: int) -> "ContactPatch":
        """Cover the entire nominal rest footprint at the requested refinement level."""
        width, length, _ = spec.size_m
        return cls((-width / 2, -length / 2), (width / 2, length / 2), levels)

    def refine(self, mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        """Bisect shared edges, including transition faces and adjacent walls."""
        for _ in range(self.levels):
            xy = mesh.triangles[:, :, :2]
            selected = (
                (mesh.face_normals[:, 2] > 0)
                & np.all(xy.max(axis=1) > self.lower_m, axis=1)
                & np.all(xy.min(axis=1) < self.upper_m, axis=1)
            )
            mesh = _split_surface(mesh, selected)
        return mesh


def _split_surface(mesh: trimesh.Trimesh, selected: NDArray) -> trimesh.Trimesh:
    # Index each midpoint once. Neighbors split only the edges they share
    # with the refined patch, so the shell stays closed for tetrahedralization.
    edges = mesh.edges_unique_inverse.reshape(-1, 3)
    split = np.unique(edges[selected])
    mids = np.full(len(mesh.edges_unique), -1, dtype=int)
    mids[split] = len(mesh.vertices) + np.arange(len(split))
    vertices = np.vstack(
        (mesh.vertices, mesh.vertices[mesh.edges_unique[split]].mean(1))
    )
    midpoint = mids[edges]
    count = (midpoint >= 0).sum(axis=1)
    faces = [mesh.faces[count == 0]]
    for n in (1, 2, 3):
        mask = count == n
        if not mask.any():
            continue
        m = midpoint[mask]
        # Rotate the winding so AB is split for one cut, AB and BC for two.
        start = m.argmax(1) if n == 1 else (m.argmin(1) + 1) % 3
        order = (start[:, None] + np.arange(3)) % 3
        a, b, c = np.take_along_axis(mesh.faces[mask], order, axis=1).T
        ab, bc, ca = np.take_along_axis(m, order, axis=1).T
        if n == 1:
            parts = [(a, ab, c), (ab, b, c)]
        elif n == 2:
            parts = [(a, ab, c), (ab, bc, c), (ab, b, bc)]
        else:
            parts = [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        faces.extend(np.column_stack(part) for part in parts)
    return trimesh.Trimesh(vertices, np.vstack(faces), process=False)


def make_gel_mesh(spec: GelSpec, patch: ContactPatch | None = None) -> trimesh.Trimesh:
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

    mesh = trimesh.Trimesh(
        vertices=vertices, faces=np.concatenate((floor, ceiling, *walls)), process=False
    )
    return patch.refine(mesh) if patch else mesh


def make_tapered_housing(
    size_m: tuple[float, float, float],
    profile: tuple[tuple[float, float, float], ...] = (),
) -> trimesh.Trimesh:
    """Build a chamfered sensor envelope with a wider heel and sloping underside."""
    width, length, depth = size_m
    sections = []
    for along, span, thickness in profile or (
        (0, 1, 1),
        (0.26, 1, 1),
        (0.38, 0.85, 0.95),
        (0.88, 0.85, 0.62),
        (1, 0.77, 0.54),
    ):
        x, y, z = width * span / 2, (along - 0.5) * length, depth / 2
        bottom = z - depth * thickness
        bevel = min(0.045 * width, 0.4 * depth * thickness, 0.4 * width * span)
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
