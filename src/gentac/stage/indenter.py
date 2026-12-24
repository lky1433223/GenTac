"""Procedural contact tools inspired by UniVTAC's 14 contact labels."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import trimesh

# TODO: 后续逐个核对并对齐生成的接触形状与 UniVTAC 对应形状。
# Name mappings only. No original USD dimensions or model files are assumed.
TOOLS = {
    "sphere": "球头",
    "box": "方块",
    "cylinder": "圆柱",
    "cuboid": "长方体",
    "circle_shell": "空心圆筒",
    "cubehole": "方框",
    "cross": "十字",
    "star": "五角星",
    "pacman": "缺口圆盘",
    "s": "S 形",
    "line": "窄条",
    "doubleslope": "双斜面",
    "hemisphere": "半球",
    "tetrahedron": "四面体",
    "torus": "圆环体",
}
PRIMITIVES = ("sphere", "box", "cylinder")
UNIVTAC = (
    "star",
    "circle_shell",
    "cubehole",
    "cross",
    "s",
    "pacman",
    "torus",
    "line",
    "doubleslope",
    "tetrahedron",
    "hemisphere",
    "cuboid",
    "cylinder",
    "sphere",
)


def _arc(angle):
    return np.column_stack((np.cos(angle), np.sin(angle)))


def _prism(xy, faces):
    mesh = trimesh.creation.extrude_triangulation(
        np.asarray(xy), np.asarray(faces), height=2.0
    )
    mesh.apply_translation([0, 0, -1])
    return mesh


def _strip(outer, inner, closed):
    n = len(outer)
    faces = []
    for i in range(n if closed else n - 1):
        j = (i + 1) % n
        faces.extend([[i, j, n + i], [n + i, j, n + j]])
    return _prism(np.vstack((outer, inner)), faces)


def _unit_mesh(shape):
    if shape == "torus":
        return trimesh.creation.torus(
            major_radius=0.70, minor_radius=0.30, major_sections=40, minor_sections=16
        ).apply_translation([0, 0, -0.70])
    if shape == "hemisphere":
        t = np.linspace(-np.pi / 2, 0, 17)
        profile = np.column_stack((np.cos(t), np.sin(t)))
        return trimesh.creation.revolve(np.vstack((profile, [0, 0])), sections=40)
    if shape == "tetrahedron":
        return trimesh.convex.convex_hull(
            np.array([[0, 0, -1], [-1, -0.6, 0.55], [1, -0.6, 0.55], [0, 1, 0.55]])
        )
    if shape == "doubleslope":
        return trimesh.convex.convex_hull(
            np.array(
                [
                    [x, y, z]
                    for x in (-1, 1)
                    for y, z in ((0, -1), (-1, 0), (-1, 1), (1, 1), (1, 0))
                ],
                dtype=float,
            )
        )
    if shape in ("line", "cuboid"):
        return trimesh.creation.box([2, 0.38 if shape == "line" else 1.16, 2])
    if shape in ("circle_shell", "cubehole"):
        rim = (
            _arc(np.arange(48) * np.pi / 24)
            if shape == "circle_shell"
            else np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
        )
        return _strip(rim, rim * 0.56, True)
    if shape == "s":
        # Two tangent circular strokes joined at the central inflection.
        a = np.linspace(-np.pi / 2, -np.pi * 1.85, 29)

        def side(sign):
            top = _arc(a) * (0.40 + sign * 0.19) + [0, 0.40]
            bottom = -(_arc(a) * (0.40 - sign * 0.19) + [0, 0.40])
            return np.vstack((bottom[:0:-1], top))

        return _strip(side(1), side(-1), False)
    if shape == "star":
        xy = (
            _arc(np.pi / 2 + np.arange(10) * np.pi / 5) * np.tile([1, 0.47], 5)[:, None]
        )
    elif shape == "cross":
        a = 0.31
        xy = np.array(
            [
                [1, a],
                [a, a],
                [a, 1],
                [-a, 1],
                [-a, a],
                [-1, a],
                [-1, -a],
                [-a, -a],
                [-a, -1],
                [a, -1],
                [a, -a],
                [1, -a],
            ]
        )
    elif shape == "pacman":
        xy = _arc(np.linspace(np.pi / 5, 1.8 * np.pi, 41))
    else:
        raise ValueError(f"Unknown mesh indenter {shape!r}")
    n = len(xy)
    return _prism(
        np.vstack((xy, [0, 0])),
        [[n, i, (i + 1) % n] for i in range(n - (shape == "pacman"))],
    )


@lru_cache(maxsize=32)
def tool_mesh(shape: str, radius: float) -> trimesh.Trimesh:
    """Return a cached, read-only by convention, watertight mesh with bottom at -radius."""
    mesh = _unit_mesh(shape)
    if not mesh.is_volume or not np.isclose(mesh.bounds[0, 2], -1):
        raise ValueError(f"Invalid contact solid {shape}")
    return mesh.apply_scale(radius)


@lru_cache(maxsize=32)
def lower_samples(shape: str, radius: float) -> np.ndarray:
    """Sample downward faces for overlap and first contact, retaining holes."""
    mesh = tool_mesh(shape, radius)
    faces = mesh.triangles[mesh.face_normals[:, 2] < -1e-8]
    points = []
    # Refine broad faces more than fine facets of a curved tool.
    for tri in faces:
        n = max(1, int(np.ceil(np.ptp(tri[:, :2], axis=0).max() * 22 / radius)))
        i, j = np.tril_indices(n + 1)
        points.append(
            tri[0]
            + (i - j)[:, None] / n * (tri[1] - tri[0])
            + j[:, None] / n * (tri[2] - tri[0])
        )
    return np.unique(np.vstack(points), axis=0)


@dataclass(frozen=True)
class IndenterSpec:
    """Specification for a bench indenter shape, nominal radius, and XY offset."""

    shape: str
    radius_m: float
    offset_m: tuple[float, float] = (0.0, 0.0)

    @property
    def is_primitive(self) -> bool:
        """Return whether the indenter uses a native primitive shape."""
        return self.shape in PRIMITIVES

    def mesh(self) -> trimesh.Trimesh:
        """Return the cached watertight mesh for this indenter."""
        return tool_mesh(self.shape, self.radius_m)

    def lower_samples(self) -> np.ndarray:
        """Return downward-facing sample points for overlap and contact checks."""
        return lower_samples(self.shape, self.radius_m)
