"""Render saved GenTac physics state without running a simulator."""

from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
from itertools import combinations
from pathlib import Path
from typing import Literal

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from ..rendering.shadow import rasterize
from ..sensors.geometry import make_tapered_housing

View = Literal["perspective", "top", "side", "section"]
WIDTH, HEIGHT = 880, 570
INK, MUTED = "#edf5fb", "#91a8b9"
BG, FIELD, GRID = "#101c27", "#172735", "#304656"
AXES = ("#54c5f5", "#c4a4ff", "#ffac76")
GEL, STEEL, PLATE, HOUSING = (
    (72, 192, 181),
    (230, 162, 103),
    (99, 144, 174),
    (75, 88, 112),
)
DEFAULT_KINDS = ("scene", "physics", "force", "wrench", "marker")
DEBUG_KINDS = ("contact", "bond", "trajectory")
PHYSICS_VIEWS = ("volume", "surface", "section", "perspective", "top", "side")
KIND_LABELS = {
    "scene": "External scene",
    "physics": "Solver discretization",
    "surface": "Gel surface",
    "force": "Contact force map",
    "wrench": "Contact wrench",
    "marker": "Material marker motion",
    "contact": "Contact samples",
    "trajectory": "Rigid body trajectory",
    "bond": "Bonded surface error",
}
TET_EDGES = np.array(list(combinations(range(4), 2)))
TOP = np.eye(3)
SIDE = np.array(((1, 0, 0), (0, 0, -1), (0, 1, 0)))


@lru_cache(maxsize=8)
def _font(size: int) -> ImageFont.ImageFont:
    matplotlib = find_spec("matplotlib")
    if matplotlib is not None and matplotlib.origin is not None:
        font = Path(matplotlib.origin).parent / "mpl-data/fonts/ttf/DejaVuSans.ttf"
        if font.is_file():
            return ImageFont.truetype(font, size)
    return ImageFont.load_default(size)


def _text(draw, xy, message, size=16, fill=INK, anchor=None):
    draw.text(xy, message, fill=fill, font=_font(size), anchor=anchor)


def _matrix(view: View, grasp=False):
    if view == "top":
        return TOP
    if view in ("side", "section"):
        return SIDE
    toward = np.array((1.25, -1.7, 1.2) if grasp else (1.15, -1.8, 1.25))
    toward /= np.linalg.norm(toward)
    right = np.cross([0, 0, 1], toward)
    right /= np.linalg.norm(right)
    return np.column_stack((right, np.cross(toward, right), toward))


def _rotation(quaternion):
    return Rotation.from_quat(quaternion[..., [1, 2, 3, 0]]).as_matrix()


@dataclass
class _Mesh:
    xyz: np.ndarray
    faces: np.ndarray
    color: tuple[int, int, int] | np.ndarray
    uv: np.ndarray | None = None
    texture: np.ndarray | None = None

    def moved(self, center, rotation):
        return _Mesh(
            self.xyz @ rotation.T + center,
            self.faces,
            self.color,
            self.uv,
            self.texture,
        )


def _mesh(triangle_mesh, color):
    return _Mesh(
        np.asarray(triangle_mesh.vertices), np.asarray(triangle_mesh.faces), color
    )


def _box(size, center, color):
    mesh = trimesh.creation.box(size)
    mesh.apply_translation(center)
    return _mesh(mesh, color)


def _tool(report, data):
    if "indenter_center_m" not in data:
        return None
    if "indenter_vertices_m" in data and "indenter_faces" in data:
        return _Mesh(data["indenter_vertices_m"], data["indenter_faces"], STEEL)
    size = data.get("indenter_size_m", report.get("indenter_size_m"))
    if size is None:
        return None
    shape = str(data.get("indenter_shape", report.get("indenter_shape", "")))
    radius = float(data.get("indenter_radius_m", size[0] / 2))
    if shape == "sphere":
        return _mesh(trimesh.creation.icosphere(subdivisions=2, radius=radius), STEEL)
    if shape == "cylinder":
        return _mesh(trimesh.creation.cylinder(radius, size[2], sections=40), STEEL)
    if shape == "box":
        return _box(size, (0, 0, 0), STEEL)
    return None


def _mount_parts(report):
    parts = []
    for key, hue in (("housing", HOUSING), ("plate", PLATE)):
        part = report.get(key)
        if not part or "size_m" not in part or "center_m" not in part:
            continue
        if key == "housing" and part.get("normalized_sections"):
            mesh = make_tapered_housing(part["size_m"], part["normalized_sections"])
            mesh.apply_translation(part["center_m"])
            parts.append(_mesh(mesh, hue))
        else:
            parts.append(_box(part["size_m"], part["center_m"], hue))
    return parts


class _Projection:
    def __init__(self, xyz, rect, orientation, *, perspective=False):
        points = xyz @ orientation
        self.rotation = orientation
        self.origin = (points.min(0) + points.max(0)) / 2
        self.distance = (
            3.5 * max(np.linalg.norm(np.ptp(points, axis=0)), 1e-4)
            if perspective
            else None
        )
        xy, _ = self._project(points)
        lower, upper = xy.min(0), xy.max(0)
        x, y, width, height = rect
        self.scale = min(
            (width - 38) / max(upper[0] - lower[0], 1e-4),
            (height - 34) / max(upper[1] - lower[1], 1e-4),
        )
        self.center = (lower + upper) / 2
        self.pixel_center = np.array((x + width / 2, y + height / 2))

    def _project(self, points):
        coordinates = points - self.origin
        if self.distance is None:
            return coordinates[:, :2], coordinates[:, 2]
        # Perspective visibility uses reciprocal distance, linear on screen.
        inverse = 1 / np.maximum(
            self.distance - coordinates[:, 2], self.distance * 0.01
        )
        return coordinates[:, :2] * (self.distance * inverse[:, None]), inverse

    def transform(self, xyz):
        xy, priority = self._project(xyz @ self.rotation)
        return (xy - self.center) * (
            self.scale,
            -self.scale,
        ) + self.pixel_center, priority


def _render_scene(canvas, projection, meshes):
    projected, priorities, faces, colors = [], [], [], []
    textures = []
    offset = 0
    for mesh in meshes:
        xy, z = projection.transform(mesh.xyz)
        triangles = mesh.xyz[mesh.faces]
        normals = np.cross(
            triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
        )
        unit = normals / np.maximum(np.linalg.norm(normals, axis=-1)[:, None], 1e-20)
        if projection.distance is None:
            visible = unit @ projection.rotation[:, 2] > 0
        else:
            eye = (
                projection.origin + (0, 0, projection.distance)
            ) @ projection.rotation.T
            visible = np.sum(unit * (eye - triangles[:, 0]), axis=1) > 0
        light = np.clip(unit @ np.array((-0.39, -0.42, 0.82)), 0, 1)
        shade = (0.47 + 0.53 * light)[visible, None]
        if mesh.texture is not None and mesh.uv is not None:
            indices = mesh.faces[visible]
            textures.append(
                (
                    sum(map(len, faces)),
                    mesh.uv[indices],
                    z[indices],
                    shade,
                    mesh.texture,
                )
            )
        base_color = np.broadcast_to(mesh.color, (len(mesh.faces), 3))[visible]
        colors.append((base_color * shade).astype(np.uint8))
        faces.append(mesh.faces[visible] + offset)
        projected.append(xy)
        priorities.append(z)
        offset += len(z)
    ids, weights = rasterize(
        np.concatenate(projected),
        np.concatenate(faces),
        np.concatenate(priorities),
        canvas.width,
        canvas.height,
    )
    pixels = np.asarray(canvas).copy()
    visible = ids >= 0
    pixels[visible] = np.concatenate(colors)[ids[visible]]
    for start, uv, depth, shade, texture in textures:
        mask = (ids >= start) & (ids < start + len(uv))
        face = ids[mask] - start
        bary = weights[mask]
        if projection.distance is not None:
            bary *= depth[face]
            bary /= bary.sum(axis=1, keepdims=True)
        u, v = np.einsum("ni,nij->nj", bary, uv[face]).T
        h, w = texture.shape[:2]
        col = np.rint(u.clip(0, 1) * (w - 1)).astype(int)
        row = np.rint((1 - v.clip(0, 1)) * (h - 1)).astype(int)
        pixels[mask] = texture[row, col] * shade[face]
    return Image.fromarray(pixels), visible, weights


def _scale(draw, projection, rect):
    if projection.distance is not None:
        return
    x, y, w, h = rect
    target = 90 / projection.scale * 1000
    decade = 10 ** np.floor(np.log10(target))
    length = next(
        multiplier * decade for multiplier in (5, 2, 1) if target >= multiplier * decade
    )
    x1, y1 = x + w - 15, y + h - 15
    x0 = x1 - length * projection.scale / 1000
    draw.line((x0, y1, x1, y1), fill=INK, width=2)
    draw.line((x0, y1 - 6, x0, y1 + 3), fill=INK)
    draw.line((x1, y1 - 6, x1, y1 + 3), fill=INK)
    _text(draw, ((x0 + x1) / 2, y1 - 7), f"{length:g} mm", 12, INK, "mb")


def _wire(draw, projection, mesh, color):
    order = np.array(((0, 1), (1, 2), (2, 0)))
    edges = np.unique(np.sort(mesh.faces[:, order].reshape(-1, 2), axis=1), axis=0)
    xy, _ = projection.transform(mesh.xyz)
    for line in xy[edges].reshape(-1, 4).tolist():
        draw.line(line, fill=color)


def _section_edges(vertices, tets):
    """Intersect current tetrahedra with the sensor-local Y=0 plane."""
    cells = vertices[tets]
    y = cells[..., 1]
    cells = cells[(y.min(1) <= 0) & (y.max(1) >= 0)]
    edges = cells[:, TET_EDGES]
    a, b = edges[:, :, 0], edges[:, :, 1]
    start, end = a[..., 1], b[..., 1]
    crosses = ((start <= 0) & (end >= 0)) | ((start >= 0) & (end <= 0))
    fraction = np.divide(
        -start, end - start, out=np.zeros_like(start), where=end != start
    )
    intersections = a + fraction[..., None] * (b - a)
    for xyz, mask in zip(intersections, crosses, strict=True):
        polygon = np.unique(xyz[mask], axis=0)
        if len(polygon) >= 3:
            delta = polygon - polygon.mean(0)
            yield polygon[np.argsort(np.arctan2(delta[:, 2], delta[:, 0]))]


def _area(draw, rect):
    x, y, w, h = rect
    draw.rounded_rectangle((x, y, x + w, y + h), radius=10, fill=FIELD, outline=GRID)


def _plot(draw, rect, points, limit, time, index, channels, unit):
    x, y, w, h = rect
    draw.rectangle((x, y, x + w, y + h), fill=FIELD, outline=GRID)
    draw.line((x, y + h / 2, x + w, y + h / 2), fill=GRID)
    timestamps = x + w * (time - time[0]) / max(float(time[-1] - time[0]), 1e-12)
    cursor = float(timestamps[index])
    draw.line((cursor, y, cursor, y + h), fill=MUTED)
    for component, (name, hue) in enumerate(zip(channels, AXES, strict=True)):
        heights = y + h / 2 - points[:, component] * h / (2 * limit)
        line = np.column_stack((timestamps, heights))[: index + 1].reshape(-1).tolist()
        if len(line) > 2:
            draw.line(line, fill=hue, width=2)
        height = float(heights[index])
        draw.ellipse((cursor - 3, height - 3, cursor + 3, height + 3), fill=hue)
        _text(
            draw,
            (x + 8 + component * w / 3, y - 20),
            f"{name} {points[index, component]:+.3g}",
            13,
            hue,
        )
    _text(draw, (x + w, y + h + 3), f"±{limit:.3g} {unit}", 12, MUTED, "rt")
    _text(draw, (x, y + h + 3), f"{time[0]:g} to {time[-1]:g} s", 12, MUTED, "lt")


def _bounds(low, high):
    return np.array(np.meshgrid(*zip(low, high, strict=True))).reshape(3, -1).T


def _extent(xyz):
    points = xyz.reshape(-1, 3)
    return _bounds(points.min(0), points.max(0))


def _force_arrow(draw, center, vector):
    """Center a linear-scale arrow on the cell, in supersampled screen pixels."""
    length = np.linalg.norm(vector)
    direction = vector / length
    head = min(14, 0.42 * length)
    tip = center + vector / 2
    neck = tip - head * direction
    wing = np.array((-direction[1], direction[0])) * head * 0.52
    color = "#fff5bc"
    draw.line(
        [tuple(center - vector / 2), tuple(neck + direction)],
        fill=color,
        width=min(5, max(1, round(length / 9))),
    )
    draw.polygon([tuple(tip), tuple(neck + wing), tuple(neck - wing)], fill=color)


class _SensorView:
    def __init__(self, report, data):
        self.report = report
        self.data = data
        self.rest = data.get("surface_rest_m")
        self.surface = data.get("surface_xyz_m")
        self.faces = data.get("surface_faces")
        self.positions = data.get("backend_xyz_m")
        self.tets = data.get("backend_tets")
        self.mount_parts = _mount_parts(report)
        self.tool = None
        self.tool_centers = None
        self.tool_rotations = None
        self.world_xyz = data.get("sensor_world_xyz_m")
        self.world_rotations = data.get("sensor_world_rotation")
        self.time = data["time_s"]
        self.bottom = None
        self.edges = None
        self.wrench_limits = None
        self.marker_gain = 1.0
        self.surface_extent = (
            _extent(self.surface) if self.surface is not None else None
        )
        self.surface_z_limit = None
        if self.surface is not None and self.rest is not None:
            self.surface_z_limit = max(
                float(np.abs(self.surface[..., 2] - self.rest[:, 2]).max()), 1e-7
            )
        self.physics_extent = (
            _extent(self.positions) if self.positions is not None else None
        )
        self.tool_extent = None
        points = data.get("contact_points_m")
        self.contact_extent = (
            _extent(points) if points is not None and len(points) else None
        )
        if self.rest is not None:
            self.bottom = np.isclose(self.rest[:, 2], self.rest[:, 2].min(), atol=1e-8)
        if self.tets is not None:
            self.edges = np.unique(
                np.sort(self.tets[:, TET_EDGES].reshape(-1, 2), axis=1), axis=0
            )
        if "contact_force_map_n" in data:
            force = data["contact_force_map_n"]
            self.z_peak = float(np.abs(force[..., 2]).max())
            self.xy_peak = float(np.linalg.norm(force[..., :2], axis=-1).max())
            # Keep the same crop for all frames, including before and after contact.
            rows, cols = np.nonzero(np.any(force != 0, axis=(0, 3)))
            ny, nx = force.shape[1:3]
            self.force_rows = (
                slice(max(0, rows.min() - 2), min(ny, rows.max() + 3))
                if rows.size
                else slice(0, ny)
            )
            self.force_cols = (
                slice(max(0, cols.min() - 2), min(nx, cols.max() + 3))
                if cols.size
                else slice(0, nx)
            )
        if "contact_wrench" in data:
            wrench = data["contact_wrench"]
            self.wrench_limits = (
                max(float(np.abs(wrench[:, :3]).max()), 1e-12),
                max(float(np.abs(wrench[:, 3:]).max()), 1e-12),
            )
        if "marker_disp_m" in data:
            extent = (
                np.ptp(self.rest[:, :2], axis=0).max()
                if self.rest is not None
                else 0.02
            )
            peak = np.linalg.norm(data["marker_disp_m"][..., :2], axis=-1).max()
            self.marker_gain = max(1.0, min(20.0, extent * 0.11 / max(peak, 1e-12)))

    def available(self, kind):
        required = {
            "physics": ("backend_xyz_m",),
            "surface": ("surface_xyz_m", "surface_faces"),
            "force": ("contact_force_map_n",),
            "wrench": ("contact_wrench",),
            "marker": ("marker_rest_m", "marker_xyz_m"),
            "contact": ("contact_offsets", "contact_points_m", "contact_forces_n"),
            "bond": ("surface_rest_m", "surface_xyz_m"),
        }
        backend = str(self.report.get("backend", ""))
        if kind == "physics" and "fem" in backend and self.tets is None:
            return False
        return all(key in self.data for key in required[kind])

    def set_tool(self, mesh, centers, rotations):
        self.tool = mesh
        self.tool_centers = centers
        self.tool_rotations = rotations
        self.tool_extent = _extent(
            mesh.xyz @ rotations.transpose((0, 2, 1)) + centers[:, None, :]
        )

    def tool_frame(self, index):
        return self.tool.moved(self.tool_centers[index], self.tool_rotations[index])

    def mesh_frame(self, index):
        return _Mesh(self.surface[index], self.faces, GEL)

    def _fit_cloud(self, *arrays):
        if self.rest is not None:
            arrays = (*arrays, self.rest)
        return np.concatenate(
            [_bounds(values.min(0), values.max(0)) for values in arrays if len(values)]
        )

    def _surface(self, canvas, draw, rect, index, view):
        mesh = self.mesh_frame(index)
        x, y, width, height = rect
        projection = _Projection(
            self._fit_cloud(self.surface_extent),
            (0, 0, width, height),
            _matrix(view),
            perspective=view == "perspective",
        )
        delta = None
        if self.surface_z_limit is not None:
            delta = mesh.xyz - self.rest
            fractions = delta[self.faces, 2].mean(axis=1) / self.surface_z_limit
            amount = np.abs(fractions[:, None])
            hues = np.where(fractions[:, None] < 0, (53, 147, 255), (255, 137, 59))
            mesh.color = np.array((151, 166, 173)) * (1 - amount) + hues * amount
        rendered, visible, weights = _render_scene(
            Image.new("RGB", (width, height), FIELD), projection, [mesh]
        )
        pixels = np.asarray(rendered).copy()
        wire = visible & (weights.min(axis=-1) < 0.018)
        pixels[wire] = (pixels[wire] * 0.6).astype(np.uint8)
        canvas.paste(Image.fromarray(pixels), (x, y))
        _scale(draw, projection, rect)
        if delta is not None:
            peak = np.linalg.norm(delta, axis=1).max() * 1000
            limit = self.surface_z_limit * 1000
            self._note(
                draw,
                rect,
                f"Mean ΔZ per face · Blue −{limit:.3f} mm · Orange +{limit:.3f} mm · Peak 3D {peak:.3f} mm",
            )

    def _physics(self, canvas, draw, rect, index, view):
        positions = self.positions[index]
        tool = self.tool_frame(index) if self.tool is not None else None
        bounds = [self.physics_extent]
        if self.tool_extent is not None:
            bounds.append(self.tool_extent)
        fit = self._fit_cloud(*bounds)
        projection = _Projection(
            fit, rect, _matrix(view), perspective=view == "perspective"
        )
        if self.tets is not None:
            if view == "section":
                for cell in _section_edges(positions, self.tets):
                    xy, _ = projection.transform(cell)
                    draw.polygon(
                        xy.reshape(-1).tolist(), fill="#27565c", outline="#7dd6cc"
                    )
                label = f"FEM   ·   Y = 0 mm section   ·   {len(self.tets):,} tetrahedra in volume"
            else:
                xy, _ = projection.transform(positions)
                for line in xy[self.edges].reshape(-1, 4).tolist():
                    draw.line(line, fill="#478e91")
                label = f"FEM   ·   {len(self.tets):,} tetrahedra   ·   {len(positions):,} nodes"
        else:
            visible = positions
            if view == "section":
                pitch = self.report.get("mechanics", {}).get("particle_spacing_m")
                if pitch is None:
                    pitch = self.report.get("contact", {}).get("particle_spacing_m")
                half_width = (
                    float(pitch) / 2
                    if pitch
                    else max(np.ptp(positions[:, 1]) / 40, 1e-5)
                )
                visible = positions[np.abs(positions[:, 1]) <= half_width]
                label = f"MPM   ·   |Y| ≤ {half_width * 1000:.3g} mm   ·   {len(visible):,} / {len(positions):,} particles"
            else:
                label = f"MPM   ·   {len(positions):,} particles"
            xy, _ = projection.transform(visible)
            pixels = np.rint(xy).astype(int)
            offsets = np.array(((0, 0), (1, 0), (0, 1), (1, 1)))
            draw.point(
                list(map(tuple, (pixels[:, None] + offsets).reshape(-1, 2))),
                fill="#a2f9e8",
            )
        if tool is not None and view == "section":
            cutter = trimesh.Trimesh(tool.xyz, tool.faces, process=False)
            section = cutter.section(plane_origin=(0, 0, 0), plane_normal=(0, 1, 0))
            if section is not None:
                for contour in section.discrete:
                    xy, _ = projection.transform(contour)
                    draw.line(xy.reshape(-1).tolist(), fill=AXES[2], width=2)
        elif tool is not None:
            _wire(draw, projection, tool, AXES[2])
        _scale(draw, projection, rect)
        self._note(draw, rect, label)

    def _force(self, canvas, draw, rect, index, view):
        field = self.data["contact_force_map_n"][index]
        ny, nx = field.shape[:2]
        sx, sy = self.report.get("gel", {}).get("size_m", (nx, ny))[:2]
        # Flip row order for screen coordinates. Vector lengths use one isotropic scale.
        force = field[self.force_rows, self.force_cols][::-1]
        rows, cols = force.shape[:2]
        x, y, w, h = rect
        scale = min((w - 36) / (cols * sx / nx), (h - 100) / (rows * sy / ny))
        width = round(scale * cols * sx / nx)
        height = round(scale * rows * sy / ny)
        left = x + (w - width) // 2
        top = y + (h - height) // 2
        dx, dy = width / cols, height / rows
        length = min(72, min(dx, dy) * 0.94)

        z = force[..., 2] / (self.z_peak or 1.0)
        shade = np.where(z[..., None] < 0, (45, 131, 225), (239, 131, 59))
        base = np.array((13, 27, 40))
        pixels = base + (shade - base) * np.abs(z[..., None])
        image = Image.fromarray(pixels.astype(np.uint8)).resize(
            (width, height), Image.Resampling.NEAREST
        )
        canvas.paste(image, (left, top))
        draw.rectangle((left - 1, top - 1, left + width, top + height), outline=GRID)

        # Draw on an enlarged transparent layer so small arrowheads remain legible.
        overlay = Image.new("RGBA", (2 * w, 2 * h))
        pen = ImageDraw.Draw(overlay)
        vectors = force[..., :2] * (length / (self.xy_peak or 1.0)) * (1, -1)
        for row, col in np.argwhere(np.linalg.norm(vectors, axis=-1) >= 0.5):
            center = np.array((left - x + (col + 0.5) * dx, top - y + (row + 0.5) * dy))
            _force_arrow(pen, center * 2, vectors[row, col] * 2)
        if self.xy_peak:
            _force_arrow(
                pen, np.array((2 * (w - 206) - length, 46)), np.array((2 * length, 0))
            )
        overlay = overlay.resize((w, h), Image.Resampling.LANCZOS)
        canvas.paste(overlay, (x, y), overlay)
        _text(
            draw,
            (x + 14, y + 22),
            f"Fz   ±{self.z_peak * 1000:.3g} mN/cell",
            15,
            INK,
            "lm",
        )
        _text(
            draw,
            (x + w - 14, y + 22),
            f"Fxy   {self.xy_peak * 1000:.3g} mN/cell",
            15,
            INK,
            "rm",
        )
        self._note(
            draw,
            rect,
            f"Blue −Z   ·   Orange +Z   ·   +X right, +Y up   ·   {cols} × {rows} of {nx} × {ny} cells",
        )

    def _wrench(self, canvas, draw, rect, index, view):
        x, y, w, h = rect
        values = self.data["contact_wrench"]
        height = h // 2 - 76
        for split, channels, unit in (
            (0, ("Fx", "Fy", "Fz"), "N"),
            (1, ("Mx", "My", "Mz"), "N m"),
        ):
            part = slice(split * 3, (split + 1) * 3)
            _plot(
                draw,
                (x + 16, y + 34 + split * h // 2, w - 32, height),
                values[:, part],
                self.wrench_limits[split],
                self.time,
                index,
                channels,
                unit,
            )
        ref = self.data.get("wrench_reference_m")
        if ref is not None:
            coords = ", ".join(f"{value * 1000:g}" for value in ref)
            self._note(draw, rect, f"Sensor reference ({coords}) mm")

    def _marker(self, canvas, draw, rect, index, view):
        start = self.data["marker_rest_m"]
        delta = self.data["marker_xyz_m"][index] - start
        end = start + delta * self.marker_gain
        projection = _Projection(self._fit_cloud(start, end), rect, TOP)
        a, _ = projection.transform(start)
        b, _ = projection.transform(end)
        for point, placed in zip(a, b, strict=True):
            x, y = placed
            draw.line((*point, *placed), fill="#6bc5cb", width=1)
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill="#a2f2e3")
        peak = np.linalg.norm(delta, axis=1).max() if len(delta) else 0.0
        self._note(
            draw,
            rect,
            f"+X right · +Y up · XY displacement ×{self.marker_gain:.2g}   ·   Peak 3D {peak * 1000:.3f} mm",
        )

    def _contact(self, canvas, draw, rect, index, view):
        a, b = self.data["contact_offsets"][index : index + 2]
        points = self.data["contact_points_m"][a:b]
        forces = self.data["contact_forces_n"][a:b]
        if self.rest is None and not len(points):
            self._note(draw, rect, "No contact samples")
            return
        fit = self._fit_cloud(
            self.contact_extent if self.contact_extent is not None else points
        )
        projection = _Projection(fit, rect, TOP)
        if self.rest is not None:
            bounds = self.rest[:, :2]
            corners = np.column_stack(
                (np.stack((bounds.min(0), bounds.max(0))), np.zeros(2))
            )
            xy, _ = projection.transform(corners)
            draw.rectangle((xy[0, 0], xy[1, 1], xy[1, 0], xy[0, 1]), outline=GRID)
        if len(points):
            xy, _ = projection.transform(points)
            norm = np.linalg.norm(forces, axis=1)
            strength = np.clip(norm / max(float(norm.max()), 1e-12), 0, 1)
            arrows = forces[:, :2] * (22, -22) / max(float(norm.max()), 1e-12)
            for point, vector, relative in zip(xy, arrows, strength, strict=True):
                x, y = point
                radius = 1.5 + 3.5 * relative
                draw.line((*point, *(point + vector)), fill=AXES[0], width=1)
                draw.ellipse(
                    (x - radius, y - radius, x + radius, y + radius), fill=AXES[2]
                )
        self._note(
            draw,
            rect,
            f"{len(points):,} samples · Radius ∝ |F| · Lines show XY force · +X right, +Y up",
        )

    def _bond(self, canvas, draw, rect, index, view):
        rest = self.rest[self.bottom]
        error = self.surface[index, self.bottom] - rest
        projection = _Projection(self._fit_cloud(rest), rect, TOP)
        xy, _ = projection.transform(rest)
        norm = np.linalg.norm(error, axis=1)
        peak = float(norm.max())
        for (x, y), relative in zip(xy, norm / max(peak, 1e-12), strict=True):
            r = 1.7 + 3.3 * relative
            draw.ellipse(
                (x - r, y - r, x + r, y + r),
                fill=AXES[0] if relative < 0.5 else AXES[2],
            )
        self._note(
            draw,
            rect,
            f"Basal surface samples · Peak 3D {peak * 1000:.3f} mm · Peak |ΔZ| {np.abs(error[:, 2]).max() * 1000:.3f} mm",
        )

    def _note(self, draw, rect, label):
        x, y, _, h = rect
        _text(draw, (x + 13, y + h - 8), label, 12, MUTED, "lb")

    def draw(self, canvas, draw, rect, kind, index, view):
        getattr(self, f"_{kind}")(canvas, draw, rect, index, view)


class PhysicsViews:
    """Render individually selectable views of an archived bench or grasp run.

    The finger mappings pair each saved local report with its state arrays.
    Frames are indexed by the sample index in the root state archive.
    """

    def __init__(
        self,
        report: dict,
        arrays: dict,
        fingers: dict[str, tuple[dict, dict]],
        view: str = "volume",
    ):
        if view not in PHYSICS_VIEWS:
            raise ValueError(f"Unknown view {view!r}")
        self.report = report
        self.arrays = arrays
        self.physics_kind = "surface" if view == "surface" else "physics"
        self.view = "perspective" if view in ("volume", "surface") else view
        self.fingers = {
            side: _SensorView(metadata, data)
            for side, (metadata, data) in fingers.items()
        }
        self.bench = None if fingers else _SensorView(report, arrays)
        self.local_views = list(self.fingers.values()) if fingers else [self.bench]
        if self.fingers and all(v.available("force") for v in self.local_views):
            # Match both the spatial window and the force scales across fingers.
            views = self.local_views
            limits = (max(v.z_peak for v in views), max(v.xy_peak for v in views))
            rows = slice(
                min(v.force_rows.start for v in views),
                max(v.force_rows.stop for v in views),
            )
            cols = slice(
                min(v.force_cols.start for v in views),
                max(v.force_cols.stop for v in views),
            )
            for sensor in views:
                sensor.z_peak, sensor.xy_peak = limits
                sensor.force_rows, sensor.force_cols = rows, cols
        self.time = arrays["time_s"]
        self.camera = arrays.get("camera_rgb")
        self.robot = self._load_robot()
        self.tool = _tool(report, arrays) if self.bench is not None else None
        self.table = None
        self.tool_rotations = None
        self.fixtures = []
        self.tool_centers = None
        self.scene_projection = None
        self.trajectory = arrays.get("object_xyz_m", arrays.get("indenter_center_m"))
        self.trajectory_peak = None
        if self.trajectory is not None:
            self.trajectory_peak = max(
                float(np.abs(self.trajectory - self.trajectory[0]).max() * 1000),
                1e-4,
            )
        if self.tool is not None:
            self.tool_centers = arrays["indenter_center_m"]
            self.tool_rotations = self._rotations("indenter_quat_wxyz")
            self.bench.set_tool(self.tool, self.tool_centers, self.tool_rotations)
        if fingers and self.trajectory is not None and report.get("object_size_m"):
            if "actor_mesh_0_vertices" in arrays:
                colors = {"OrangePad": (245, 110, 20), "GreenPad": (25, 166, 66)}
                colors.update(
                    {
                        name: material["srgb8"]
                        for name, material in report.get("actor_materials", {}).items()
                    }
                )
                self.tool = _Mesh(
                    arrays["actor_mesh_0_vertices"],
                    arrays["actor_mesh_0_faces"],
                    colors.get(report["actors"][0], STEEL),
                )
                for i, name in enumerate(report["actors"][1:], start=1):
                    mesh = _Mesh(
                        arrays[f"actor_mesh_{i}_vertices"],
                        arrays[f"actor_mesh_{i}_faces"],
                        colors.get(name, (149, 154, 165)),
                    )
                    self.fixtures.append((mesh, arrays["actor_world"][:, i]))
            else:
                self.tool = _box(report["object_size_m"], (0, 0, 0), STEEL)
            self.tool_centers = self.trajectory
            self.tool_rotations = self._rotations("object_quat_wxyz")
            for sensor in self.fingers.values():
                if sensor.world_xyz is None or sensor.world_rotations is None:
                    continue
                inverse = sensor.world_rotations.transpose((0, 2, 1))
                centers = np.einsum(
                    "fij,fj->fi", inverse, self.tool_centers - sensor.world_xyz
                )
                sensor.set_tool(self.tool, centers, inverse @ self.tool_rotations)

        if self.bench and self.bench.mount_parts and self.tool is not None:
            housing = report.get("housing")
            if housing and "size_m" in housing and "center_m" in housing:
                span = max(housing["size_m"])
                center_z = housing["center_m"][2] - housing["size_m"][2] / 2 - span / 8
                self.table = _box(
                    (8 * span, 8 * span, span / 4), (0, 0, center_z), (100, 94, 83)
                )
        if "actor_mesh_plate_rgb" in arrays:
            self.table = _Mesh(
                arrays["actor_mesh_plate_vertices"],
                arrays["actor_mesh_plate_faces"],
                (255, 255, 255),
                arrays["actor_mesh_plate_uv"],
                arrays["actor_mesh_plate_rgb"],
            )
        elif self.fingers and self.robot:
            self.table = _box((2.2, 2.2, 0.025), (0, 0, -0.0125), (100, 94, 83))

    def _rotations(self, key):
        values = self.arrays.get(key)
        if values is None:
            return np.broadcast_to(np.eye(3), (len(self.time), 3, 3))
        return _rotation(values)

    def _load_robot(self):
        needed = (
            "robot_link_xyz_m",
            "robot_link_quat_wxyz",
            "robot_mesh_vertices_m",
            "robot_mesh_faces",
            "robot_mesh_face_link",
            "robot_mesh_face_rgba",
        )
        if not self.fingers or any(key not in self.arrays for key in needed):
            return []
        centers, quaternions, vertices, faces, face_link, rgba = (
            self.arrays[key] for key in needed
        )
        colors = np.clip(255 * rgba[:, :3], 0, 255).astype(np.uint8)
        rotations = _rotation(quaternions.reshape(-1, 4)).reshape(
            (*centers.shape[:2], 3, 3)
        )
        links = []
        names = self.arrays.get("robot_link_names", np.full(centers.shape[1], ""))
        for index in np.unique(face_link):
            chosen = face_link == index
            link_faces = faces[chosen]
            link_colors = colors[chosen]
            parts = []
            for hue in np.unique(link_colors, axis=0):
                selected = link_faces[(link_colors == hue).all(axis=1)]
                indices, compact = np.unique(selected, return_inverse=True)
                part = trimesh.Trimesh(
                    vertices[indices],
                    compact.reshape(-1, 3),
                )
                limit = max(180, int(22000 * len(selected) / len(faces)))
                if len(selected) > limit:
                    part = part.simplify_quadric_decimation(face_count=limit)
                parts.append(_mesh(part, hue))
            links.append((names[index], parts, centers[:, index], rotations[:, index]))
        return links

    def _scene_ready(self):
        if self.fingers:
            return (
                bool(self.robot)
                and self.tool is not None
                and all(
                    sensor.available("surface")
                    and sensor.world_xyz is not None
                    and sensor.world_rotations is not None
                    for sensor in self.fingers.values()
                )
            )
        return self.tool is not None and self.bench.available("surface")

    def available(self) -> list[str]:
        """List views supported by the archived fields."""
        kinds = []
        for kind in (*DEFAULT_KINDS, *DEBUG_KINDS):
            if kind == "scene":
                ready = self.camera is not None or self._scene_ready()
            elif kind == "trajectory":
                ready = self.trajectory is not None
            else:
                target = self.physics_kind if kind == "physics" else kind
                ready = all(sensor.available(target) for sensor in self.local_views)
            if ready:
                kinds.append(kind)
        return kinds

    def _scene_meshes(self, index):
        local = [self.tool.moved(self.tool_centers[index], self.tool_rotations[index])]
        if self.bench is not None:
            local.extend([*self.bench.mount_parts, self.bench.mesh_frame(index)])
            return local, []
        arm = [
            mesh.moved(world[index, :3, 3], world[index, :3, :3])
            for mesh, world in self.fixtures
        ]
        for name, parts, centers, orientation in self.robot:
            target = local if name in ("hand", "left_finger", "right_finger") else arm
            target.extend(
                part.moved(centers[index], orientation[index]) for part in parts
            )
        for sensor in self.fingers.values():
            center = sensor.world_xyz[index]
            rotation = sensor.world_rotations[index]
            for part in (*sensor.mount_parts, sensor.mesh_frame(index)):
                local.append(part.moved(center, rotation))
        return local, arm

    def _scene(self, image, draw, rect, index):
        if self.camera is not None and (
            self.view == "perspective" or not self._scene_ready()
        ):
            photographed = Image.fromarray(
                np.asarray(self.camera[index], dtype=np.uint8)
            ).convert("RGB")
            photographed.thumbnail((rect[2], rect[3]), Image.Resampling.LANCZOS)
            image.paste(
                photographed,
                (
                    rect[0] + (rect[2] - photographed.width) // 2,
                    rect[1] + (rect[3] - photographed.height) // 2,
                ),
            )
            _text(draw, (rect[0] + 10, rect[1] + 10), "Recorded Genesis camera", 14)
            return
        local, arm = self._scene_meshes(index)
        meshes = [*local, *arm]
        if self.scene_projection is None:
            extrema = []
            if self.bench is not None:
                extrema.extend(
                    self.bench.rest if self.bench.rest is not None else meshes[-1].xyz
                )
                for part in self.bench.mount_parts:
                    extrema.extend(part.xyz)
            else:
                for _, parts, centers, rotations in self.robot:
                    corners = _extent(np.concatenate([part.xyz for part in parts]))
                    positions = corners @ rotations.transpose((0, 2, 1))
                    extrema.extend((positions + centers[:, None, :]).reshape(-1, 3))
            for mesh, world in self.fixtures:
                extrema.extend(mesh.moved(world[0, :3, 3], world[0, :3, :3]).xyz)
            max_tool = np.linalg.norm(self.tool.xyz, axis=1).max()
            extrema.extend(
                _bounds(
                    self.tool_centers.min(0) - max_tool,
                    self.tool_centers.max(0) + max_tool,
                )
            )
            self.scene_projection = _Projection(
                np.array(extrema),
                (0, 0, rect[2], rect[3]),
                _matrix(self.view, bool(self.fingers)),
                perspective=self.view == "perspective",
            )
        if self.table is not None:
            meshes.insert(0, self.table)
        plot = Image.new("RGB", (rect[2], rect[3]), FIELD)
        scene, _, _ = _render_scene(plot, self.scene_projection, meshes)
        image.paste(scene, rect[:2])
        if arm and self.view == "perspective":
            self._scene_detail(image, draw, rect, local)
        _scale(draw, self.scene_projection, rect)
        angle = {
            "perspective": "Perspective",
            "top": "Top orthographic",
            "side": "Side orthographic",
            "section": "Side orthographic",
        }[self.view]
        _text(
            draw,
            (rect[0] + 12, rect[1] + rect[3] - 9),
            f"Saved geometry and poses   ·   {angle} view",
            13,
            INK,
            "lb",
        )

    def _scene_detail(self, image, draw, rect, meshes):
        x, y, width, _ = rect
        inset_w, inset_h = 232, 210
        inset = (x + width - inset_w - 12, y + 12, inset_w, inset_h)
        projection = _Projection(
            np.concatenate([mesh.xyz for mesh in meshes]),
            (0, 0, inset_w, inset_h),
            _matrix(self.view, True),
        )
        plot = Image.new("RGB", (inset_w, inset_h), FIELD)
        ready, _, _ = _render_scene(plot, projection, meshes)
        image.paste(ready, inset[:2])
        draw.rectangle(
            (inset[0], inset[1], inset[0] + inset_w, inset[1] + inset_h), outline=GRID
        )
        _text(draw, (inset[0] + 8, inset[1] + 7), "Gripper detail", 12)
        _scale(draw, projection, inset)

    def _trajectory(self, draw, rect, index):
        x, y, w, h = rect
        label = "Object" if self.fingers else "Indenter"
        position = self.trajectory[index] * 1000
        _text(
            draw,
            (x + 16, y + 15),
            f"{label} center   ·   X {position[0]:.3f} · Y {position[1]:.3f} · Z {position[2]:.3f} mm",
            16,
        )
        displacement = (self.trajectory - self.trajectory[0]) * 1000
        target = self.arrays.get("indenter_target_center_m")
        goal = (target - self.trajectory[0]) * 1000 if target is not None else None
        limit = (
            self.trajectory_peak
            if goal is None
            else max(self.trajectory_peak, float(np.max(np.abs(goal))))
        )
        chart = (x + 17, y + 76, w - 34, h - 162)
        _plot(
            draw,
            chart,
            displacement,
            limit,
            self.time,
            index,
            ("ΔX", "ΔY", "ΔZ"),
            "mm",
        )
        note = "Displacement relative to the first recorded sample"
        if goal is not None:
            left, top, width, height = chart
            times = left + width * (self.time - self.time[0]) / max(
                self.time[-1] - self.time[0], 1e-12
            )
            for j, hue in enumerate(AXES):
                for t, v in zip(times[: index + 1], goal[: index + 1, j], strict=True):
                    py = top + height / 2 - v * height / (2 * limit)
                    draw.ellipse((t - 2, py - 2, t + 2, py + 2), outline=hue)
            note = "Line: actual    ·    Circles: target    ·    ΔXYZ from frame 0"
        if "indenter_target_quat_wxyz" in self.arrays:

            def yaw(key):
                matrix = _rotation(self.arrays[key][index])
                return np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0]))

            _text(
                draw,
                (x + 16, y + h - 52),
                f"Yaw    {yaw('indenter_quat_wxyz'):+.2f}° actual    /    {yaw('indenter_target_quat_wxyz'):+.2f}° target",
                16,
            )
        _text(
            draw,
            (x + 16, y + h - 8),
            note,
            13,
            MUTED,
            "lb",
        )

    def frame(self, kind: str, index: int) -> Image.Image:
        """Render one archived sample as an RGB image."""
        if kind not in self.available():
            raise ValueError(f"{kind!r} view is unavailable in this archive")
        if not 0 <= index < len(self.time):
            raise IndexError(f"Frame {index} outside the archive")
        if kind == "physics":
            kind = self.physics_kind
        width = WIDTH if not self.fingers or kind in ("scene", "trajectory") else 1200
        image = Image.new("RGB", (width, HEIGHT), BG)
        draw = ImageDraw.Draw(image)
        _text(draw, (21, 13), KIND_LABELS[kind], 26)
        sample = f"t = {float(self.time[index]):.3f} s"
        actions = self.arrays.get("action_name")
        if actions is not None:
            action = str(actions[index]).replace("_", " ")
            sample = f"{action}  ·  {sample}"
        _text(
            draw,
            (width - 21, 22),
            sample,
            16,
            MUTED,
            "rm",
        )
        rect = (18, 57, width - 36, HEIGHT - 74)
        if kind in ("scene", "trajectory") or not self.fingers:
            _area(draw, rect)
            if kind == "scene":
                self._scene(image, draw, rect, index)
            elif kind == "trajectory":
                self._trajectory(draw, rect, index)
            else:
                self.bench.draw(image, draw, rect, kind, index, self.view)
            return image

        x, y, w, h = rect
        gap = 14
        panel_w = (w - (len(self.fingers) - 1) * gap) // len(self.fingers)
        for column, (side, sensor) in enumerate(self.fingers.items()):
            left = x + column * (panel_w + gap)
            _text(draw, (left + 8, y), f"{side.title()} finger", 17, MUTED)
            panel = (left, y + 26, panel_w, h - 26)
            _area(draw, panel)
            sensor.draw(image, draw, panel, kind, index, self.view)
        return image
