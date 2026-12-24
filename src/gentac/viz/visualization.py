"""Render diagnostics, surface geometry, and material textures from a saved run."""

import json
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib import colormaps
from matplotlib.animation import FFMpegWriter
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.tri import LinearTriInterpolator, Triangulation
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
from mpl_toolkits.mplot3d.axes3d import Axes3D
from PIL import Image

from ..rendering.shadow import rasterize
from ..sensors.markers import contact_face_mask


def _texture_rgba(
    xyz: np.ndarray,
    triangles: np.ndarray,
    uv: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    image: np.ndarray | None,
) -> np.ndarray:
    mesh = Triangulation(*xyz[:, :2].T, triangles)
    try:
        u, v = [LinearTriInterpolator(mesh, values)(gx, gy) for values in uv.T]
    except RuntimeError:
        # The texture grid stores sample centers in sensor millimeters.
        origin = np.array([gx[0, 0], gy[0, 0]])
        spacing = np.array([gx[0, 1] - origin[0], gy[1, 0] - origin[1]])
        pixel_xy = (xyz[:, :2] - origin) / spacing + 0.5
        height, width = gx.shape
        face, weights = rasterize(pixel_xy, triangles, xyz[:, 2], width, height)
        mask = face < 0
        pixel_uv = np.zeros((*gx.shape, 2))
        pixel_uv[~mask] = np.einsum(
            "ni,nij->nj", weights[~mask], uv[triangles[face[~mask]]]
        )
        u, v = np.moveaxis(pixel_uv, -1, 0)
    else:
        mask = np.ma.getmaskarray(u)
        u, v = u.filled(0), v.filled(0)
    u, v = np.clip(u, 0, 1), np.clip(v, 0, 1)
    if image is None:
        rgb = np.full((*u.shape, 3), 184, dtype=np.uint8)
    else:
        row = np.minimum(((1 - v) * image.shape[0]).astype(int), image.shape[0] - 1)
        col = np.minimum((u * image.shape[1]).astype(int), image.shape[1] - 1)
        rgb = image[row, col]
    return np.dstack((rgb, np.where(mask, 0, 255))).astype(np.uint8)


def _write_video(
    fig: Figure, path: Path, count: int, draw: Callable[[int], None]
) -> None:
    writer = FFMpegWriter(
        fps=10,
        codec="libx264",
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    with writer.saving(fig, str(path), dpi=100):
        for sample in range(count):
            draw(sample)
            writer.grab_frame()
        for _ in range(13):
            writer.grab_frame()


def _contact_faces(rest: np.ndarray, faces: np.ndarray) -> np.ndarray:
    selected = contact_face_mask(rest, faces)
    if not selected.any():
        raise ValueError("The saved run has no upper contact face")
    return selected


def _wire_rotations(state: np.lib.npyio.NpzFile) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    if "indenter_quat_wxyz" in state:
        return Rotation.from_quat(
            state["indenter_quat_wxyz"][:, [1, 2, 3, 0]]
        ).as_matrix()
    return np.broadcast_to(np.eye(3), (len(state["step"]), 3, 3))


def _indenter_wire(
    state: np.lib.npyio.NpzFile,
) -> tuple[str, np.ndarray | None, tuple[np.ndarray, ...] | None]:
    shape = str(state["indenter_shape"]) if "indenter_shape" in state else "sphere"
    if "indenter_center_m" not in state:
        return shape, None, None
    centers = state["indenter_center_m"] * 1000
    if "indenter_vertices_m" in state:
        import trimesh

        mesh = trimesh.Trimesh(
            state["indenter_vertices_m"] * 1000, state["indenter_faces"], process=False
        )
        # Keep curved contours, discard coplanar cap diagonals.
        edges = mesh.face_adjacency_edges[mesh.face_adjacency_angles > 1e-5]
        segments = mesh.vertices[edges]
    elif shape == "box":
        half = state["indenter_size_m"] * 500
        corners = half * np.array(
            [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
        )
        segments = [
            [a, b]
            for index, a in enumerate(corners)
            for b in corners[index + 1 :]
            if np.count_nonzero(a != b) == 1
        ]
    elif shape in ("sphere", "cylinder"):
        radius = float(state["indenter_radius_m"]) * 1000
        angle = np.linspace(0, 2 * np.pi, 49)
        unit_circle = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
        if shape == "sphere":
            latitudes = np.linspace(-np.pi / 2, np.pi / 2, 9)[1:-1]
            segments = [
                np.column_stack(
                    (
                        radius * np.cos(phi) * unit_circle,
                        np.full(len(angle), radius * np.sin(phi)),
                    )
                )
                for phi in latitudes
            ]
            for theta in angle[::8][:-1]:
                segments.append(
                    radius
                    * np.column_stack(
                        (
                            np.cos(theta) * np.cos(angle),
                            np.sin(theta) * np.cos(angle),
                            np.sin(angle),
                        )
                    )
                )
        else:
            half_height = float(state["indenter_height_m"]) * 500
            segments = [
                np.column_stack((radius * unit_circle, np.full(len(angle), z)))
                for z in (-half_height, half_height)
            ]
            segments.extend(
                np.stack((segments[0][i], segments[1][i])) for i in range(0, 48, 6)
            )
    else:
        raise ValueError(f"Unsupported saved indenter shape {shape!r}")
    return shape, centers, tuple(np.asarray(segment) for segment in segments)


def plot_run(
    run_dir: Path,
    *,
    frame: int = -1,
    texture: Path | None = None,
    video: bool = False,
    camera_texture: bool = False,
    overwrite: bool = False,
) -> Path:
    """Write plots for a sampled frame and return their new output directory."""
    with np.load(run_dir / "state.npz", allow_pickle=False) as state:
        rest = state["surface_rest_m"] * 1000
        surface = state["surface_xyz_m"] * 1000
        faces = state["surface_faces"]
        time = state["time_s"]
        steps = state["step"]
        markers = state["marker_xyz_m"] * 1000
        displacement = state["marker_disp_m"] * 1000
        overlap = state["surface_overlap_m"] * 1000
        shape, centers, wire = _indenter_wire(state)
        rotations = _wire_rotations(state)
        tactile = state.get("tactile_rgb") if texture is None else None
        camera_rgb = None
        if camera_texture:
            if "camera_rgb" not in state:
                raise ValueError(
                    "This run has no Genesis RGB frames. Rerun run_indentation.py with --camera."
                )
            camera_rgb = state["camera_rgb"]
            if (
                camera_rgb.ndim != 4
                or camera_rgb.shape[-1] != 3
                or len(camera_rgb) != len(time)
            ):
                raise ValueError(
                    "Genesis RGB frames do not match the saved simulation samples"
                )

    if (video or camera_texture) and not FFMpegWriter.isAvailable():
        raise RuntimeError("MP4 export requires ffmpeg on PATH")
    index = range(len(time))[frame]
    is_top = _contact_faces(rest, faces)
    top_faces = faces[is_top]
    vertices, triangles = np.unique(top_faces, return_inverse=True)
    triangles = triangles.reshape(-1, 3)
    rest_xy = rest[vertices, :2]
    current = surface[index]
    xy = current[vertices, :2]
    down = rest[vertices, 2] - surface[:, vertices, 2]
    rest_markers = markers[0]
    image = None
    if texture is not None:
        with Image.open(texture) as source:
            image = np.asarray(source.convert("RGB"))

    out = run_dir / f"plots-step-{steps[index]:06d}"
    out.mkdir(exist_ok=overwrite)
    title = f"Step {steps[index]} · {time[index]:.3f} s"

    fig = Figure(figsize=(10, 7), layout="constrained")
    FigureCanvasAgg(fig)
    fig.suptitle(title)
    curves, field, vectors, traces = fig.subplots(2, 2).ravel()
    curves.plot(time, down.max(axis=1), label="Peak surface depression")
    curves.plot(
        time,
        np.linalg.norm(displacement[:, :, :2], axis=2).max(axis=1),
        label="Peak in-plane marker motion",
    )
    curves.plot(time, overlap, label=f"{shape.capitalize()} overlap")
    curves.axvline(time[index], color="0.5", linestyle=":")
    curves.set(xlabel="Time (s)", ylabel="Distance (mm)")
    curves.legend(fontsize="small")
    colors = field.tripcolor(*rest_xy.T, triangles, down[index], shading="gouraud")
    fig.colorbar(colors, ax=field, label="Depression (mm)")
    field.set_title("Surface depression in rest coordinates")
    vectors.quiver(
        *rest_markers[:, :2].T,
        *displacement[index, :, :2].T,
        angles="xy",
        scale_units="xy",
        scale=0.05,
        color="tab:blue",
    )
    vectors.scatter(*rest_markers[:, :2].T, s=4, color="0.3")
    vectors.set_title("In-plane marker motion (arrows 20×)")
    traces.plot(
        time, markers[:, :, 2] - rest_markers[:, 2], alpha=0.25, color="tab:blue"
    )
    traces.axvline(time[index], color="0.5", linestyle=":")
    traces.set(xlabel="Time (s)", ylabel="Marker ΔZ (mm)", title="Marker trajectories")
    for axis in (field, vectors):
        axis.set(xlabel="X (mm)", ylabel="Y (mm)", aspect="equal")
    fig.savefig(out / "diagnostics.png", dpi=160)

    fig = Figure(figsize=(12.8, 7.2), facecolor="white")
    FigureCanvasAgg(fig)
    view = fig.add_axes(
        (0.02, 0.10, 0.53, 0.72), projection="3d", computed_zorder=False
    )
    plan = fig.add_axes((0.57, 0.20, 0.34, 0.57))
    colorbar = fig.add_axes((0.93, 0.22, 0.014, 0.54))
    fig.suptitle(
        f"GenTac | {shape.capitalize()} indentation",
        x=0.055,
        y=0.95,
        ha="left",
        fontsize=24,
        fontweight="bold",
    )
    caption = fig.text(0.055, 0.875, "", fontsize=12)
    fig.text(0.57, 0.10, "Arrows show in-plane displacement at 20× scale.", fontsize=10)
    norm = Normalize(min(0.0, float(down.min())), max(1e-6, float(down.max())))
    cmap = colormaps["magma"]
    fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap),
        cax=colorbar,
        label="Downward displacement (mm)",
    )
    lower = surface.min(axis=(0, 1))
    upper = surface.max(axis=(0, 1))
    if wire is not None and centers is not None:
        wire_points = np.concatenate(wire)
        lower = np.minimum(lower, wire_points.min(axis=0) + centers.min(axis=0))
        upper = np.maximum(upper, wire_points.max(axis=0) + centers.max(axis=0))
    lower -= 0.04 * (upper - lower)
    upper += 0.04 * (upper - lower)

    def draw(sample: int) -> None:
        view.clear()
        plan.clear()
        caption.set_text(f"Step {steps[sample]} · Simulation time {time[sample]:.3f} s")
        points = surface[sample]
        current_markers = markers[sample]
        colors = cmap(norm(down[sample, triangles].mean(axis=1)))
        view.add_collection3d(
            Poly3DCollection(
                points[faces[~is_top]],
                facecolors="#a7b0bd",
                edgecolors="none",
                zorder=1,
            )
        )
        view.add_collection3d(
            Poly3DCollection(
                points[top_faces], facecolors=colors, edgecolors="none", zorder=2
            )
        )
        view.scatter(*current_markers.T, c="#59f1eb", s=9, depthshade=False, zorder=3)
        if wire is not None and centers is not None:
            view.add_collection3d(
                Line3DCollection(
                    [
                        segment @ rotations[sample].T + centers[sample]
                        for segment in wire
                    ],
                    colors="#2689c7",
                    linewidths=0.8,
                    zorder=4,
                )
            )
        view.set(
            xlim=(lower[0], upper[0]),
            ylim=(lower[1], upper[1]),
            zlim=(lower[2], upper[2]),
            title="Deformed gel and indenter",
        )
        view.set_box_aspect(upper - lower)
        view.view_init(elev=27, azim=-57)
        view.set_axis_off()

        plan.add_collection(
            PolyCollection(points[top_faces, :2], facecolors=colors, edgecolors="none")
        )
        plan.quiver(
            *rest_markers[:, :2].T,
            *(20 * displacement[sample, :, :2]).T,
            angles="xy",
            scale_units="xy",
            scale=1,
            units="xy",
            width=0.10,
            color="#59f1eb",
        )
        plan.scatter(*current_markers[:, :2].T, s=8, color="#59f1eb")
        plan.set(
            xlim=(lower[0], upper[0]),
            ylim=(lower[1], upper[1]),
            xlabel="X (mm)",
            ylabel="Y (mm)",
            aspect="equal",
            title="Top view and marker motion",
        )

    draw(index)
    fig.savefig(out / "simulation.png", dpi=100)
    if video:
        _write_video(fig, out / "indentation.mp4", len(time), draw)

    fig = Figure(figsize=(10, 5), layout="constrained")
    FigureCanvasAgg(fig)
    fig.suptitle(title)
    lower = np.minimum(rest_xy.min(axis=0), xy.min(axis=0))
    upper = np.maximum(rest_xy.max(axis=0), xy.max(axis=0))
    extent = (lower[0], upper[0], lower[1], upper[1])
    size = 600
    pixel = (np.arange(size) + 0.5) / size
    gx, gy = np.meshgrid(*(lower[i] + pixel * (upper[i] - lower[i]) for i in range(2)))
    uv = (rest_xy - rest_xy.min(axis=0)) / np.ptp(rest_xy, axis=0)
    for axis, coords, label in zip(
        fig.subplots(1, 2),
        (rest[vertices], current[vertices]),
        ("Rest", "Deformed"),
        strict=True,
    ):
        if tactile is not None:
            axis.imshow(tactile[0 if label == "Rest" else index])
            axis.set_title(f"{label} · Tactile camera RGB")
            axis.set_axis_off()
            continue
        rgba = _texture_rgba(coords, triangles, uv, gx, gy, image)
        axis.imshow(rgba, extent=extent, origin="lower")
        axis.set(xlabel="X (mm)", ylabel="Y (mm)", title=label, aspect="equal")
    fig.savefig(out / "texture.png", dpi=160)
    if camera_rgb is not None:
        fig = Figure(figsize=(12.8, 7.2), facecolor="#f7f9fa")
        FigureCanvasAgg(fig)
        fig.suptitle(
            f"GenTac | {shape.capitalize()} indentation",
            x=0.052,
            y=0.95,
            ha="left",
            fontsize=22,
            fontweight="bold",
        )
        caption = fig.text(0.052, 0.875, "", fontsize=11, color="#435463")
        cam = fig.add_axes((0.05, 0.13, 0.50, 0.67))
        plan = fig.add_axes((0.61, 0.15, 0.34, 0.60))
        cam.set_title("Genesis scene camera", pad=12)
        cam.axis("off")
        camera_image = cam.imshow(camera_rgb[0])
        if tactile is not None:
            plan.set_title("Tactile camera · RGB")
            plan.set_axis_off()
            texture_view = plan.imshow(tactile[0])
        else:
            plan.set_title("Deformed material texture", pad=12)
            fig.text(
                0.61,
                0.055,
                "Orange dots: surface markers at true displacement scale.",
                fontsize=9,
                color="#435463",
            )

            # Keep the same close-up bounds for every frame.
            center = rest_xy.mean(axis=0)
            half_span = min(4.8, float(np.ptp(rest_xy, axis=0).min()) * 0.48)
            pixel = (np.arange(600) + 0.5) / 600
            gx, gy = np.meshgrid(*(x + (2 * pixel - 1) * half_span for x in center))
            left, bottom = center - half_span
            right, top = center + half_span
            plan.set(
                xlim=(left, right),
                ylim=(bottom, top),
                xlabel="X (mm)",
                ylabel="Y (mm)",
                aspect="equal",
            )
            texture_view = plan.imshow(
                np.zeros((600, 600, 4), dtype=np.uint8),
                extent=(left, right, bottom, top),
                origin="lower",
            )
            dots = plan.scatter(
                [], [], s=18, color="#ef8042", edgecolor="#612812", linewidth=0.4
            )
        marker_motion = np.linalg.norm(displacement[..., :2], axis=-1).max(axis=1)

        def draw_camera(sample: int) -> None:
            camera_image.set_data(camera_rgb[sample])
            if tactile is not None:
                texture_view.set_data(tactile[sample])
            else:
                texture_view.set_data(
                    _texture_rgba(
                        surface[sample, vertices], triangles, uv, gx, gy, image
                    )
                )
                dots.set_offsets(markers[sample, :, :2])
            caption.set_text(
                f"Step {steps[sample]} · Simulation time {time[sample]:.3f} s"
                f" · Max marker XY motion {marker_motion[sample]:.3f} mm"
            )

        _write_video(fig, out / "genesis-and-texture.mp4", len(time), draw_camera)
        draw_camera(index)
        fig.savefig(out / "genesis-and-texture.png", dpi=100)
    return out


def _draw_sensor_panels(
    path: Path,
    steps: np.ndarray,
    time: np.ndarray,
    texture_view: Axes,
    geometry_view: Axes3D,
    motion_view: Axes,
    image: np.ndarray | None,
    *,
    label: str = "",
) -> Callable[[int], None]:
    with np.load(path, allow_pickle=False) as state:
        if not (
            np.array_equal(state["step"], steps)
            and np.array_equal(state["time_s"], time)
        ):
            raise ValueError(
                f"Sensor samples do not match the camera timeline in {path}"
            )
        rest = state["surface_rest_m"] * 1000
        surface = state["surface_xyz_m"] * 1000
        faces = state["surface_faces"]
        markers = state["marker_xyz_m"] * 1000
        displacement = state["marker_disp_m"] * 1000
        rest_markers = (
            state["marker_rest_m"] * 1000
            if "marker_rest_m" in state
            else markers[0] - displacement[0]
        )
        _, centers, wire = _indenter_wire(state)
        rotations = _wire_rotations(state)
        wrench = state.get("contact_wrench")
        tactile = state.get("tactile_rgb") if image is None else None
        show_difference = "contact_surface_basis" in state

    on_top = _contact_faces(rest, faces)
    top_faces = faces[on_top]
    vertices, triangles = np.unique(top_faces, return_inverse=True)
    triangles = triangles.reshape(-1, 3)
    lower = surface[:, vertices, :2].min(axis=(0, 1))
    upper = surface[:, vertices, :2].max(axis=(0, 1))
    padding = (upper - lower) * 0.04
    lower -= padding
    upper += padding
    prefix = f"{label} · " if label else ""
    if tactile is not None:
        if tactile.ndim != 4 or tactile.shape[-1] != 3 or len(tactile) != len(steps):
            raise ValueError(f"Invalid internal camera recording in {path}")

        def camera_panel(index: int) -> np.ndarray:
            if not show_difference:
                return tactile[index]
            delta = tactile[index].astype(np.int16) - tactile[0]
            difference = np.clip(128 + 3 * delta, 0, 255).astype(np.uint8)
            return np.concatenate((tactile[index], difference), axis=1)

        texture_artist = texture_view.imshow(
            camera_panel(0), origin="upper", interpolation="bilinear"
        )
        caption = "RGB  |  ΔRGB ×3" if show_difference else "Tactile camera · RGB"
        texture_view.set_title(f"{prefix}{caption}")
        texture_view.set_axis_off()
    else:
        rest_xy = rest[vertices, :2]
        uv = (rest_xy - rest_xy.min(axis=0)) / np.ptp(rest_xy, axis=0)
        extent = (lower[0], upper[0], lower[1], upper[1])
        size = 384
        pixels = (np.arange(size) + 0.5) / size
        gx, gy = np.meshgrid(
            *(lower[i] + pixels * (upper[i] - lower[i]) for i in range(2))
        )
        texture_artist = texture_view.imshow(
            np.zeros((size, size, 4), dtype=np.uint8),
            extent=extent,
            origin="lower",
        )
        texture_view.set(
            title=f"{prefix}Material view (diagnostic)",
            xlabel="X (mm)",
            ylabel="Y (mm)",
        )
        texture_markers = texture_view.scatter(
            *markers[0, :, :2].T,
            s=8,
            color="#ef8042",
            edgecolor="#612812",
            linewidth=0.4,
        )

    down = rest[vertices, 2] - surface[:, vertices, 2]
    norm = Normalize(min(0.0, float(down.min())), max(1e-6, float(down.max())))
    face_colors = colormaps["magma"](norm(down[:, triangles].mean(axis=-1)))
    surface_lower = surface.min(axis=(0, 1))
    surface_upper = surface.max(axis=(0, 1))
    if wire is not None and centers is not None:
        wire_points = np.concatenate(wire)
        surface_lower = np.minimum(
            surface_lower, wire_points.min(axis=0) + centers.min(axis=0)
        )
        surface_upper = np.maximum(
            surface_upper, wire_points.max(axis=0) + centers.max(axis=0)
        )
    padding_3d = np.maximum((surface_upper - surface_lower) * 0.04, 0.01)
    surface_lower -= padding_3d
    surface_upper += padding_3d
    geometry_view.set(
        title=f"{prefix}3D gel surface",
        xlim=(surface_lower[0], surface_upper[0]),
        ylim=(surface_lower[1], surface_upper[1]),
        zlim=(surface_lower[2], surface_upper[2]),
    )
    geometry_view.set_box_aspect(surface_upper - surface_lower)
    geometry_view.view_init(elev=27, azim=-57)
    geometry_view.set_axis_off()
    sides = Poly3DCollection(
        surface[0, faces[~on_top]], facecolors="#a7b0bd", edgecolors="none", zorder=1
    )
    top = Poly3DCollection(
        surface[0, top_faces], facecolors=face_colors[0], edgecolors="none", zorder=2
    )
    geometry_view.add_collection3d(sides)
    geometry_view.add_collection3d(top)
    (geometry_markers,) = geometry_view.plot(
        *markers[0].T,
        linestyle="none",
        marker=".",
        markersize=2,
        color="#59f1eb",
        zorder=3,
    )
    indenter_artist = None
    if wire is not None and centers is not None:
        indenter_artist = Line3DCollection(
            [segment @ rotations[0].T + centers[0] for segment in wire],
            colors="#2689c7",
            linewidths=0.7,
            zorder=4,
        )
        geometry_view.add_collection3d(indenter_artist)

    # Keep one scale for the whole recording, even during a large shear.
    peak_xy = float(np.max(np.linalg.norm(displacement[..., :2], axis=-1)))
    scale = max(1, min(20, int(0.085 * min(upper - lower) / max(peak_xy, 1e-9))))
    motion_view.set(
        title=f"{prefix}Marker motion ({scale}×)",
        xlabel="X (mm)",
        ylabel="Y (mm)",
        aspect="equal",
        xlim=(lower[0], upper[0]),
        ylim=(lower[1], upper[1]),
    )
    motion_faces = PolyCollection(
        surface[0, top_faces, :2], facecolors=face_colors[0], edgecolors="none"
    )
    motion_view.add_collection(motion_faces)
    motion_markers = motion_view.scatter(*markers[0, :, :2].T, s=5, color="#59f1eb")
    arrows = motion_view.quiver(
        *rest_markers[:, :2].T,
        *(scale * displacement[0, :, :2]).T,
        angles="xy",
        scale_units="xy",
        scale=1,
        units="xy",
        width=0.12,
        color="#59f1eb",
    )

    def draw(sample: int) -> None:
        if wrench is not None:
            geometry_view.set_title(f"{prefix}3D gel · Fz {wrench[sample, 2]:+.3f} N")
        coords = surface[sample]
        xy = markers[sample, :, :2]
        colors = face_colors[sample]
        if tactile is not None:
            texture_artist.set_data(camera_panel(sample))
        else:
            texture_artist.set_data(
                _texture_rgba(coords[vertices], triangles, uv, gx, gy, image)
            )
            texture_markers.set_offsets(xy)
        sides.set_verts(coords[faces[~on_top]])
        top.set_verts(coords[top_faces])
        top.set_facecolors(colors)
        geometry_markers.set_data_3d(*markers[sample].T)
        if indenter_artist is not None:
            indenter_artist.set_segments(
                [segment @ rotations[sample].T + centers[sample] for segment in wire]
            )
        motion_faces.set_verts(coords[top_faces, :2])
        motion_faces.set_facecolors(colors)
        motion_markers.set_offsets(xy)
        arrows.set_UVC(*(scale * displacement[sample, :, :2]).T)

    return draw


def plot_combined_video(
    run_dir: Path, *, texture: Path | None = None, overwrite: bool = False
) -> Path:
    """Export a single MP4 for a saved bench or dual-sensor grasp run."""
    output = run_dir / "combined-video"
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} already exists")
    if not FFMpegWriter.isAvailable():
        raise RuntimeError("MP4 export requires ffmpeg on PATH")
    state_path = run_dir / "state.npz"
    with np.load(state_path, allow_pickle=False) as state:
        # An explicitly reused output directory may contain older side recordings.
        is_grasp = "object_xyz_m" in state
        if "camera_rgb" not in state:
            raise ValueError(
                "This run has no Genesis RGB frames. Capture the scene camera."
            )
        camera_rgb = state["camera_rgb"]
        if is_grasp:
            rise = 1000 * (state["object_xyz_m"][:, 2] - state["object_xyz_m"][0, 2])
        steps = state["step"]
        time = state["time_s"]
        shape = str(state["indenter_shape"]) if "indenter_shape" in state else "sphere"
    if (
        camera_rgb.ndim != 4
        or camera_rgb.shape[-1] != 3
        or not len(time)
        or len(camera_rgb) != len(time)
        or len(steps) != len(time)
    ):
        raise ValueError("Genesis RGB frames do not match the saved simulation samples")

    image = None
    if texture is not None:
        with Image.open(texture) as source:
            image = np.asarray(source.convert("RGB"))
    fig = Figure(figsize=(16, 8.4) if is_grasp else (12.8, 8.4), layout="constrained")
    FigureCanvasAgg(fig)
    report_path = run_dir / "run.json"
    report = (
        json.loads(report_path.read_text(encoding="utf-8"))
        if report_path.is_file()
        else {}
    )
    scenario = "Franka grasp" if is_grasp else f"{shape.capitalize()} indentation"
    settings = " · ".join(
        str(report[key]).replace("genesis-", "").replace("_", " ").upper()
        for key in ("backend", "sensor")
        if key in report
    )
    fig.suptitle("  |  ".join(filter(None, ("GenTac", scenario, settings))))
    grid = fig.add_gridspec(3, 4 if is_grasp else 2, height_ratios=(0.08, 1, 1))
    caption = fig.add_subplot(grid[0, :])
    caption.set_axis_off()
    clock = caption.text(0.5, 0.5, "", ha="center", va="center")
    sensors = []
    if is_grasp:
        camera = fig.add_subplot(grid[1:, 0])
        for row, side in enumerate(("left", "right"), start=1):
            sensors.append(
                _draw_sensor_panels(
                    run_dir / side / "state.npz",
                    steps,
                    time,
                    fig.add_subplot(grid[row, 1]),
                    fig.add_subplot(
                        grid[row, 2], projection="3d", computed_zorder=False
                    ),
                    fig.add_subplot(grid[row, 3]),
                    image,
                    label=side.capitalize(),
                )
            )
        name = "grasp-combined.mp4"
    else:
        camera = fig.add_subplot(grid[1, 0])
        sensors.append(
            _draw_sensor_panels(
                state_path,
                steps,
                time,
                fig.add_subplot(grid[1, 1]),
                fig.add_subplot(grid[2, 0], projection="3d", computed_zorder=False),
                fig.add_subplot(grid[2, 1]),
                image,
            )
        )
        name = "indentation-combined.mp4"
    camera.set_title("Genesis scene camera")
    camera.set_axis_off()
    camera_artist = camera.imshow(camera_rgb[0])

    def draw(sample: int) -> None:
        camera_artist.set_data(camera_rgb[sample])
        caption_text = f"Step {steps[sample]} · Simulation time {time[sample]:.3f} s"
        if is_grasp:
            caption_text += f" · Object rise {rise[sample]:+.1f} mm"
        clock.set_text(caption_text)
        for sensor in sensors:
            sensor(sample)

    with TemporaryDirectory(dir=run_dir) as scratch:
        video = Path(scratch) / name
        _write_video(fig, video, len(time), draw)
        output.mkdir(exist_ok=overwrite)
        return video.replace(output / name)
