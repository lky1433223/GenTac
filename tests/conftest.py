"""Shared test helpers and synthetic fixtures for GenTac unit and smoke suites."""

from __future__ import annotations

import os
from dataclasses import asdict, replace
from pathlib import Path

if not os.access(Path.home(), os.W_OK):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/gentac-pytest-mpl")
if not os.access(Path.home() / ".cache", os.W_OK):
    os.environ.setdefault("XDG_CACHE_HOME", "/tmp/gentac-cache")
    os.environ.setdefault("TI_CACHE_HOME", "/tmp/gentac-ti-cache")

import numpy as np
import pytest

from gentac.io.recording import SIDES, package, write_json
from gentac.rendering.camera import CameraSpec
from gentac.sensors.geometry import make_gel_mesh
from gentac.sensors.markers import bind_surface_markers, contact_face_mask
from gentac.sensors.presets import SensorSpec, camera_for, get_sensor
from gentac.sensors.readings import contact_metadata, contact_series

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the repository root path."""
    return REPO_ROOT


def make_lowres_camera(
    sensor_name: str = "gelsight_mini",
    *,
    renderer: str = "raster",
    scale: float = 0.15,
    edge_samples_wh: tuple[int, int] | None = (2, 2),
    spp: int | None = None,
) -> CameraSpec:
    """Build a downscaled physical CameraSpec for fast deterministic unit tests."""
    cam = camera_for(sensor_name, renderer=renderer, spp=spp)
    width = max(24, round(cam.width_px * scale))
    height = max(18, round(cam.height_px * scale))
    # Keep even pixel dimensions so principal-point symmetry tests stay exact.
    width += width % 2
    height += height % 2
    sx = width / cam.width_px
    focal = cam.focal_length_px * sx if cam.focal_length_px is not None else None
    updates: dict[str, object] = {
        "width_px": width,
        "height_px": height,
        "focal_length_px": focal,
        "blur_sigma_px": cam.blur_sigma_px * sx if cam.blur_sigma_px else 0.0,
    }
    if cam.edge_lights and edge_samples_wh is not None:
        updates["edge_samples_wh"] = edge_samples_wh
    return replace(cam, **updates)


def build_synthetic_indentation(
    sensor_name: str = "gelsight_mini",
    *,
    depth_m: float = 4e-4,
    radius_m: float = 3e-3,
    center_xy: tuple[float, float] = (0.0, 0.0),
) -> dict[str, object]:
    """Construct a 3-frame analytic spherical-cap indentation on a sensor surface mesh.

    Frames:
      0: rest configuration
      1: peak spherical-cap indentation at ``center_xy``
      2: partial release (25% depth)
    """
    spec: SensorSpec = get_sensor(sensor_name)
    mesh = make_gel_mesh(spec.gel)
    rest_all = np.asarray(mesh.vertices, dtype=float)
    faces_all = np.asarray(mesh.faces, dtype=np.int32)

    surface_vertices, inv = np.unique(faces_all, return_inverse=True)
    surface_rest = rest_all[surface_vertices]
    surface_faces = inv.reshape(faces_all.shape).astype(np.int32)

    top_mask = contact_face_mask(surface_rest, surface_faces)
    top_vertices = np.unique(surface_faces[top_mask])

    cx, cy = center_xy
    dx = surface_rest[top_vertices, 0] - cx
    dy = surface_rest[top_vertices, 1] - cy
    r2 = dx * dx + dy * dy
    sphere_center_z = float(spec.gel.height_at(cy)) + radius_m - depth_m
    inside = r2 < radius_m * radius_m
    cap_z = np.where(
        inside,
        sphere_center_z - np.sqrt(np.maximum(radius_m * radius_m - r2, 0.0)),
        surface_rest[top_vertices, 2],
    )
    delta_z = np.minimum(0.0, cap_z - surface_rest[top_vertices, 2])

    frames = []
    for factor in (0.0, 1.0, 0.25):
        verts = surface_rest.copy()
        verts[top_vertices, 2] += factor * delta_z
        # Small radial stretch proportional to indentation depth for realistic tangential motion.
        verts[top_vertices, 0] += factor * 0.08 * (-delta_z) * np.sign(dx)
        verts[top_vertices, 1] += factor * 0.08 * (-delta_z) * np.sign(dy)
        frames.append(verts)
    surface_xyz = np.stack(frames, axis=0)

    markers_target = spec.markers.positions(spec.gel)
    marker_faces, marker_weights = bind_surface_markers(
        surface_rest, surface_faces, markers_target
    )
    marker_xyz = np.einsum("fkvi,kv->fki", surface_xyz[:, marker_faces], marker_weights)
    marker_rest = marker_xyz[0].copy()
    marker_disp = marker_xyz - marker_rest[None, :, :]

    return {
        "spec": spec,
        "surface_rest_m": surface_rest,
        "surface_xyz_m": surface_xyz,
        "surface_faces": surface_faces,
        "marker_rest_m": marker_rest,
        "marker_xyz_m": marker_xyz,
        "marker_disp_m": marker_disp,
    }


def _populate_raw_sensor_folder(
    folder: Path,
    sensor_name: str,
    *,
    scenario: str,
    force_scale: float = 1.0,
) -> dict:
    """Write raw run.json and state.npz files suitable for gentac.recording.package."""
    folder.mkdir(parents=True, exist_ok=True)
    sim = build_synthetic_indentation(sensor_name)
    spec: SensorSpec = sim["spec"]  # type: ignore[assignment]
    n_frames = 3
    steps = np.array([0, 5, 10], dtype=np.int64)
    time_s = steps.astype(float) * 0.002

    # Frame 0: no contact; Frame 1: 2 contact points; Frame 2: 1 contact point.
    contact_points = np.array(
        [
            [0.0, 0.0, spec.gel.height_at(0.0)],
            [0.001, -0.001, spec.gel.height_at(-0.001)],
            [0.0, 0.0, spec.gel.height_at(0.0)],
        ],
        dtype=float,
    )
    contact_forces = (
        np.array(
            [
                [0.05, -0.02, -0.60],
                [-0.03, 0.01, -0.40],
                [0.01, 0.00, -0.15],
            ],
            dtype=float,
        )
        * force_scale
    )
    offsets = np.array([0, 0, 2, 3], dtype=np.int64)
    force_res = (8, 8)
    reference_m = (0.0, 0.0, 0.0)
    loads = contact_series(
        contact_points,
        contact_forces,
        offsets,
        spec.gel.size_m,
        force_res,
        np.asarray(reference_m, dtype=float),
    )

    radius = 0.003
    z0 = spec.gel.height_at(0.0) + radius
    centers = np.array(
        [[0.0, 0.0, z0 + 1e-4], [0.0, 0.0, z0 - 4e-4], [0.0, 0.0, z0 - 1e-4]],
        dtype=float,
    )
    velocities = np.zeros((n_frames, 3), dtype=float)
    housing_size = spec.housing.size_m(spec.gel)
    housing_center = (
        0.0,
        spec.housing.center_y_m,
        -spec.housing.plate_depth_m - housing_size[2] / 2,
    )

    report = {
        "scenario": scenario,
        "backend": "genesis-fem-sap",
        "sensor": sensor_name,
        "frame": "sensor",
        "indenter_shape": "sphere",
        "indenter_size_m": [2 * radius] * 3,
        "sphere_radius_m": radius,
        "gel": asdict(spec.gel),
        "plate": spec.housing.plate.metadata(spec.gel) if spec.housing.plate else None,
        "bond_target": "plate" if spec.housing.plate else "housing",
        "housing": {
            "size_m": list(housing_size),
            "center_m": list(housing_center),
            "bonded_face": spec.gel.bonded_face,
            "shape": "tapered envelope" if spec.housing.tapered else "box",
            **(
                {"normalized_sections": spec.housing.sections}
                if spec.housing.sections
                else {}
            ),
        },
        "marker_layout": asdict(spec.markers),
        "steps": 10,
        "step_s": 0.002,
        "save_every": 5,
        "contact": contact_metadata(loads["contact_wrench"], force_res, reference_m),
        "max_surface_down_m": 4e-4,
        "max_marker_in_plane_m": 3e-5,
        "max_surface_overlap_m": 1e-5,
    }
    arrays = {
        "step": steps,
        "time_s": time_s,
        "surface_rest_m": sim["surface_rest_m"],
        "surface_xyz_m": sim["surface_xyz_m"],
        "surface_faces": sim["surface_faces"],
        "marker_id": np.arange(len(sim["marker_rest_m"]), dtype=np.int64),
        "marker_rest_m": sim["marker_rest_m"],
        "marker_xyz_m": sim["marker_xyz_m"],
        "marker_disp_m": sim["marker_disp_m"],
        "indenter_center_m": centers,
        "indenter_velocity_m_s": velocities,
        "indenter_shape": np.array("sphere"),
        "indenter_size_m": np.array([2 * radius] * 3, dtype=float),
        "indenter_radius_m": np.array(radius, dtype=float),
        "indenter_height_m": np.array(2 * radius, dtype=float),
        "surface_overlap_m": np.array([0.0, 1e-5, 2e-6], dtype=float),
        "contact_offsets": offsets,
        "contact_points_m": contact_points,
        "contact_forces_n": contact_forces,
        "wrench_reference_m": np.asarray(reference_m, dtype=float),
        "backend_xyz_m": sim["surface_xyz_m"],
        **loads,
    }
    write_json(folder / "run.json", report)
    np.savez_compressed(folder / "state.npz", **arrays)
    return report


def create_synthetic_v2_press(
    target_dir: Path,
    sensor_name: str = "gelsight_mini",
    *,
    level: str = "standard",
) -> Path:
    """Create a complete synthetic v2 press recording directory using package()."""
    raw = target_dir.parent / (target_dir.name + "_raw")
    _populate_raw_sensor_folder(raw, sensor_name, scenario="bench_press")
    target_dir.mkdir(parents=True, exist_ok=True)
    package(
        raw,
        target_dir,
        {"task": "press", "sensor": sensor_name, "recording": {"level": level}},
    )
    return target_dir


def create_synthetic_v2_grasp(
    target_dir: Path,
    sensor_name: str = "gelsight_mini",
    *,
    level: str = "standard",
) -> Path:
    """Create a complete synthetic v2 dual-finger grasp recording directory."""
    raw = target_dir.parent / (target_dir.name + "_raw")
    raw.mkdir(parents=True, exist_ok=True)
    steps = np.array([0, 5, 10], dtype=np.int64)
    time_s = steps.astype(float) * 0.002
    spec = get_sensor(sensor_name)

    for idx, side in enumerate(SIDES):
        _populate_raw_sensor_folder(
            raw / side,
            sensor_name,
            scenario="franka_grasp",
            force_scale=1.0 + 0.1 * idx,
        )

    top_report = {
        "scenario": "franka_grasp",
        "backend": "genesis-fem-sap",
        "sensor": sensor_name,
        "robot_asset": "xml/franka_emika_panda/panda_no_tendon.xml",
        "object_size_m": [0.022, 0.031, 0.038],
        "gel": asdict(spec.gel),
        "plate": spec.housing.plate.metadata(spec.gel) if spec.housing.plate else None,
        "steps": 10,
        "step_s": 0.002,
        "save_every": 5,
    }
    top_arrays = {
        "step": steps,
        "time_s": time_s,
        "object_pos_m": np.array(
            [[0.48, 0.0, 0.019], [0.48, 0.0, 0.019], [0.48, 0.0, 0.035]],
            dtype=float,
        ),
        "object_quat_wxyz": np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)),
        "qpos": np.zeros((3, 9), dtype=float),
    }
    write_json(raw / "run.json", top_report)
    np.savez_compressed(raw / "state.npz", **top_arrays)

    target_dir.mkdir(parents=True, exist_ok=True)
    package(
        raw,
        target_dir,
        {"task": "grasp", "sensor": sensor_name, "recording": {"level": level}},
    )
    return target_dir
