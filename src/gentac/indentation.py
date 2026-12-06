"""Run sphere indentation on the fixed GenTac bench and save sensor-frame outputs."""

import json
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from trimesh.triangles import closest_point

from .contact import contact_readings
from .markers import bind_markers
from .sensor import (
    MINI_GEL,
    MINI_HOUSING,
    MINI_MARKERS,
    GelSpec,
    HousingSpec,
    MarkerGrid,
)
from .tactile_camera import CameraSpec, render_tactile

DEFAULT_CAMERA = CameraSpec()
DEFAULT_RADIUS_M = 0.003
DEFAULT_HYDROELASTIC_MODULUS_PA = 2_000_000.0
_PRESET_REFERENCE = (
    "https://github.com/univtac/UniVTAC/blob/main/third_party/TacEx/source/"
    "tacex_assets/tacex_assets/sensors/gelsight_mini/gsmini_cfg.py"
)


def run(
    output: Path,
    *,
    depth_m: float,
    steps: int,
    save_every: int,
    gel: GelSpec = MINI_GEL,
    markers: MarkerGrid = MINI_MARKERS,
    radius_m: float = DEFAULT_RADIUS_M,
    hydroelastic_modulus_pa: float = DEFAULT_HYDROELASTIC_MODULUS_PA,
    overwrite: bool = False,
    capture_camera: bool = False,
    housing: HousingSpec = MINI_HOUSING,
    slide_m: float = 0.0,
    tactile_camera: CameraSpec | None = DEFAULT_CAMERA,
    force_resolution: tuple[int, int] = (32, 24),
    reference_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    offset_m: tuple[float, float] = (0.0, 0.0),
    release: bool = False,
) -> dict:
    """Simulate a fixed, world-aligned sensor and save its surface and marker trajectories."""
    if not np.isfinite(depth_m) or not 0 < depth_m < gel.size_m[2]:
        raise ValueError(
            "Indentation depth must be positive and less than the gel thickness"
        )
    if steps < 2 or save_every < 1:
        raise ValueError("Use at least two steps and a positive save interval")
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"{output} already exists. Choose a new directory or pass --overwrite."
        )
    if output.exists() and not output.is_dir():
        raise NotADirectoryError(output)

    if len(force_resolution) != 2 or any(
        not isinstance(n, int) or n < 1 for n in force_resolution
    ):
        raise ValueError("Force map width and height must be positive integers")
    if np.shape(reference_m) != (3,) or not np.isfinite(reference_m).all():
        raise ValueError("Wrench reference must be a finite 3D point")
    # Load Genesis after argument checks, so CLI help works without initializing the solver.
    from .sap import (
        SAP_ITERATIONS,
        STAGE_KP,
        STAGE_KV,
        STAGE_LINK_MASS_KG,
        STAGE_MAX_FORCE_N,
        STEP_S,
        SUBSTEPS,
        simulate,
    )

    markers_rest = markers.positions(gel)
    state = simulate(
        gel,
        depth_m=depth_m,
        steps=steps,
        save_every=save_every,
        radius_m=radius_m,
        hydroelastic_modulus_pa=hydroelastic_modulus_pa,
        capture_camera=capture_camera,
        housing=housing,
        slide_m=slide_m,
        offset_m=offset_m,
        release=release,
    )
    offsets = state["contact_offsets"]
    readings = [
        contact_readings(
            state["contact_points_m"][i:j],
            state["contact_forces_n"][i:j],
            gel.size_m,
            force_resolution,
            reference_m,
        )
        for i, j in pairwise(offsets)
    ]
    loads = {key: np.stack([frame[key] for frame in readings]) for key in readings[0]}
    rest, positions = state["rest"], state["positions"]
    faces, marker_faces, marker_weights = bind_markers(
        rest, state["tets"], markers_rest
    )
    markers_xyz = np.einsum("fkvi,kv->fki", positions[:, marker_faces], marker_weights)
    marker_disp = markers_xyz - markers_xyz[0]
    surface_vertices, face_indices = np.unique(faces, return_inverse=True)
    surface_rest = rest[surface_vertices]
    surface_xyz = positions[:, surface_vertices]
    surface_faces = face_indices.reshape(faces.shape)

    centers = state["indenter_center"]
    radius = float(state["sphere_radius"])
    if not np.isfinite(surface_xyz).all() or not np.isfinite(markers_xyz).all():
        raise RuntimeError("FEM returned non-finite positions")
    origin = np.zeros((len(surface_faces), 3))
    overlap = []
    for vertices, center in zip(surface_xyz, centers, strict=True):
        # Query in millimeters to keep trimesh's absolute tolerances small
        # relative to the triangles. Save the result in SI.
        nearest = closest_point((vertices[surface_faces] - center) * 1_000, origin)
        distance_m = float(np.linalg.norm(nearest, axis=1).min() / 1_000)
        overlap.append(max(0.0, radius - distance_m))
    contact_face = np.isclose(surface_rest[:, 2], gel.size_m[2], atol=1e-8, rtol=0)
    max_down = float(
        np.max(surface_rest[None, contact_face, 2] - surface_xyz[:, contact_face, 2])
    )
    peak_marker_xy = float(np.max(np.linalg.norm(marker_disp[..., :2], axis=-1)))
    if max_down <= 1e-7:
        raise RuntimeError("The contact face did not measurably deform")

    report = {
        "backend": "genesis-fem-sap",
        "frame": "sensor",
        "mount": {
            "parent": "world",
            "translation_m": [0.0, 0.0, 0.0],
            "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
        },
        "gel": asdict(gel),
        "housing": {
            "size_m": state["housing_size_m"].tolist(),
            "center_m": state["housing_center_m"].tolist(),
            "bonded_face": gel.bonded_face,
        },
        "gel_volume_m3": gel.volume_m3,
        "marker_layout": asdict(markers),
        "preset_dimensions_and_marker_counts_reference": _PRESET_REFERENCE
        if gel.size_m == MINI_GEL.size_m
        and (markers.columns, markers.rows) == (MINI_MARKERS.columns, MINI_MARKERS.rows)
        else None,
        "preset_assumptions": "planar gel, bottom-only bonding, marker margin, and uncalibrated mechanical properties",
        "requested_depth_m": depth_m,
        "steps": steps,
        "step_s": STEP_S,
        "save_every": save_every,
        "requested_slide_m": slide_m,
        "offset_m": offset_m,
        "release": release,
        "contact": {
            "source": "Genesis 1.4.6 rigid-FEM SAP gamma on gel / last substep duration",
            "substep_s": STEP_S / SUBSTEPS,
            "sap_iterations": SAP_ITERATIONS,
            "resolution_wh": force_resolution,
            "map_axes": "columns +X, rows +Y, rest XY footprint, edge clamped",
            "channels": ["Fx_N", "Fy_N", "Fz_N"],
            "wrench_channels": ["Fx_N", "Fy_N", "Fz_N", "Mx_Nm", "My_Nm", "Mz_Nm"],
            "reference_m": reference_m,
            "peak_compression_n": float(np.max(-loads["contact_wrench"][:, 2])),
            "peak_tangential_n": float(
                np.linalg.norm(loads["contact_wrench"][:, :2], axis=1).max()
            ),
        },
        "actual_final_depth_m": float(gel.size_m[2] + radius - centers[-1, 2]),
        "actual_final_slide_m": float(centers[-1, 0] - centers[0, 0]),
        "sphere_radius_m": radius,
        "stage": {
            "kp_n_m": STAGE_KP,
            "kv_n_s_m": STAGE_KV,
            "max_force_n_per_axis": STAGE_MAX_FORCE_N,
            "effective_mass_kg_per_moving_link": STAGE_LINK_MASS_KG,
        },
        "hydroelastic_modulus_pa": hydroelastic_modulus_pa,
        "max_surface_down_m": max_down,
        "max_marker_in_plane_m": peak_marker_xy,
        "max_surface_overlap_m": max(overlap),
    }
    arrays = dict(
        step=state["step"],
        time_s=state["time_s"],
        surface_rest_m=surface_rest,
        surface_xyz_m=surface_xyz,
        surface_faces=surface_faces,
        marker_id=np.arange(len(markers_rest)),
        marker_rest_m=markers_xyz[0],
        marker_xyz_m=markers_xyz,
        marker_disp_m=marker_disp,
        indenter_center_m=centers,
        indenter_target_center_m=state["indenter_target_center"],
        indenter_velocity_m_s=state["indenter_velocity"],
        indenter_radius_m=radius,
        surface_overlap_m=overlap,
        contact_offsets=offsets,
        contact_points_m=state["contact_points_m"],
        contact_forces_n=state["contact_forces_n"],
        wrench_reference_m=reference_m,
        **loads,
        **({"camera_rgb": state["camera_rgb"]} if capture_camera else {}),
    )
    return _save_run(output, arrays, report, tactile_camera, overwrite)


def rerender(
    source: Path, output: Path, camera: CameraSpec, *, overwrite: bool = False
) -> dict:
    """Render saved geometry with new optics, preserving all physical readings."""
    if output.resolve() == source.resolve():
        raise ValueError(
            "Choose a separate output directory to preserve the source run"
        )
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} already exists. Pass --overwrite to reuse it.")
    report = json.loads((source / "run.json").read_text(encoding="utf-8"))
    report["rendered_from"] = str(source.resolve())
    with np.load(source / "state.npz", allow_pickle=False) as saved:
        arrays = {
            key: saved[key] for key in saved.files if not key.startswith("tactile_")
        }
    return _save_run(output, arrays, report, camera, overwrite)


def _save_run(
    output: Path, arrays: dict, report: dict, camera: CameraSpec | None, overwrite: bool
) -> dict:
    if camera is not None:
        tactile, report["tactile_camera"] = render_tactile(
            arrays["surface_rest_m"],
            arrays["surface_xyz_m"],
            arrays["surface_faces"],
            arrays["marker_xyz_m"],
            camera,
            marker_rest=arrays["marker_rest_m"],
        )
        arrays.update(tactile)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp)
        np.savez_compressed(staging / "state.npz", **arrays)
        if camera is not None:
            rgb = arrays["tactile_rgb"]
            indices = [0, len(rgb) - 1]
            if report.get("release"):
                # The final frame has no contact. Include the loaded frame just
                # before withdrawal so the preview also shows shear.
                loaded = (
                    np.searchsorted(
                        arrays["step"], 0.7 * arrays["step"][-1], side="right"
                    )
                    - 1
                )
                if loaded > 0:
                    indices.insert(1, int(loaded))
            report["tactile_camera"]["preview_frames"] = indices
            Image.fromarray(np.concatenate(rgb[indices], axis=1)).save(
                staging / "tactile-preview.png"
            )
        (staging / "run.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        output.mkdir(exist_ok=overwrite)
        for artifact in staging.iterdir():
            artifact.replace(output / artifact.name)
    return report
