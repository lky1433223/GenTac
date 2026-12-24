"""Run FEM or MPM indentation on the fixed GenTac bench and save sensor-frame outputs."""

import json
import shutil
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from .bench import (
    GAP_M,
    STAGE_KP,
    STAGE_KV,
    STAGE_LINK_MASS_KG,
    STAGE_MAX_FORCE_N,
    STAGE_MAX_TORQUE_NM,
    STAGE_YAW_KP,
    STAGE_YAW_KV,
    STEP_S,
    contact_height,
    surface_overlap,
    validate_bench,
)
from .sensors.markers import bind_markers, bind_surface_markers, contact_face_mask
from .sensors.presets import get_sensor
from .sensors.readings import contact_metadata, contact_series, surface_force_map
from .sensors.spec import ContactPatch, GelSpec, HousingSpec, MarkerGrid
from .stage.force_control import HOLD, ForceControl, summarize_loads
from .stage.indenter import PRIMITIVES, tool_mesh
from .stage.motion import compile_motion
from .tactile_camera import CameraSpec, render_tactile

DEFAULT_RADIUS_M = 0.003
DEFAULT_HYDROELASTIC_MODULUS_PA = 2_000_000.0
BACKENDS = ("fem", "mpm")


def run(
    output: Path,
    *,
    depth_m: float | None = None,
    control: ForceControl | None = None,
    steps: int | None = None,
    save_every: int,
    backend: str = "fem",
    sensor: str = "gelsight_mini",
    shape: str = "sphere",
    gel: GelSpec | None = None,
    markers: MarkerGrid | None = None,
    radius_m: float = DEFAULT_RADIUS_M,
    hydroelastic_modulus_pa: float | None = None,
    refine_levels: int | None = None,
    particle_spacing_m: float | None = None,
    grid_spacing_m: float | None = None,
    overwrite: bool = False,
    capture_camera: bool = False,
    housing: HousingSpec | None = None,
    slide_m: float = 0.0,
    tactile_camera: CameraSpec | None | bool = True,
    force_resolution: tuple[int, int] = (32, 24),
    reference_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    offset_m: tuple[float, float] = (0.0, 0.0),
    release: bool = False,
    motion: list[dict] | None = None,
    control_mode: str = "position",
    dt_s: float = STEP_S,
    clearance_m: float | None = None,
) -> dict:
    """Simulate a fixed, world-aligned sensor and save its surface and marker trajectories."""
    # 检查输入参数及控制选项是否兼容。
    if not np.isfinite(dt_s) or dt_s <= 0:
        raise ValueError("dt_s must be positive and finite")
    if clearance_m is not None and (not np.isfinite(clearance_m) or clearance_m < 0):
        raise ValueError("clearance_m must be nonnegative and finite")
    if motion is None and steps is None:
        raise ValueError("Legacy trajectories require a step count")
    if motion is not None and (
        control is not None or depth_m is not None or slide_m or release
    ):
        raise ValueError(
            "Motion actions cannot be combined with legacy trajectory options"
        )
    if motion is None and control is None and depth_m is None:
        depth_m = 0.0005
    if control is not None and (depth_m is not None or slide_m):
        raise ValueError("Force control does not accept depth or slide targets")

    # 补齐传感器预设，并检查后端相关参数。
    preset = get_sensor(sensor)
    gel = gel or preset.gel
    markers = markers or preset.markers
    housing = housing or preset.housing
    if isinstance(tactile_camera, bool):
        tactile_camera = preset.camera if tactile_camera else None
    if (
        tactile_camera
        and tactile_camera.profile in ("raster", "pathtrace")
        and tactile_camera.plate != housing.plate
    ):
        raise ValueError("Physical and optical support plates must match")
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}")
    if backend == "mpm" and hydroelastic_modulus_pa is not None:
        raise ValueError("Hydroelastic modulus is specific to FEM + SAP")
    if backend == "mpm":
        if particle_spacing_m is None:
            particle_spacing_m = preset.bench_particle_spacing_m
        if grid_spacing_m is None:
            grid_spacing_m = preset.bench_grid_spacing_m
    if backend == "fem" and (
        particle_spacing_m is not None or grid_spacing_m is not None
    ):
        raise ValueError("Particle spacing and grid spacing require the MPM backend")
    if refine_levels is None:
        refine_levels = preset.bench_refine_levels
    # 将动作描述展开为逐步运动目标，并根据压头运动范围确定接触区域。
    x, y = offset_m
    compiled = None
    path = np.asarray([(x, y), (x + slide_m, y)])
    patch_lower = path.min(axis=0) - radius_m
    patch_upper = path.max(axis=0) + radius_m
    if motion is not None:
        validate_bench(gel, None, 2, save_every, radius_m, 0.0, offset_m, shape)
        clearance_m = GAP_M if clearance_m is None else clearance_m
        initial_contact_z = contact_height(gel, shape, y, radius_m)

        def relative_contact_z(dy: float, yaw: float) -> float:
            return (
                contact_height(gel, shape, y + dy, radius_m, yaw=yaw)
                - initial_contact_z
            )

        compiled = compile_motion(
            motion,
            control_mode,
            dt_s,
            contact_z=relative_contact_z,
            gap_m=clearance_m,
            max_depth_m=min(float(gel.height_at(y)), radius_m),
        )
        steps = compiled.steps
        if control_mode == "position":
            path = compiled.targets[:, :2] + (x, y)
            patch_lower, patch_upper = _swept_footprint(
                path, compiled.targets[:, 3], shape, radius_m
            )
            half_size = np.asarray(gel.size_m[:2]) / 2
            if np.any(patch_lower < -half_size) or np.any(patch_upper > half_size):
                raise ValueError("The tool footprint must stay within the gel")
            minimum_bottom = (
                initial_contact_z + clearance_m + compiled.targets[:, 2].min()
            )
            if minimum_bottom <= 0:
                raise ValueError("The tool cannot pass through the gel's bonded face")
    patch = ContactPatch(
        tuple(patch_lower),
        tuple(patch_upper),
        refine_levels,
    )
    # 检查输出路径和读数设置，再选择 FEM 或 MPM 后端。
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
    if backend == "fem":
        from .sap import SAP_ITERATIONS, simulate

        if hydroelastic_modulus_pa is None:
            hydroelastic_modulus_pa = DEFAULT_HYDROELASTIC_MODULUS_PA
    else:
        from .mpm import simulate

    # 运行物理仿真，取得凝胶、压头和接触状态。
    markers_rest = markers.positions(gel)
    state = simulate(
        gel,
        depth_m=depth_m,
        control=control,
        motion=compiled,
        dt_s=dt_s,
        clearance_m=clearance_m,
        steps=steps,
        save_every=save_every,
        radius_m=radius_m,
        patch=patch,
        **(
            {"hydroelastic_modulus_pa": hydroelastic_modulus_pa}
            if backend == "fem"
            else {
                "particle_spacing_m": particle_spacing_m,
                "grid_spacing_m": grid_spacing_m,
            }
        ),
        capture_camera=capture_camera,
        housing=housing,
        slide_m=slide_m,
        offset_m=offset_m,
        release=release,
        shape=shape,
    )
    # 根据仿真状态计算载荷、表面几何和标记点运动。
    offsets = state["contact_offsets"]
    loads = contact_series(
        state["contact_points_m"],
        state["contact_forces_n"],
        offsets,
        gel.size_m,
        force_resolution,
        reference_m,
    )
    rest, positions = state["rest"], state["positions"]
    if backend == "fem":
        faces, marker_faces, marker_weights = bind_markers(
            rest, state["tets"], markers_rest
        )
        info = {
            "source": "Genesis 1.4.6 rigid-FEM SAP gamma on gel / last substep duration",
            "substep_s": state["substep_s"],
            "sap_iterations": SAP_ITERATIONS,
            "tetrahedra": len(state["tets"]),
            "volume_vertices": len(rest),
        }
    else:
        faces = state["surface_faces"]
        marker_faces, marker_weights = bind_surface_markers(rest, faces, markers_rest)
        info = dict(state["backend_info"])
    markers_xyz = np.einsum("fkvi,kv->fki", positions[:, marker_faces], marker_weights)
    marker_disp = markers_xyz - markers_xyz[0]
    # 从体网格或 MPM 表面网格中提取唯一表面顶点，并整理静止/逐帧变形位置与三角面索引。
    surface_vertices, face_indices = np.unique(faces, return_inverse=True)
    surface_rest = rest[surface_vertices]
    surface_xyz = positions[:, surface_vertices]
    surface_faces = face_indices.reshape(faces.shape)

    centers = state["indenter_center"]
    radius = radius_m
    if not np.isfinite(surface_xyz).all() or not np.isfinite(markers_xyz).all():
        raise RuntimeError("Solver returned non-finite positions")
    top_faces = surface_faces[contact_face_mask(surface_rest, surface_faces)]
    contact_face = np.unique(top_faces)
    if "indenter_quat_wxyz" in state and shape != "sphere":
        # Evaluate the existing lower-envelope diagnostic along the actual tool axis.
        rotation = Rotation.from_quat(
            state["indenter_quat_wxyz"][:, [1, 2, 3, 0]]
        ).as_matrix()
        local = (surface_xyz - centers[:, None, :]) @ rotation
        overlap = [
            surface_overlap(v, top_faces, np.zeros(3), radius, shape) for v in local
        ]
    else:
        overlap = [
            surface_overlap(vertices, top_faces, center, radius, shape)
            for vertices, center in zip(surface_xyz, centers, strict=True)
        ]
    max_down = float(
        np.max(surface_rest[None, contact_face, 2] - surface_xyz[:, contact_face, 2])
    )
    peak_marker_xy = float(np.max(np.linalg.norm(marker_disp[..., :2], axis=-1)))
    if motion is None and max_down <= 1e-7:
        raise RuntimeError("The contact face did not measurably deform")

    # A finite reconstruction can still fold over in XY or retain deformation
    # after unloading. Keep these diagnostics independent of optical rendering.
    xy = surface_xyz[:, top_faces, :2]
    u = xy[:, :, 1] - xy[:, :, 0]
    v = xy[:, :, 2] - xy[:, :, 0]
    folds = np.count_nonzero(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0] <= 0, axis=1)
    mesh = tool_mesh(shape, radius) if shape not in PRIMITIVES else None
    tool_size = mesh.extents.tolist() if mesh is not None else [2 * radius] * 3
    # TODO：后续封装 report，避免在此处零散地连续填写字段。
    # 汇总实验配置、仿真诊断和结果指标。
    report = {
        "refinement": {
            **asdict(patch),
            "target": "FEM boundary before tetrahedralization"
            if backend == "fem"
            else "MPM material surface readout",
            "top_vertices": len(contact_face),
            "patch_vertices": int(
                np.sum(
                    np.all(
                        (surface_rest[contact_face, :2] >= patch.lower_m)
                        & (surface_rest[contact_face, :2] <= patch.upper_m),
                        axis=1,
                    )
                )
            ),
        },
        "surface_diagnostics": {
            "max_nonpositive_xy_faces": int(folds.max()),
            "final_marker_displacement_m": float(
                np.linalg.norm(marker_disp[-1], axis=-1).max()
            ),
            "final_force_n": loads["contact_wrench"][-1, :3].tolist(),
        },
        "backend": "genesis-fem-sap" if backend == "fem" else "genesis-mpm-legacy",
        "sensor": sensor,
        "indenter_shape": shape,
        "indenter_size_m": tool_size,
        "indenter_geometry": "procedural UniVTAC category approximation, no convexification"
        if mesh is not None
        else "primitive",
        "overlap_method": "sampled lower mesh against contact triangles"
        if mesh is not None
        else "nearest triangle"
        if shape == "sphere"
        else "flat bottom grid, rim and surface vertices",
        "frame": "sensor",
        "mount": {
            "parent": "world",
            "translation_m": [0.0, 0.0, 0.0],
            "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
        },
        "gel": asdict(gel),
        "plate": housing.plate.metadata(gel) if housing.plate else None,
        "bond_target": "plate" if housing.plate else "housing",
        "housing": {
            "size_m": state["housing_size_m"].tolist(),
            "center_m": state["housing_center_m"].tolist(),
            "bonded_face": gel.bonded_face,
            "shape": "tapered envelope" if housing.tapered else "box",
            **({"normalized_sections": housing.sections} if housing.sections else {}),
        },
        "gel_volume_m3": gel.volume_m3,
        "marker_layout": asdict(markers),
        "preset_dimensions_and_marker_counts_reference": preset.reference
        if gel.size_m == preset.gel.size_m and markers == preset.markers
        else None,
        "preset_assumptions": preset.model_notes
        or "bottom-only bonding, provisional marker layout, optics and mechanics",
        "surface_profile": "parabolic Y crown, estimated from thickness range"
        if gel.crown_m
        else "plane",
        "initial_gap_m": float(
            centers[0, 2] - radius - contact_height(gel, shape, offset_m[1], radius_m)
        ),
        "requested_depth_m": depth_m,
        "steps": steps,
        "step_s": dt_s,
        "save_every": save_every,
        "requested_slide_m": slide_m,
        "offset_m": offset_m,
        "release": release,
        "contact": {
            **info,
            **contact_metadata(loads["contact_wrench"], force_resolution, reference_m),
        },
        "actual_final_depth_m": float(
            contact_height(gel, shape, offset_m[1], radius_m) + radius - centers[-1, 2]
        ),
        "actual_final_slide_m": float(centers[-1, 0] - centers[0, 0]),
        **({"sphere_radius_m": radius} if shape == "sphere" else {}),
        "stage": {
            "kp_n_m": STAGE_KP,
            "kv_n_s_m": STAGE_KV,
            "max_force_n_per_axis": STAGE_MAX_FORCE_N,
            "effective_mass_kg_per_moving_link": STAGE_LINK_MASS_KG,
        },
        **(
            {"hydroelastic_modulus_pa": hydroelastic_modulus_pa}
            if backend == "fem"
            else {}
        ),
        "max_surface_down_m": max_down,
        "max_marker_in_plane_m": peak_marker_xy,
        "max_surface_overlap_m": max(overlap),
    }
    # 整理要存档的时序数组及可选相机数据。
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
        indenter_velocity_m_s=state["indenter_velocity"],
        indenter_shape=shape,
        indenter_size_m=tool_size,
        indenter_radius_m=radius,
        indenter_height_m=tool_size[2],
        **(
            {"indenter_vertices_m": mesh.vertices, "indenter_faces": mesh.faces}
            if mesh is not None
            else {}
        ),
        surface_overlap_m=overlap,
        contact_offsets=offsets,
        contact_points_m=state["contact_points_m"],
        contact_forces_n=state["contact_forces_n"],
        wrench_reference_m=reference_m,
        **loads,
        **({"camera_rgb": state["camera_rgb"]} if capture_camera else {}),
    )
    if compiled is not None:
        arrays.update(
            action_index=state["action_index"],
            action_name=state["action_name"],
            action_phase=state["action_phase"],
            backend_xyz_m=state["backend_xyz_m"],
            indenter_quat_wxyz=state["indenter_quat_wxyz"],
            indenter_angular_velocity_rad_s=state["indenter_angular_velocity_rad_s"],
        )
        if backend == "fem":
            arrays["backend_tets"] = state["tets"]
        report["stage"]["control"] = compiled.mode
        report["motion"] = motion
        report["release"] = bool(np.any(compiled.action_name == "release"))
        report["action_end_steps"] = compiled.boundaries.tolist()
        report["actual_final_slide_xy_m"] = (centers[-1, :2] - centers[0, :2]).tolist()
        if compiled.mode == "position":
            press_depths = [
                float(action["depth_mm"]) * 1e-3
                for action in motion
                if action.get("action", action.get("type")) == "press"
            ]
            report["requested_depth_m"] = max(press_depths, default=None)
            report["requested_slide_m"] = float(compiled.targets[-1, 0])
            report["requested_slide_xy_m"] = compiled.targets[-1, :2].tolist()
            w, _, _, z = state["indenter_quat_wxyz"][-1]
            yaw = 2 * np.arctan2(z, w)
            report["actual_final_depth_m"] = float(
                contact_height(gel, shape, centers[-1, 1], radius, yaw=yaw)
                + radius
                - centers[-1, 2]
            )
            arrays["indenter_target_center_m"] = state["indenter_target_center"]
            arrays["indenter_target_quat_wxyz"] = state["indenter_target_quat_wxyz"]
            report["stage"].update(
                yaw_kp_nm_rad=STAGE_YAW_KP,
                yaw_kv_nm_s_rad=STAGE_YAW_KV,
                max_yaw_torque_nm=STAGE_MAX_TORQUE_NM,
                yaw_rotor_inertia_kg_m2=0.0,
            )
        else:
            report["requested_slide_m"] = None
            arrays["command_wrench"] = state["command_wrench"]
            applied = state["command_wrench"].copy()
            applied[:, 3:] += np.cross(centers - reference_m, applied[:, :3])
            mask = state["quiet_hold"]
            arrays.update(applied_wrench=applied, quasistatic_mask=mask)
            residual = loads["contact_wrench"][mask] - applied[mask]
            report["stage"] = {
                "control": "force",
                "tool_mass_kg": float(state["tool_mass_kg"]),
                "gravity_m_s2": 0.0,
                "application": "sensor axes at free tool datum (COM)",
                "reference": "applied_wrench about wrench_reference_m",
                "criteria": asdict(HOLD),
                "hold_samples": int(mask.sum()),
                "missing_contact_samples": int((mask & (np.diff(offsets) == 0)).sum()),
                "mean_error": residual.mean(axis=0).tolist() if mask.any() else None,
                "rmse": np.sqrt(np.mean(residual**2, axis=0)).tolist()
                if mask.any()
                else None,
            }
        if shape != "sphere":
            report["overlap_axis"] = "tool local Z (lower envelope only)"
    elif control is not None:
        extra, report["stage"] = summarize_loads(
            control, state, reference_m, loads["contact_wrench"]
        )
        arrays.update(extra)
        report["requested_slide_m"] = None
        report["overlap_axis"] = (
            "tool local Z (lower envelope only)" if shape != "sphere" else "radial"
        )
        report["actual_final_slide_xy_m"] = (centers[-1, :2] - centers[0, :2]).tolist()
    else:
        report["stage"]["control"] = "position"
        arrays["indenter_target_center_m"] = state["indenter_target_center"]
    # 保存实验数据与报告，并返回保存结果。
    return _save_run(output, arrays, report, tactile_camera, overwrite)


def _swept_footprint(
    path: np.ndarray, yaw: np.ndarray, shape: str, radius: float
) -> tuple[np.ndarray, np.ndarray]:
    if shape in ("sphere", "cylinder"):
        return path.min(axis=0) - radius, path.max(axis=0) + radius
    if shape == "box":
        span = radius * (np.abs(np.cos(yaw)) + np.abs(np.sin(yaw)))
        return (path - span[:, None]).min(axis=0), (path + span[:, None]).max(axis=0)
    footprint = np.unique(tool_mesh(shape, radius).vertices[:, :2], axis=0)
    lower, upper = np.full(2, np.inf), np.full(2, -np.inf)
    for center, angle in zip(path, yaw, strict=True):
        cosine, sine = np.cos(angle), np.sin(angle)
        vertices = center + footprint @ [[cosine, sine], [-sine, cosine]]
        np.minimum(lower, vertices.min(axis=0), out=lower)
        np.maximum(upper, vertices.max(axis=0), out=upper)
    return lower, upper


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
    if report.get("scenario") == "franka_grasp":
        if output.resolve().is_relative_to(
            source.resolve()
        ) or source.resolve().is_relative_to(output.resolve()):
            raise ValueError("Use separate input and output directories for a grasp")
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as scratch:
            stage = Path(scratch)
            for side in ("left", "right"):
                rerender(source / side, stage / side, camera)
            shutil.copyfile(source / "state.npz", stage / "state.npz")
            (stage / "run.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
            if output.exists() and overwrite:
                shutil.copytree(stage, output, dirs_exist_ok=True)
            else:
                stage.rename(output)
        return report
    with np.load(source / "state.npz", allow_pickle=False) as saved:
        arrays = {
            key: saved[key] for key in saved.files if not key.startswith("tactile_")
        }
    return _save_run(output, arrays, report, camera, overwrite)


def _save_run(
    output: Path, arrays: dict, report: dict, camera: CameraSpec | None, overwrite: bool
) -> dict:
    gel = report.get("gel", {})
    if camera and camera.profile in ("raster", "pathtrace") and "plate" in report:
        recorded = report["plate"]
        if bool(recorded) != bool(camera.plate) or (
            recorded and recorded["thickness_m"] != camera.plate.thickness_m
        ):
            raise ValueError("Optical support plate must match the saved geometry")
    if report.get("plate"):
        # Measure the recorded bond in the current plate frame. Do not snap
        # reconstructed particles or time-staggered link constraints to the plate.
        rest = arrays["surface_rest_m"]
        bottom = np.isclose(rest[:, 2], 0.0, atol=1e-8)
        if not bottom.any():
            raise ValueError("The plate requires a bonded gel surface at z=0")
        delta = arrays["surface_xyz_m"][:, bottom] - rest[bottom]
        report.setdefault("surface_diagnostics", {}).update(
            max_bond_displacement_m=float(np.linalg.norm(delta, axis=-1).max()),
            max_bond_normal_error_m=float(np.abs(delta[..., 2]).max()),
        )
    if gel.get("crown_m") and "contact_force_map_n" in arrays:
        arrays.update(
            surface_force_map(
                arrays["contact_force_map_n"], gel["size_m"][1], gel["crown_m"]
            )
        )
        report["contact"]["surface_channels"] = ["Tx_N", "Ty_N", "N_outward_N"]
        report["contact"]["surface_basis"] = (
            "Rows of local axes in sensor XYZ at each rest grid row center"
        )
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
        if "tactile_rgb" in arrays:
            rgb = arrays["tactile_rgb"]
            indices = [0, len(rgb) - 1]
            if "motion" in report or "sensor_world_xyz_m" in arrays:
                loaded = int(np.argmin(arrays["contact_wrench"][:, 2]))
                if 0 < loaded < len(rgb) - 1:
                    indices.insert(1, loaded)
            elif report.get("release"):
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
