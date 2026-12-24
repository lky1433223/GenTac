"""Unified Franka dual-finger grasp runner built on ContactBackend and FrankaManipulator."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..backends import (
    BACKENDS,
    MPM_BOND_STIFFNESS_N_M,
    FemIpcBackend,
    FemSapBackend,
    MpmLegacyBackend,
    RigidRole,
    WorkspaceBounds,
    create_backend,
    require_ipc,
)
from ..backends.mpm_legacy import _model as mpm_material_model
from ..io.progress import progress
from ..rendering.camera import CameraSpec
from ..robot import (
    FINGER_OFFSET,
    FINGER_ROTATION,
    FINGERS,
    OPEN_M,
    ROBOT_ASSET,
    SIDES,
    FrankaManipulator,
    PandaParallelGripper,
    PositionGripperController,
    VerticalWaypointPlanner,
    to_numpy,
)
from ..sensors.mount import RobotLinkMount, SensorInstaller
from ..sensors.presets import SensorSpec, get_sensor
from ..sensors.readings import contact_metadata, contact_series
from ..sensors.spec import ContactPatch
from .press_runner import save_run
from .session import build_scene, init_device
from .stage_rig import STEP_S, smooth_ramp

APPROACH_M = 0.012
PHASE_END = {
    "approach": 0.10,
    "close": 0.30,
    "lift": 0.56,
    "hold": 0.70,
    "release": 0.84,
}
BLOCK_SIZE_M = (0.022, 0.031, 0.038)
BLOCK_CENTER_M = (0.48, 0.0, BLOCK_SIZE_M[2] / 2)
BLOCK_DENSITY = 350.0
OBJECT_COUP_SOFTNESS_M = 0.0003
GRASP_HYDROELASTIC_MODULUS_PA = 35_000.0


def _motion_segments(
    motion: list[dict[str, Any]] | None,
    steps: int,
    lift_m: float,
    compression_m: float,
    thickness_m: float,
) -> tuple[int, list[tuple[str, int, int, float]] | None, float]:
    """Resolve timed commands into total step count and segment endpoints."""
    if motion is None:
        return steps, None, lift_m
    if not motion or any(not isinstance(command, dict) for command in motion):
        raise ValueError("Grasp motion must contain action mappings")
    phases: list[tuple[str, int, int, float]] = []
    first_action = motion[0].get("action")
    if first_action != "approach":
        phases.append(("approach", 0, max(1, round(0.10 * steps)), 0.0))
    end = phases[-1][2] if phases else 0
    duration_s = end * STEP_S
    parameters = {
        "approach": set(),
        "close": {"compression_mm"},
        "hold": set(),
        "lift": {"height_mm"},
        "open": set(),
    }
    for command in motion:
        action = command.get("action")
        if not isinstance(action, str) or action not in parameters:
            raise ValueError(f"Unknown grasp action {action!r}")
        extra = command.keys() - {"action", "duration_s"} - parameters[action]
        if extra:
            raise ValueError(f"Unknown settings for grasp action {action!r}: {extra}")
        if action == "approach" and phases:
            raise ValueError("Grasp approach must be the first action")
        duration = command.get("duration_s")
        if (
            not isinstance(duration, (float, int))
            or not np.isfinite(duration)
            or duration < STEP_S
        ):
            raise ValueError(f"Grasp action duration must be at least {STEP_S:g} s")
        duration_s += duration
        next_end = round(duration_s / STEP_S)
        value = 0.0
        if action == "close":
            value = float(command.get("compression_mm", compression_m * 1000)) / 1000
            if not 0 < value < thickness_m:
                raise ValueError("Grasp compression must be below the gel thickness")
        elif action == "lift":
            value = float(command.get("height_mm", lift_m * 1000)) / 1000
            if not 0 < value <= 0.07:
                raise ValueError("Grasp lift must be positive and at most 70 mm")
        phases.append((action, end, next_end, value))
        end = next_end
    return end, phases, max((p[3] for p in phases if p[0] == "lift"), default=0.0)


def _default_targets(
    step: int,
    steps: int,
    waypoints: dict[float, NDArray[np.float64]],
    lift_m: float,
    gripper_ctrl: PositionGripperController,
) -> tuple[NDArray[np.float64], float, str]:
    start, grasp_wp, raised = (
        waypoints[elevation] for elevation in (APPROACH_M, 0.0, lift_m)
    )
    fraction = step / steps
    approach = smooth_ramp(fraction / PHASE_END["approach"])
    lift = smooth_ramp((fraction - 0.35) / 0.21)
    target = start[:7] + approach * (grasp_wp[:7] - start[:7])
    target += lift * (raised[:7] - grasp_wp[:7])
    phase = next(
        (
            name
            for name, end in (
                ("approach", 0.10),
                ("close", 0.30),
                ("hold_before_lift", 0.35),
                ("lift", 0.56),
                ("hold", 0.70),
                ("open", 0.84),
            )
            if step <= round(end * steps)
        ),
        "settle",
    )
    return target, gripper_ctrl.default_opening(step), phase


def _timed_targets(
    phases: list[tuple[str, int, int, float]],
    waypoints: dict[float, NDArray[np.float64]],
    gripper_ctrl: PositionGripperController,
) -> Iterator[tuple[NDArray[np.float64], float, str]]:
    arm = waypoints[APPROACH_M][:7]
    openings = gripper_ctrl.iter_timed_openings()
    first_opening, first_phase = next(openings)
    yield arm, first_opening, first_phase
    for action, start, end, value in phases:
        target_arm = arm
        if action == "approach":
            target_arm = waypoints[0.0][:7]
        elif action == "lift":
            target_arm = waypoints[value][:7]
        for index in range(1, end - start + 1):
            fraction = smooth_ramp(index / (end - start))
            finger_opening, phase_name = next(openings)
            yield (
                arm + fraction * (target_arm - arm),
                finger_opening,
                phase_name,
            )
        arm = target_arm


def _mpm_workspace(
    object_size: tuple[float, float, float], lift_m: float
) -> WorkspaceBounds:
    extra_y = max(0.0, (object_size[1] - BLOCK_SIZE_M[1]) / 2)
    extra_z = (object_size[2] - BLOCK_SIZE_M[2]) / 2
    return WorkspaceBounds(
        lower=(0.459, -0.033 - extra_y, -0.007 + min(0.0, extra_z)),
        upper=(
            0.501,
            0.033 + extra_y,
            0.041 + max(0.0, extra_z) + max(lift_m, APPROACH_M),
        ),
    )


def save_finger_recordings(
    stage: Path,
    report: dict[str, Any],
    state: dict[str, NDArray[Any]],
    frames: list[list[tuple[Any, ...]]],
    tracks: list[tuple[Any, ...]],
    preset: SensorSpec,
    carrier_thickness: float,
    substeps: int,
    backend_info: dict[str, Any],
    hold: NDArray[np.bool_],
    *,
    force_resolution: tuple[int, int] = (32, 24),
    reference_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    optics: CameraSpec | None = None,
    tactile_camera: bool = False,
    contact_source: str | None = None,
    mount_translation: NDArray[np.floating] | None = None,
    housing_front_translation: NDArray[np.floating] | None = None,
) -> None:
    """Save left/right dual-finger sensor streams into ``stage`` and update ``report``."""
    sensor = report["sensor"]
    steps, save_every = report["steps"], report["save_every"]
    if contact_source is None:
        contact_source = {
            "genesis-fem-sap": "SAP rigid-FEM impulses on the gel",
            "genesis-mpm-legacy": "Legacy MPM grid-rigid impulses assigned by side of the gripper midplane",
            "genesis-fem-ipc": "libuipc normal and friction energy gradients on deformed vertices",
        }.get(report["backend"], "SAP rigid-FEM impulses on the gel")
    mount_t = (
        PandaParallelGripper().bond_offset(preset.housing)
        if mount_translation is None
        else np.asarray(mount_translation, dtype=np.float64)
    )
    front_t = (
        FINGER_OFFSET
        if housing_front_translation is None
        else np.asarray(housing_front_translation, dtype=np.float64)
    )
    for side, link, history, track in zip(SIDES, FINGERS, frames, tracks, strict=True):
        origin, rotation, surfaces, points, forces, backend_positions = zip(
            *history, strict=True
        )
        rest, faces, marker_faces, weights, tets = track
        surface = np.stack(surfaces)
        backend_pos = np.stack(backend_positions)
        marker_xyz = np.einsum("fkvi,kv->fki", surface[:, marker_faces], weights)
        marker_rest = np.einsum("kvi,kv->ki", rest[marker_faces], weights)
        if not np.isfinite(surface).all() or not np.isfinite(backend_pos).all():
            raise RuntimeError(f"{side} gel returned nonfinite surface coordinates")
        offsets = np.r_[0, np.cumsum([len(sample) for sample in points])]
        contact_points = np.concatenate(points)
        contact_forces = np.concatenate(forces)
        loads = contact_series(
            contact_points,
            contact_forces,
            offsets,
            preset.gel.size_m,
            force_resolution,
            reference_m,
        )
        sensor_report: dict[str, Any] = {
            "backend": report["backend"],
            "frame": "sensor",
            "step_s": STEP_S,
            "steps": steps,
            "save_every": save_every,
            "gel_volume_m3": preset.gel.volume_m3,
            "sensor": sensor,
            "preset_reference": preset.reference,
            **(
                {"preset_assumptions": preset.model_notes} if preset.model_notes else {}
            ),
            "plate": preset.housing.plate.metadata(preset.gel)
            if preset.housing.plate
            else None,
            "bond_target": "plate" if preset.housing.plate else "housing",
            "housing": {
                "center_m": (
                    0.0,
                    preset.housing.center_y_m,
                    -carrier_thickness / 2 - preset.housing.plate_depth_m,
                ),
                "size_m": (
                    *preset.housing.size_m(preset.gel)[:2],
                    carrier_thickness,
                ),
            },
            "mechanics": backend_info,
            "mount": {
                "parent": link,
                "translation_m": mount_t.tolist(),
                "housing_front_translation_m": front_t.tolist(),
                "rotation_matrix": FINGER_ROTATION.tolist(),
            },
            "gel": asdict(preset.gel),
            "marker_layout": asdict(preset.markers),
            "contact": {
                "source": contact_source,
                "substep_s": STEP_S / substeps,
                **contact_metadata(
                    loads["contact_wrench"],
                    force_resolution,
                    reference_m,
                ),
            },
        }
        arrays: dict[str, Any] = dict(
            step=state["step"],
            time_s=state["time_s"],
            phase=state["phase"],
            backend_xyz_m=backend_pos,
            surface_rest_m=rest,
            surface_xyz_m=surface,
            surface_faces=faces,
            marker_id=np.arange(len(marker_rest)),
            marker_rest_m=marker_rest,
            marker_xyz_m=marker_xyz,
            marker_disp_m=marker_xyz - marker_rest,
            contact_offsets=offsets,
            contact_points_m=contact_points,
            contact_forces_n=contact_forces,
            wrench_reference_m=reference_m,
            sensor_world_xyz_m=np.stack(origin),
            sensor_world_rotation=np.stack(rotation),
            **loads,
        )
        if tets is not None:
            arrays["backend_tets"] = tets
        save_run(
            stage / side,
            arrays,
            sensor_report,
            (optics or preset.camera) if tactile_camera else None,
            False,
        )
        report["sensors"][side] = {
            "peak_compression_n": sensor_report["contact"]["peak_compression_n"],
            "max_marker_displacement_m": float(
                np.linalg.norm(arrays["marker_disp_m"], axis=-1).max()
            ),
            "minimum_hold_compression_n": float(
                np.min(-loads["contact_wrench"][hold, 2])
            )
            if hold.any()
            else None,
            "final_compression_n": float(-loads["contact_wrench"][-1, 2]),
        }


class FrankaGraspRunner:
    """Backend-agnostic Franka dual-finger grasp runner."""

    def __init__(
        self,
        *,
        backend: str = "fem",
        sensor: str = "gelsight_mini",
        surface_grid: int | None = None,
        refine_levels: int | None = None,
        hydroelastic_modulus_pa: float | None = None,
        capture_camera: bool = False,
        tactile_camera: bool = True,
        optics: CameraSpec | None = None,
        force_resolution: tuple[int, int] = (32, 24),
        reference_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        offline: bool = False,
    ) -> None:
        preset = get_sensor(sensor)
        if offline:
            capture_camera = False
            tactile_camera = False
        if (
            tactile_camera
            and optics
            and optics.profile in ("raster", "pathtrace")
            and optics.plate != preset.housing.plate
        ):
            raise ValueError("Physical and optical support plates must match")
        if surface_grid is not None:
            if surface_grid < 3:
                raise ValueError("Use at least three nodes per gel surface axis")
            preset = replace(preset, gel=replace(preset.gel, surface_grid=surface_grid))
        if refine_levels is None:
            refine_levels = preset.bench_refine_levels
        if backend not in BACKENDS:
            raise ValueError("Choose fem or mpm")
        if len(force_resolution) != 2 or any(
            not isinstance(n, int) or n < 1 for n in force_resolution
        ):
            raise ValueError("Force map width and height must be positive integers")
        if np.shape(reference_m) != (3,) or not np.isfinite(reference_m).all():
            raise ValueError("Wrench reference must be a finite 3D point")
        if backend == "mpm" and hydroelastic_modulus_pa is not None:
            raise ValueError("Hydroelastic modulus is specific to FEM + SAP")
        modulus = (
            GRASP_HYDROELASTIC_MODULUS_PA
            if hydroelastic_modulus_pa is None
            else hydroelastic_modulus_pa
        )
        if not np.isfinite(modulus) or modulus <= 0:
            raise ValueError(
                "Use a positive lift up to 70 mm, compression below the gel thickness and a positive modulus"
            )

        self.preset: SensorSpec = preset
        self.sensor = sensor
        self.backend_name = backend
        self.patch = ContactPatch.full_surface(preset.gel, refine_levels)
        self.hydroelastic_modulus_pa = modulus
        self.capture_camera = capture_camera
        self.tactile_camera = tactile_camera
        self.optics = optics
        self.force_resolution = force_resolution
        self.reference_m = reference_m
        self.gripper = PandaParallelGripper()
        self.planner = VerticalWaypointPlanner()

    def _simulate(
        self,
        *,
        steps: int,
        save_every: int,
        lift_m: float,
        compression_m: float,
        phases: list[tuple[str, int, int, float]] | None,
        object_size: tuple[float, float, float],
        object_mass: float,
    ) -> tuple[
        dict[str, NDArray[Any]],
        list[list[tuple[Any, ...]]],
        list[tuple[Any, ...]],
        float,
        int,
        dict[str, Any],
        str,
    ]:
        import genesis as gs

        spec = self.preset.gel
        with TemporaryDirectory(prefix="gentac-grasp-") as scratch:
            directory = Path(scratch)
            mjcf_result = self.gripper.prepare_mjcf(
                directory, spec, self.preset.housing
            )
            assert isinstance(mjcf_result, tuple)
            robot_path, carrier_thickness = mjcf_result
            offset = self.gripper.bond_offset(self.preset.housing)
            extra_opening = max(0.0, (object_size[1] - BLOCK_SIZE_M[1]) / 2)
            opening = OPEN_M + self.preset.housing.plate_depth_m + extra_opening
            uncompressed = object_size[1] / 2 - offset[1] + spec.size_m[2]
            compressions = (
                [value for action, _, _, value in phases if action == "close"]
                if phases is not None
                else [compression_m]
            )
            if opening > self.gripper.max_opening_m or any(
                not 0 <= uncompressed - value < opening for value in compressions
            ):
                raise ValueError(
                    "Object width and compression exceed Franka finger travel"
                )
            center = (*BLOCK_CENTER_M[:2], object_size[2] / 2)
            lifts = [p[3] for p in phases if p[0] == "lift"] if phases else [lift_m]
            elevations = dict.fromkeys((APPROACH_M, 0.0, *lifts))
            waypoints, poses = self.planner.plan(
                robot_path,
                elevations,
                center,
                offset,
                opening,
                approach_m=APPROACH_M,
                gripper=self.gripper,
            )

            if self.backend_name == "fem":
                contact_backend = create_backend(
                    "fem",
                    hydroelastic_modulus_pa=self.hydroelastic_modulus_pa,
                    rigid_floor_contact_type="vert",
                )
                workspace = None
            elif self.backend_name == "mpm":
                contact_backend = create_backend(
                    "mpm", coup_softness_m=OBJECT_COUP_SOFTNESS_M
                )
                workspace = _mpm_workspace(object_size, lift_m)
            else:
                contact_backend = create_backend(
                    "ipc", hydroelastic_modulus_pa=self.hydroelastic_modulus_pa
                )
                workspace = None

            substeps = contact_backend.substeps(spec, STEP_S)
            solver_options = contact_backend.solver_options(
                spec, STEP_S, workspace=workspace
            )
            scene = gs.Scene(
                show_viewer=False,
                renderer=gs.renderers.Rasterizer() if self.capture_camera else None,
                vis_options=gs.options.VisOptions(
                    shadow=False, ambient_light=(0.35, 0.35, 0.35)
                ),
                sim_options=gs.options.SimOptions(dt=STEP_S, substeps=substeps),
                **solver_options,
            )
            try:
                contact_backend.on_scene_created(scene)
                if isinstance(contact_backend, FemSapBackend):
                    backend_info: dict[str, Any] = {
                        "sap_iterations": contact_backend.config.sap_iterations,
                        "model": spec.model,
                        "hydroelastic_modulus_pa": self.hydroelastic_modulus_pa,
                        "gel_gravity_m_s2": scene.options.sim.gravity,
                        "bond": "Hard FEM vertex constraints on the finger link",
                    }
                elif isinstance(contact_backend, MpmLegacyBackend):
                    options = scene.options.mpm
                    backend_info = {
                        "model": mpm_material_model(spec),
                        "gel_gravity_m_s2": options.gravity,
                        "particle_spacing_m": options.particle_size,
                        "grid_spacing_m": 1 / options.grid_density,
                        "grid_bounds_m": (options.lower_bound, options.upper_bound),
                        "bond": "Basal particles linked to the finger by springs",
                        "bond_stiffness_n_m": MPM_BOND_STIFFNESS_N_M,
                        "rigid_contact_softness_m": OBJECT_COUP_SOFTNESS_M,
                    }
                else:
                    assert isinstance(contact_backend, FemIpcBackend)
                    backend_info = {
                        "model": spec.model,
                        "hydroelastic_modulus_pa": self.hydroelastic_modulus_pa,
                        "gel_gravity_m_s2": scene.options.sim.gravity,
                        "bond": "IPC soft position constraint on basal vertices",
                        "bond_strength": contact_backend.config.bond_strength,
                    }
                backend_info.update(
                    young_pa=spec.young_pa,
                    poisson=spec.poisson,
                    density_kg_m3=spec.density,
                    surface_grid=spec.surface_grid,
                    refine_levels=self.patch.levels,
                    refine_scope="full_surface",
                    gel_friction=spec.friction,
                    rigid_coupling_friction=spec.friction,
                )

                robot = FrankaManipulator.add_to_scene(
                    scene,
                    robot_path,
                    material=contact_backend.rigid_material(
                        RigidRole.ROBOT_ARM, gravity_compensation=1.0
                    ),
                    collision=False,
                    gripper=self.gripper,
                )
                support_material = (
                    contact_backend.rigid_material(RigidRole.SUPPORT_PLANE)
                    if isinstance(contact_backend, FemIpcBackend)
                    else gs.materials.Rigid(
                        friction=0.35, coup_friction=0.35, needs_coup=False
                    )
                )
                scene.add_entity(
                    gs.morphs.Plane(),
                    material=support_material,
                    name="support",
                )
                block_rho = object_mass / float(np.prod(object_size))
                block_material = (
                    contact_backend.rigid_material(
                        RigidRole.WORKPIECE,
                        rho=block_rho,
                        friction=0.4,
                        coup_friction=spec.friction,
                    )
                    if isinstance(contact_backend, FemIpcBackend)
                    else gs.materials.Rigid(
                        rho=block_rho,
                        friction=0.4,
                        coup_friction=spec.friction,
                        coup_softness=OBJECT_COUP_SOFTNESS_M,
                        sdf_cell_size=0.001,
                    )
                )
                block = scene.add_entity(
                    gs.morphs.Box(size=object_size, pos=center),
                    material=block_material,
                    surface=gs.surfaces.Default(color=(0.95, 0.47, 0.16, 1.0)),
                    name="free_test_block",
                )

                installer = SensorInstaller(scene, contact_backend, directory)
                for side, link_name, initial_pose in zip(
                    SIDES, FINGERS, poses, strict=True
                ):
                    mount = RobotLinkMount(
                        robot.entity,
                        link_name,
                        offset,
                        self.gripper.finger_rotation,
                        side=side,
                        initial_pose=initial_pose,
                    )
                    installer.add(
                        self.preset,
                        mount,
                        patch=self.patch,
                        force_resolution=self.force_resolution,
                        reference_m=self.reference_m,
                        name=side,
                        visible=True,
                    )
                camera = None
                if self.capture_camera:
                    camera = scene.add_camera(
                        res=(800, 640),
                        pos=(0.63, -0.22, 0.15),
                        lookat=(0.47, 0.0, 0.055),
                        fov=43,
                        near=0.01,
                        far=3.0,
                        GUI=False,
                    )
                build_scene(scene, capture_camera=self.capture_camera)
                robot.configure(waypoints[APPROACH_M])
                robot_mesh = robot.visual_mesh_arrays()
                mounted_sensors = installer.finalize()
                if isinstance(contact_backend, MpmLegacyBackend):
                    contact_backend.track_link(block.base_link)
                contact_backend.mark_ready()

                gripper_ctrl = PositionGripperController(
                    opening,
                    uncompressed,
                    compression_m,
                    steps,
                    phases=phases,
                )
                shared: list[tuple[Any, ...]] = []
                finger_frames: list[list[tuple[Any, ...]]] = [[], []]
                camera_frames: list[NDArray[Any]] = []
                if phases is None:
                    phase_samples = {round(edge * steps) for edge in PHASE_END.values()}
                    targets: Iterator[tuple[NDArray[np.float64], float, str]] = (
                        _default_targets(step, steps, waypoints, lift_m, gripper_ctrl)
                        for step in range(steps + 1)
                    )
                else:
                    phase_samples = {end for _, _, end, _ in phases}
                    targets = _timed_targets(phases, waypoints, gripper_ctrl)

                for step, (target, finger_target, phase) in enumerate(
                    progress(
                        targets,
                        total=steps + 1,
                        desc="Franka grasp",
                        phase=lambda item: item[2],
                    )
                ):
                    feedback = np.zeros((2, 6))
                    if step:
                        robot.command_arm(target)
                        robot.command_fingers_position(finger_target)
                        wrenches = installer.step_feedback()
                        feedback = np.stack([wrenches[side] for side in SIDES], axis=0)
                        scene.step()
                        installer.update_contacts([block.base_link])
                    if (
                        step % save_every
                        and step not in phase_samples
                        and step != steps
                    ):
                        continue
                    shared.append(
                        (
                            step,
                            to_numpy(block.get_pos()),
                            to_numpy(block.get_quat()),
                            robot.qpos(),
                            feedback,
                            phase,
                            to_numpy(robot.entity.get_links_pos()),
                            to_numpy(robot.entity.get_links_quat()),
                        )
                    )
                    if camera is not None:
                        camera_frames.append(
                            np.asarray(camera.render(rgb=True)[0]).copy()
                        )
                    for frames, side in zip(finger_frames, SIDES, strict=True):
                        sensor = mounted_sensors[side]
                        pose = sensor.world_pose()
                        reading = sensor.read(include_backend_nodes=True)
                        backend_local = (
                            reading.backend_nodes_m
                            if reading.backend_nodes_m is not None
                            else reading.surface_xyz_m
                        )
                        frames.append(
                            (
                                pose.position,
                                pose.rotation,
                                reading.surface_xyz_m,
                                reading.contact_points_local_m,
                                reading.contact_forces_local_n,
                                backend_local,
                            )
                        )
                tracks = [
                    (
                        mounted_sensors[side].bound.rest_surface_m,
                        mounted_sensors[side].bound.surface_faces,
                        mounted_sensors[side].bound.marker_binding.faces,
                        mounted_sensors[side].bound.marker_binding.weights,
                        mounted_sensors[side].bound.metadata.get("tets"),
                    )
                    for side in SIDES
                ]
            finally:
                scene.destroy()

        (
            step_arr,
            block_positions,
            block_quaternions,
            qpos,
            feedback_arr,
            phase_arr,
            link_pos,
            link_quat,
        ) = map(np.stack, zip(*shared, strict=True))
        state: dict[str, NDArray[Any]] = {
            "step": step_arr,
            "time_s": step_arr * STEP_S,
            "object_xyz_m": block_positions,
            "object_quat_wxyz": block_quaternions,
            "robot_qpos": qpos,
            "applied_finger_wrench_world": feedback_arr,
            "phase": phase_arr,
            "robot_link_xyz_m": link_pos,
            "robot_link_quat_wxyz": link_quat,
            **robot_mesh,
        }
        if camera_frames:
            state["camera_rgb"] = np.stack(camera_frames)
        return (
            state,
            finger_frames,
            tracks,
            carrier_thickness,
            substeps,
            backend_info,
            contact_backend.backend_id,
        )

    def _save_fingers(
        self,
        stage: Path,
        report: dict[str, Any],
        state: dict[str, NDArray[Any]],
        frames: list[list[tuple[Any, ...]]],
        tracks: list[tuple[Any, ...]],
        carrier_thickness: float,
        substeps: int,
        backend_info: dict[str, Any],
        hold: NDArray[np.bool_],
    ) -> None:
        save_finger_recordings(
            stage,
            report,
            state,
            frames,
            tracks,
            self.preset,
            carrier_thickness,
            substeps,
            backend_info,
            hold,
            force_resolution=self.force_resolution,
            reference_m=self.reference_m,
            optics=self.optics,
            tactile_camera=self.tactile_camera,
            mount_translation=self.gripper.bond_offset(self.preset.housing),
            housing_front_translation=FINGER_OFFSET,
        )

    def run(
        self,
        output: Path,
        *,
        steps: int = 410,
        save_every: int = 10,
        lift_m: float = 0.045,
        compression_m: float | None = None,
        overwrite: bool = False,
        motion: list[dict[str, Any]] | None = None,
        size_mm: tuple[float, float, float] | None = None,
        mass_kg: float | None = None,
    ) -> dict[str, Any]:
        """Run the Franka grasp, lift, hold, and release sequence and write artifacts."""
        import genesis as gs

        if steps < 4 or save_every < 1:
            raise ValueError("Use at least four steps and a positive save interval")
        if compression_m is None:
            compression_m = self.preset.gel.size_m[2] * (
                0.20 if self.backend_name != "mpm" else 0.30
            )
        if not np.isfinite((lift_m, compression_m)).all():
            raise ValueError("Travel and modulus must be finite")
        if not (0 < lift_m <= 0.07 and 0 < compression_m < self.preset.gel.size_m[2]):
            raise ValueError(
                "Use a positive lift up to 70 mm, compression below the gel thickness and a positive modulus"
            )
        object_size = BLOCK_SIZE_M
        if size_mm is not None:
            size = np.asarray(size_mm, dtype=float)
            if size.shape != (3,) or not np.isfinite(size).all() or (size <= 0).any():
                raise ValueError(
                    "Use three positive finite object dimensions in millimetres"
                )
            object_size = (
                float(size[0] / 1000),
                float(size[1] / 1000),
                float(size[2] / 1000),
            )
        object_mass = (
            float(np.prod(object_size) * BLOCK_DENSITY) if mass_kg is None else mass_kg
        )
        if not np.isfinite(object_mass) or object_mass <= 0:
            raise ValueError("Object mass must be positive and finite")
        steps, phases, lift_m = _motion_segments(
            motion, steps, lift_m, compression_m, self.preset.gel.size_m[2]
        )
        if output.exists() and not output.is_dir():
            raise NotADirectoryError(output)
        if output.exists() and not overwrite:
            raise FileExistsError(
                f"{output} already exists; use --overwrite to reuse it"
            )

        active_device = init_device("cuda" if self.backend_name == "ipc" else None)
        if self.backend_name == "ipc":
            require_ipc(active_device)

        (
            state,
            frames,
            tracks,
            carrier_thickness,
            substeps,
            backend_info,
            backend_id,
        ) = self._simulate(
            steps=steps,
            save_every=save_every,
            lift_m=lift_m,
            compression_m=compression_m,
            phases=phases,
            object_size=object_size,
            object_mass=object_mass,
        )
        if not all(
            np.isfinite(value).all()
            for value in state.values()
            if value.dtype.kind != "U"
        ):
            raise RuntimeError("Franka grasp produced nonfinite state")

        height = state["object_xyz_m"][:, 2]
        if phases is None:
            hold = (state["step"] >= round(PHASE_END["lift"] * steps)) & (
                state["step"] <= round(PHASE_END["hold"] * steps)
            )
        else:
            hold = np.zeros(len(state["step"]), dtype=bool)
            holding_after_lift = False
            for action, start, end, _ in phases:
                if action == "lift":
                    holding_after_lift = True
                elif action == "open":
                    holding_after_lift = False
                elif action == "hold" and holding_after_lift:
                    hold |= (state["step"] >= start) & (state["step"] <= end)
        hold_rise = float(np.min(height[hold]) - height[0]) if hold.any() else None
        object_rotation = gs.utils.geom.quat_to_R(state["object_quat_wxyz"])
        clearance = height - np.abs(object_rotation[:, 2, :]) @ (
            np.array(object_size) / 2
        )
        state["object_floor_clearance_m"] = clearance
        force_threshold = 0.05 * object_mass * 9.81
        minimum_clearance = min(0.004, 0.2 * lift_m)
        hold_count = int(hold.sum())
        hold_clearance = float(clearance[hold].min()) if hold_count else None
        peak_compression = compression_m
        if phases is not None:
            peak_compression = max(
                (value for action, _, _, value in phases if action == "close"),
                default=0.0,
            )

        report: dict[str, Any] = {
            "scenario": "franka_grasp",
            "robot_asset": ROBOT_ASSET,
            "backend": backend_id,
            "sensor": self.sensor,
            "steps": steps,
            "save_every": save_every,
            "step_s": STEP_S,
            "substep_s": STEP_S / substeps,
            "mechanics": backend_info,
            "object_size_m": object_size,
            "object_mass_kg": object_mass,
            "lift_target_m": lift_m,
            "maximum_object_rise_m": float(height.max() - height[0]),
            "minimum_hold_rise_m": hold_rise,
            "minimum_hold_clearance_m": hold_clearance,
            "hold_sample_count": hold_count,
            "minimum_required_hold_clearance_m": minimum_clearance,
            "minimum_required_hold_force_n": force_threshold,
            "final_object_rise_m": float(height[-1] - height[0]),
            "commanded_compression_m": peak_compression,
            "carrier_thickness_m": carrier_thickness,
            "phase_end_fractions": PHASE_END if phases is None else None,
            "motion": [
                {
                    "action": action,
                    "start_step": start,
                    "end_step": end,
                    "duration_s": (end - start) * STEP_S,
                    **({"compression_mm": value * 1000} if action == "close" else {}),
                    **({"height_mm": value * 1000} if action == "lift" else {}),
                }
                for action, start, end, value in phases
            ]
            if phases is not None
            else None,
            "mount_reaction": "Last-substep object-on-gel force and moment applied to the finger during the next step.",
            "applied_finger_wrench_world": {
                "links": FINGERS,
                "reference": "Finger link origins",
                "channels": ["Fx_N", "Fy_N", "Fz_N", "Mx_Nm", "My_Nm", "Mz_Nm"],
            },
            "rigid_collisions": "Free block and ground. Robot and carrier collision geometry disabled for this scene.",
            "sensors": {},
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".grasp-", dir=output.parent) as scratch:
            stage = Path(scratch)
            self._save_fingers(
                stage,
                report,
                state,
                frames,
                tracks,
                carrier_thickness,
                substeps,
                backend_info,
                hold,
            )
            report["grasp_succeeded"] = (
                hold_count >= 3
                and hold_clearance is not None
                and hold_clearance >= minimum_clearance
                and report["maximum_object_rise_m"] <= lift_m + max(0.004, 0.2 * lift_m)
                and all(
                    side["minimum_hold_compression_n"] >= force_threshold
                    for side in report["sensors"].values()
                )
            )
            report["release_succeeded"] = (
                report["grasp_succeeded"]
                and abs(float(clearance[-1])) < 0.003
                and all(
                    abs(side["final_compression_n"]) < force_threshold
                    for side in report["sensors"].values()
                )
            )
            np.savez_compressed(stage / "state.npz", **state)
            (stage / "run.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )
            if not output.exists():
                stage.rename(output)
            elif overwrite:
                for artifact in stage.rglob("*"):
                    if artifact.is_file():
                        destination = output / artifact.relative_to(stage)
                        destination.parent.mkdir(exist_ok=True)
                        artifact.replace(destination)
            else:
                raise FileExistsError(f"{output} already exists")
        return report


def run(
    output: Path,
    *,
    backend: str = "fem",
    sensor: str = "gelsight_mini",
    steps: int = 410,
    surface_grid: int | None = None,
    refine_levels: int | None = None,
    save_every: int = 10,
    lift_m: float = 0.045,
    compression_m: float | None = None,
    hydroelastic_modulus_pa: float | None = None,
    capture_camera: bool = False,
    tactile_camera: bool = True,
    optics: CameraSpec | None = None,
    force_resolution: tuple[int, int] = (32, 24),
    reference_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    overwrite: bool = False,
    motion: list[dict[str, Any]] | None = None,
    size_mm: tuple[float, float, float] | None = None,
    mass_kg: float | None = None,
    offline: bool = False,
) -> dict[str, Any]:
    """Save synchronized Franka, object, and both sensor trajectories."""
    runner = FrankaGraspRunner(
        backend=backend,
        sensor=sensor,
        surface_grid=surface_grid,
        refine_levels=refine_levels,
        hydroelastic_modulus_pa=hydroelastic_modulus_pa,
        capture_camera=capture_camera,
        tactile_camera=tactile_camera,
        optics=optics,
        force_resolution=force_resolution,
        reference_m=reference_m,
        offline=offline,
    )
    return runner.run(
        output,
        steps=steps,
        save_every=save_every,
        lift_m=lift_m,
        compression_m=compression_m,
        overwrite=overwrite,
        motion=motion,
        size_mm=size_mm,
        mass_kg=mass_kg,
    )
