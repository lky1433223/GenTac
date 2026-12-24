"""Shared Genesis benchmark environment with rigid, FEM+SAP, or IPC feedback."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Self

import genesis as gs
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from ...backends import (
    IPC_BOND_STRENGTH,
    IPC_CONTACT_DISTANCE_M,
    IPC_CONTACT_SOURCE,
    ContactBackend,
    FemIpcBackend,
    FemSapBackend,
    GenTacIPCCoupler,
    RigidRole,
    benchmark_backend,
    quat_wxyz_to_matrix,
    require_ipc,
)
from ...io.recording import package, staged, write_json
from ...rendering.base import prepare_tactile
from ...robot import (
    FINGERS,
    HAND_TO_FINGER_Z,
    HOME,
    ROBOT_ASSET,
    SIDES,
    DepthAdaptiveGripper,
    ForceAdaptiveGripper,
    FrankaManipulator,
    FrankaMjcfBuilder,
    PandaParallelGripper,
    Planner,
    pose,
    quat,
    to_numpy,
)
from ...sensors import (
    ContactPatch,
    MountedSensor,
    RobotLinkMount,
    SensorInstaller,
    contact_readings,
    get_sensor,
)
from ...sim.grasp_runner import (
    GRASP_HYDROELASTIC_MODULUS_PA,
    save_finger_recordings,
)
from ...sim.session import build_scene
from ...sim.stage_rig import STEP_S
from ..univtac.assets import (
    ASSETS,
    MANIFEST,
    MATERIALS,
    add_support,
    apply_visual,
    lighting,
    plate_geometry,
)
from .preview import Preview
from .task import BaseTask

# A single hull fills these bores and tapers the cylindrical bottle necks.
SOCKETS = {"TestTubeBase", "TestTubeHoleSlot", "TestTubeSlot", "HDMISlot", "KeySlot"}
BOTTLES = {"Bottle", "BottleLift"}
SAP_ITERS = 8
PCG_ITERS = 16
# Reference optical distances and grasp thresholds (mm), from UniVTAC
# envs/sensors/tactile.py and envs/robot/robot_cfg.py.
DEPTH_PROFILES = {
    "gelsight_mini": (28.3, 27.5, 27.5, 28.0),
    "gf225": (29.0, 26.8, 26.5, 27.0),
    "xense_photon": (24.5, 24.8, 24.5, 25.0),
}
# Hand-to-gripper-center Z offsets (m), from UniVTAC envs/robot/robot_cfg.py.
GRIPPER_OFFSETS = {
    "gelsight_mini": 0.131,
    "gf225": 0.131,
    "xense_photon": 0.125,
    "rigid": 0.131,
}
_HAND_TO_FINGER_Z = HAND_TO_FINGER_Z
_benchmark_finger_offset = PandaParallelGripper.benchmark_finger_offset


def transform(link: Any) -> np.ndarray:
    """Read a Genesis link or entity transform in world coordinates."""
    position = to_numpy(link.get_pos()).reshape(3)
    rotation = quat_wxyz_to_matrix(to_numpy(link.get_quat()).reshape(4))
    result = pose(position)
    result[:3, :3] = rotation
    return result


def add_actors(
    scene: gs.Scene,
    task: BaseTask,
    coupling_friction: float | None,
    *,
    ipc: bool = False,
) -> tuple[list[Any], list[trimesh.Trimesh], list[float]]:
    """Build the same task assets for rigid, FEM+SAP, and IPC scenes."""
    actors = []
    meshes = []
    densities = []
    for actor_decl in task.active_actors:
        name = actor_decl.asset
        frame = actor_decl.initial.to_transformation_matrix()
        density = actor_decl.density
        asset = ASSETS / (name + ".obj")
        densities.append(density)
        props = MATERIALS[name]
        color = (*[v / 255 for v in props["srgb8"]], props["alpha"])
        geometry: dict[str, Any] = {}
        if ipc or (coupling_friction is None and name in SOCKETS):
            geometry = {"convexify": False, "watertighten": None}
        elif coupling_friction is None and name in BOTTLES:
            geometry = {
                "decompose_object_error_threshold": 0.0,
                "coacd_options": gs.options.CoacdOptions(threshold=0.02),
            }
        elif coupling_friction is not None:
            geometry = {"convexify": False}
        actor_friction = task.friction or 0.5
        if ipc:
            # The barrier requires positive separation from the table at frame zero.
            vertices = trimesh.load_mesh(asset).vertices
            bottom = (vertices @ frame[2, :3]).min() + frame[2, 3]
            frame[2, 3] += max(0.0, IPC_CONTACT_DISTANCE_M - bottom)
        entity = scene.add_entity(
            gs.morphs.Mesh(
                file=str(asset),
                pos=tuple(frame[:3, 3]),
                quat=tuple(quat(frame)),
                fixed=False,
                **geometry,
                decimate=False,
            ),
            material=gs.materials.Rigid(
                rho=density,
                friction=actor_friction,
                coup_friction=(
                    coupling_friction
                    if coupling_friction is not None
                    else actor_friction
                    if ipc
                    else 0.5
                ),
                needs_coup=ipc or coupling_friction is not None,
                coup_type="ipc_only" if ipc else None,
            ),
            surface=gs.surfaces.Default(
                color=color,
                roughness=props["roughness"],
                metallic=props["metallic"],
                smooth=True,
            ),
            name=name,
        )
        meshes.append(apply_visual(entity, name))
        actors.append(entity)
    return actors, meshes, densities


class Environment:
    """Own one seeded scene, its robot, contact feedback, and demonstration."""

    def __init__(
        self,
        task: BaseTask,
        sensor: str,
        planner: str,
        save_every: int,
        cameras: bool = False,
        *,
        viewer: bool = False,
        video: bool = False,
        record: bool = True,
        contact: str = "default",
    ) -> None:
        if save_every < 1:
            raise ValueError("Use a positive sample interval")
        self._initial_task = deepcopy(task)
        self.task = deepcopy(task)
        self.sensor = sensor
        self.backend = benchmark_backend(sensor, contact)
        self.ipc_enabled = contact == "ipc"
        self.viewer = viewer
        self.video = video
        self.save_trajectory = record
        self.preview: Preview | None = None
        self.elapsed = 0
        self.paused = False
        self.slot_initial: np.ndarray | None = None
        self.preset = None
        self.gripper = PandaParallelGripper()
        self.gripper_offset = GRIPPER_OFFSETS.get(sensor, 0.131)
        self.depth_profile = DEPTH_PROFILES.get(sensor, DEPTH_PROFILES["gelsight_mini"])
        alias = {"gelsight_mini": "gsmini", "xense_photon": "xensews"}.get(
            sensor, sensor
        )
        self.grasp_depth = (task.cfg.adaptive_grasp_depth_threshold or {}).get(
            alias, self.depth_profile[1]
        )
        if sensor != "rigid":
            self.preset = get_sensor(sensor)
            # Task coefficients describe the object side, independently of the gel.
            self.actor_coupling_friction = (
                self.task.friction
                if self.task.friction is not None
                else self.preset.gel.friction
            )
            self.finger_offset = self.gripper.benchmark_finger_offset(
                self.gripper_offset, self.preset.gel, self.preset.housing
            )
            self.offset = self.gripper.bond_offset(
                self.preset.housing, self.finger_offset
            )
        self.planner_name = planner
        self.save_every = save_every
        self.cameras = cameras
        self.scene: Any = None
        self.manipulator: FrankaManipulator | None = None
        self._contact_backend: ContactBackend | None = None
        self._installer: SensorInstaller | None = None
        self._mounted: dict[str, MountedSensor] = {}
        self.history: list[dict[str, Any]] = []
        self.actions: list[np.ndarray] = []
        self.renderers: dict[str, Any] = {}
        self.frames: list[list[tuple[Any, ...]]] = [[], []]
        self.steps = 0
        self.recording = False
        self.grasp_world = self.task.grasp
        self.initial_z: float | None = None
        self.contacts = [(np.empty((0, 3)), np.empty((0, 3))) for _ in range(2)]
        self.scratch = TemporaryDirectory(prefix="gentac-task-")

    def __enter__(self) -> Self:
        try:
            self._build(Path(self.scratch.name))
            return self
        except BaseException:
            self.close()
            raise

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        """Release solver and temporary meshes."""
        if self.scene is not None:
            simulator = self.scene.sim
            self.scene.destroy()
            self.scene = None
            if self.ipc_enabled:
                # Task actors may still reference the simulator after close.
                # Release the IPC world before another episode is built.
                simulator._coupler = None
        self.scratch.cleanup()

    def _build_fem(self, folder: Path, viewer_options: Any) -> list[Any]:
        assert self.preset is not None
        spec = self.preset.gel
        path, self.thickness = FrankaMjcfBuilder.build_tactile_mjcf(
            folder, spec, self.preset.housing, finger_offset=self.finger_offset
        )
        start_scene = gs.Scene(show_viewer=False, renderer=None)
        try:
            arm = FrankaManipulator.add_to_scene(
                start_scene,
                path,
                material=gs.materials.Rigid(needs_coup=False, gravity_compensation=1.0),
                collision=False,
                gripper=self.gripper,
            )
            build_scene(start_scene, capture_camera=False)
            arm.entity.set_qpos(HOME.copy())
            poses = [arm.finger_pose(name, self.offset) for name in FINGERS]
        finally:
            start_scene.destroy()

        if self.ipc_enabled:
            contact_backend: ContactBackend = FemIpcBackend(
                hydroelastic_modulus_pa=GRASP_HYDROELASTIC_MODULUS_PA,
            )
        else:
            contact_backend = FemSapBackend(
                hydroelastic_modulus_pa=GRASP_HYDROELASTIC_MODULUS_PA,
                sap_iterations=SAP_ITERS,
                pcg_iterations=PCG_ITERS,
                rigid_floor_contact_type="vert",
            )
        self._contact_backend = contact_backend
        self.substeps = contact_backend.substeps(spec, STEP_S)
        solver_options = contact_backend.solver_options(
            spec,
            STEP_S,
            rigid_pairs=len(self.task.actors) > 1,
            # Genesis 1.4.6 midpoint integration can discard SAP angular impulses.
            rigid_integrator=None if self.ipc_enabled else gs.integrator.Euler,
        )
        self.scene = gs.Scene(
            show_viewer=self.viewer,
            viewer_options=viewer_options,
            renderer=gs.renderers.Rasterizer() if self.cameras or self.video else None,
            sim_options=gs.options.SimOptions(dt=STEP_S, substeps=self.substeps),
            vis_options=lighting(),
            **solver_options,
        )
        scene = self.scene
        contact_backend.on_scene_created(scene)

        self.manipulator = FrankaManipulator.add_to_scene(
            scene,
            path,
            material=contact_backend.rigid_material(
                RigidRole.ROBOT_ARM, gravity_compensation=1.0
            ),
            collision=False,
            gripper=self.gripper,
        )
        self.robot = self.manipulator.entity
        add_support(scene, ipc=self.ipc_enabled)
        self.actors, self.meshes, self.densities = add_actors(
            scene, self.task, self.actor_coupling_friction, ipc=self.ipc_enabled
        )
        if self.ipc_enabled and isinstance(contact_backend, FemIpcBackend):
            assert contact_backend.coupler is not None
            contact_backend.coupler.configure_rigid_pads(
                self.robot,
                HOME,
                primary_entity=self.actors[0],
                pad_links=(),
            )

        patch = ContactPatch.full_surface(spec, self.preset.bench_refine_levels)
        self._installer = SensorInstaller(scene, contact_backend, folder)
        self.gels = []
        for side, link_name, initial_pose in zip(SIDES, FINGERS, poses, strict=True):
            mount = RobotLinkMount(
                self.robot,
                link_name,
                self.offset,
                self.gripper.finger_rotation,
                side=side,
                initial_pose=initial_pose,
            )
            pending = self._installer.add(
                self.preset,
                mount,
                patch=patch,
                force_resolution=(32, 24),
                reference_m=(0.0, 0.0, 0.0),
                name=side,
                visible=True,
            )
            self.gels.append(pending.handle.gel_entity)
        self.feedback = DepthAdaptiveGripper(self)
        return poses

    def _build_rigid(self, folder: Path, viewer_options: Any) -> None:
        path = FrankaMjcfBuilder.build_rigid_pad_mjcf(folder, self.gripper_offset)
        if self.ipc_enabled:
            ipc_backend = FemIpcBackend()
            self._contact_backend = ipc_backend
            self.substeps = ipc_backend.config.substeps
            solver_options = ipc_backend.solver_options(
                get_sensor("gelsight_mini").gel, STEP_S
            )
            self.scene = gs.Scene(
                show_viewer=self.viewer,
                viewer_options=viewer_options,
                renderer=(
                    gs.renderers.Rasterizer() if self.cameras or self.video else None
                ),
                sim_options=gs.options.SimOptions(dt=STEP_S, substeps=self.substeps),
                vis_options=lighting(),
                **solver_options,
            )
            robot_material = ipc_backend.rigid_material(
                RigidRole.ROBOT_ARM,
                friction=1.0,
                coup_friction=1.0,
                gravity_compensation=1.0,
                coup_links=list(FINGERS),
            )
        else:
            self.substeps = 2
            self.scene = gs.Scene(
                show_viewer=self.viewer,
                viewer_options=viewer_options,
                sim_options=gs.options.SimOptions(dt=STEP_S, substeps=self.substeps),
                vis_options=lighting(),
            )
            robot_material = gs.materials.Rigid(gravity_compensation=1.0)
        add_support(self.scene, ipc=self.ipc_enabled)
        self.manipulator = FrankaManipulator.add_to_scene(
            self.scene,
            path,
            material=robot_material,
            collision=True,
            gripper=self.gripper,
        )
        self.robot = self.manipulator.entity
        self.actors, self.meshes, self.densities = add_actors(
            self.scene, self.task, None, ipc=self.ipc_enabled
        )
        if self.ipc_enabled:
            coupler = GenTacIPCCoupler(
                self.scene,
                robot=self.robot,
                home_qpos=HOME,
                primary_entity=self.actors[0],
                rigid_pad_links=FINGERS,
            )
            self.scene.sim._coupler = coupler
        self.feedback = ForceAdaptiveGripper(self)

    def _build(self, folder: Path) -> None:
        if self.ipc_enabled:
            require_ipc("cuda" if gs.backend == gs.cuda else "cpu")
        viewer_options = None
        if self.viewer:
            x = self.task.grasp[0, 3]
            viewer_options = gs.options.ViewerOptions(
                run_in_thread=False,
                res=(1100, 720),
                refresh_rate=30,
                realtime_factor=0.65,
                camera_pos=(x + 0.55, -0.85, 0.52),
                camera_lookat=(x - 0.06, 0, 0.19),
                camera_fov=35,
            )
        if self.preset is None:
            self._build_rigid(folder, viewer_options)
        else:
            self.pad_poses = self._build_fem(folder, viewer_options)
        scene = self.scene
        if self.video:
            self.preview = Preview(scene, self.task, self.sensor)
        if self.cameras:
            self._add_cameras()
        build_scene(scene, capture_camera=self.cameras or self.video or self.viewer)
        self.initial_actor_world = (
            {
                name: transform(actor)
                for name, actor in zip(self.task.actors, self.actors, strict=True)
            }
            if self.ipc_enabled
            else self.task.actors
        )
        self.command = HOME.copy()
        assert self.manipulator is not None
        self.arm, self.digits = self.manipulator.configure(self.command)
        hand_to_tcp = self._grasp_frame()
        self.manipulator.hand_to_tcp = hand_to_tcp
        self.contact_mesh = trimesh.load_mesh(
            ASSETS / (next(iter(self.task.actors)) + ".obj")
        )

        self.grasp_world = self.task.grasp
        self.planner = Planner(
            self.robot,
            self.planner_name,
            hand_to_tcp=hand_to_tcp,
            contact_actor=self.actors[0] if self.preset is None else None,
        )
        self.robot.control_dofs_position(self.command)
        if self.preset is not None:
            self._bind_pads()
        self.task.bind(self)
        if self.ipc_enabled:
            scene.sim.coupler.ready = True
        if self.preview:
            self.preview.task = self.task
            self.preview.capture(0, "start")
        if self.viewer:
            from genesis.vis.keybindings import Key, Keybind

            def toggle_pause() -> None:
                self.paused = not self.paused

            scene.viewer.register_keybinds(
                Keybind(name="Pause expert", key=Key.SPACE, callback=toggle_pause)
            )
            print(
                f"Viewer ready · {self.task.name} · Space to pause or resume",
                flush=True,
            )

    def _grasp_frame(self) -> np.ndarray:
        """Locate the midpoint of the two unloaded contact-face fronts at symmetric opening."""
        assert self.manipulator is not None
        world_to_hand = np.linalg.inv(transform(self.robot.get_link("hand")))
        centers = []
        for name in FINGERS:
            finger = self.robot.get_link(name)
            if self.preset is None:
                vertices = np.concatenate(
                    [
                        to_numpy(g.get_verts())
                        for g in finger.geoms
                        if g.type == gs.GEOM_TYPE.BOX
                    ]
                )
                frame = transform(finger)
                local = (vertices - frame[:3, 3]) @ frame[:3, :3]
                lo, hi = local.min(axis=0), local.max(axis=0)
                center = (lo + hi) / 2
                center[1] = lo[1]
                center[2] = hi[2]
                point = frame[:3, 3] + frame[:3, :3] @ center
            else:
                gel = self.preset.gel
                sensor_pose = self.manipulator.finger_pose(name, self.offset)
                point = (
                    sensor_pose.position
                    + sensor_pose.rotation[:, 2] * gel.height_at(0.0)
                    + sensor_pose.rotation[:, 1] * (gel.size_m[1] / 2)
                )
            centers.append(point)
        # Keep the hand axes and a fixed tool frame during force control.
        center = world_to_hand @ np.r_[np.mean(centers, axis=0), 1.0]
        return pose(center[:3].round(9))

    def _add_cameras(self) -> None:
        scene = self.scene
        # UniVTAC CameraCfg uses OpenGL camera axes and scalar-first quaternions.
        location, orientation, focal, aperture, near = {
            "grasp_classify": (
                (1.0, 0.0, 0.15),
                (0.5, 0.5, 0.5, 0.5),
                2.5,
                3.6,
                0.1,
            ),
            "insert_HDMI": (
                (0.74, 0.0, 0.066),
                (0.512, 0.512, 0.487, 0.487),
                2.5,
                3.6,
                0.1,
            ),
        }.get(
            self.task.name,
            ((0.554, 1.0, 0.15), (0.0, 0.0, 0.707, 0.707), 1.94, 2.688, 0.01),
        )
        axes = Rotation.from_quat(np.roll(orientation, -1)).as_matrix()
        self.head = scene.add_camera(
            res=(480, 270),
            pos=location,
            lookat=tuple(location - axes[:, 2]),
            up=tuple(axes[:, 1]),
            fov=float(np.rad2deg(2 * np.arctan(aperture * 270 / (2 * focal * 480)))),
            near=near,
            far=100.0,
            GUI=False,
        )
        self.wrist = scene.add_camera(res=(480, 270), GUI=False)

    def _bind_pads(self) -> None:
        assert self._installer is not None
        self.fingers = [self.robot.get_link(name) for name in FINGERS]
        self._mounted = self._installer.finalize()

    def reset(self) -> None:
        """Replay the same sampled scene in the live viewer."""
        self.scene.reset()
        if self._contact_backend is not None:
            self._contact_backend.reset()
        if isinstance(self.feedback, ForceAdaptiveGripper):
            self.feedback.reset()
        self.task = deepcopy(self._initial_task)
        self.history.clear()
        self.actions.clear()
        self.frames = [[], []]
        self.paused = False
        self.command = HOME.copy()
        self.robot.set_qpos(self.command)
        self.robot.control_dofs_position(self.command)
        self.steps = self.elapsed = 0
        self.recording = False
        self.grasp_world = self.task.grasp
        self.initial_z = self.slot_initial = None
        self.contacts = [(np.empty((0, 3)), np.empty((0, 3))) for _ in range(2)]
        if self.preset is not None:
            self._bind_pads()
        self.task.bind(self)
        if self.preview:
            self.preview.task = self.task
            self.preview.frames.clear()
            self.preview.capture(0, "start")

    @property
    def tcp(self) -> np.ndarray:
        """World pose of the nominal grasp centre between the two pads."""
        return transform(self.planner.hand) @ self.planner.hand_to_tcp

    @property
    def obj(self) -> np.ndarray:
        """World pose of the manipulated asset origin."""
        return transform(self.actors[0])

    @property
    def qpos(self) -> np.ndarray:
        """Measured arm and finger positions, including contact displacement."""
        assert self.manipulator is not None
        return self.manipulator.qpos()

    def set_expert_target(
        self, action: np.ndarray, velocity: np.ndarray, phase: str
    ) -> None:
        """Keep force-driven fingers free to move while writing arm targets."""
        assert self.manipulator is not None
        if isinstance(self.feedback, ForceAdaptiveGripper):
            self.feedback.adjust_drive(phase, action[7] - self.qpos[7])
            if self.feedback.drive_n is not None:
                self.command = np.r_[action[:7], self.qpos[7:]]
                # Let the arm drive carry the load continuously during a grasp.
                # Teleporting the hand leaves a freely simulated object behind.
                self.manipulator.command_arm(action[:7], velocity[:7])
                self.manipulator.command_fingers_force(self.feedback.drive_n)
                return
        self.command = np.r_[action, action[7]]
        self.robot.set_qpos(self.command, zero_velocity=False)
        self.robot.control_dofs_position_velocity(
            self.command, np.r_[velocity, velocity[7]]
        )

    def step(self, action: np.ndarray, phase: str = "policy") -> None:
        """Execute one absolute seven-joint plus symmetric finger command."""
        if (
            np.shape(action) != (8,)
            or not np.isfinite(action).all()
            or not 0 <= action[7] <= 0.04
        ):
            raise ValueError(
                "Expected seven joint targets and finger position in [0, .04] m"
            )
        if isinstance(self.feedback, ForceAdaptiveGripper):
            self.feedback.drive_n = None
        assert self.manipulator is not None
        self.command = np.r_[action, action[7]]
        self.manipulator.command_arm(self.command[:7])
        self.manipulator.command_fingers_position(self.command[7:])
        self.advance(phase)

    def advance(self, phase: str) -> None:
        """Advance one Genesis step while retaining the current drive targets."""
        while self.paused and self.scene.viewer.is_alive():
            self.scene.viewer.sleep(0.05)
        if self.preset is not None and not self.ipc_enabled:
            assert self._installer is not None
            self._installer.step_feedback()
        self.scene.step()
        if self.ipc_enabled:
            self.contacts = self.scene.sim.coupler.contacts
            if self._installer is not None:
                self._installer.update_contacts()
        elif self.preset is not None:
            assert self._installer is not None
            self._installer.update_contacts()
            self.contacts = [
                (
                    self._mounted[side]._world_contact_points,
                    self._mounted[side]._world_contact_forces,
                )
                for side in SIDES
            ]
        self.elapsed += 1
        if self.preview:
            self.preview.capture(self.elapsed, phase)
        self.steps += 1
        if self.save_trajectory and self.steps % 100 == 0:
            print(f"  {phase} step={self.steps}", flush=True)
        if self.save_trajectory and self.recording:
            self.actions.append(self.command[:8].copy())
            if self.steps % self.save_every == 0:
                self.capture(phase)

    def depth_mm(self) -> np.ndarray:
        """Express maximum inward material displacement on the reference depth scale."""
        if self.preset is None:
            raise RuntimeError(
                "Rigid fingers have no gel depth. Use grip_loads_n from observe()."
            )
        depths = []
        for side in SIDES:
            sensor = self._mounted[side]
            surface = sensor.read().surface_xyz_m
            rest = sensor.bound.rest_surface_m
            indentation = max(0.0, float(np.max(rest[:, 2] - surface[:, 2])))
            depths.append(self.depth_profile[0] - 1000 * indentation)
        return np.array(depths)

    def evaluate(self, action_count: int = 0) -> tuple[bool, bool]:
        """Return task success and early failure at the current physics tick."""
        if self.initial_z is None:
            raise RuntimeError("Prepare the task before evaluation")
        self.task.take_action_cnt = action_count
        return bool(self.task.check_success()), bool(self.task.check_early_stop())

    def capture(self, phase: str) -> None:
        """Record synchronized post-step state and the command applied to it."""
        if not self.save_trajectory:
            return
        if self.history and self.history[-1]["step"] == self.steps:
            return
        self.history.append(self._state(phase))
        if self.preset is None:
            return
        for index, frames in enumerate(self.frames):
            frames.append(self._finger(index))

    def _state(self, phase: str) -> dict[str, Any]:
        row: dict[str, Any] = {
            "step": self.steps,
            "time_s": self.steps * STEP_S,
            "phase": phase,
            "robot_qpos": to_numpy(self.robot.get_qpos()),
            "action_qpos": self.command[:8].copy(),
            "robot_link_xyz_m": to_numpy(self.robot.get_links_pos()),
            "robot_link_quat_wxyz": to_numpy(self.robot.get_links_quat()),
            "object_xyz_m": self.obj[:3, 3],
            "object_quat_wxyz": quat(self.obj),
            "tcp_world": self.tcp,
            "actor_world": np.stack([transform(actor) for actor in self.actors]),
        }
        if isinstance(self.feedback, ForceAdaptiveGripper):
            row["grip_loads_n"] = self.feedback.loads_n()
            row["grip_force_mode"] = self.feedback.drive_n is not None
            row["grip_drive_n"] = self.feedback.drive_n or 0.0
        if self.cameras:
            tcp = self.tcp
            self.wrist.set_pose(
                pos=tcp[:3, 3] - 0.075 * tcp[:3, 2] + 0.085 * tcp[:3, 0],
                lookat=tcp[:3, 3],
                up=tcp[:3, 0],
            )
            for name, camera in (("camera", self.head), ("wrist", self.wrist)):
                rgb, depth, *_ = camera.render(rgb=True, depth=True)
                row[f"{name}_rgb"] = np.asarray(rgb).copy()
                row[f"{name}_depth_m"] = np.asarray(depth).copy()
                row[f"{name}_extrinsics"] = camera.extrinsics.copy()
        return row

    def _finger(self, index: int) -> tuple[Any, ...]:
        side = SIDES[index]
        sensor = self._mounted[side]
        sensor_pose = sensor.world_pose()
        reading = sensor.read(include_backend_nodes=True)
        backend_local = (
            reading.backend_nodes_m
            if reading.backend_nodes_m is not None
            else reading.surface_xyz_m
        )
        return (
            sensor_pose.position,
            sensor_pose.rotation,
            reading.surface_xyz_m,
            reading.contact_points_local_m,
            reading.contact_forces_local_n,
            backend_local,
        )

    def observe(self, *, tactile_rgb: bool = True) -> dict[str, Any]:
        """Read current policy inputs without exposing object poses or task labels."""
        state = self._state("policy")
        obs: dict[str, Any] = {
            key: state[key]
            for key in (
                "step",
                "time_s",
                "robot_qpos",
                "grip_loads_n",
                "tcp_world",
                "camera_rgb",
                "camera_depth_m",
                "wrist_rgb",
                "wrist_depth_m",
            )
            if key in state
        }
        if self.preset is None:
            return obs
        for side in SIDES:
            sensor = self._mounted[side]
            reading = sensor.read()
            rest = sensor.bound.rest_surface_m
            faces = sensor.bound.surface_faces
            marker_rest = sensor.bound.marker_binding.rest_xyz
            obs[side] = {
                "surface_xyz_m": reading.surface_xyz_m,
                "marker_xyz_m": reading.marker_xyz_m,
                "marker_disp_m": reading.marker_disp_m,
                **contact_readings(
                    reading.contact_points_local_m,
                    reading.contact_forces_local_n,
                    self.preset.gel.size_m,
                    (32, 24),
                    (0.0, 0.0, 0.0),
                ),
            }
            if tactile_rgb:
                if side not in self.renderers:
                    self.renderers[side] = prepare_tactile(
                        rest, faces, marker_rest, self.preset.camera
                    )
                images, _ = self.renderers[side](
                    reading.surface_xyz_m[None],
                    reading.marker_xyz_m[None],
                    self.steps,
                )
                obs[side].update(
                    {
                        k: images[k][0]
                        for k in (
                            "tactile_rgb",
                            "tactile_depth_m",
                            "tactile_marker_uv_px",
                        )
                    }
                )
        return obs

    def save(
        self, path: Path, seed: int, success: bool, overwrite: bool = False
    ) -> None:
        """Publish the episode with the selected sensor readings."""
        assert self.manipulator is not None
        data = {k: np.stack([row[k] for row in self.history]) for k in self.history[0]}
        if any(not np.isfinite(a).all() for a in data.values() if a.dtype.kind == "f"):
            raise RuntimeError("Nonfinite benchmark state")
        data["control_qpos"] = np.asarray(self.actions).reshape(-1, 8)
        data.update(self.manipulator.visual_mesh_arrays())
        data.update(plate_geometry())
        contact_mesh = self.contact_mesh
        data["object_floor_clearance_m"] = np.array(
            [
                (contact_mesh.vertices @ frame[2, :3]).min() + frame[2, 3]
                for frame in data["actor_world"][:, 0]
            ]
        )
        for i, mesh in enumerate(self.meshes):
            data[f"actor_mesh_{i}_vertices"] = mesh.vertices
            data[f"actor_mesh_{i}_faces"] = mesh.faces
            data[f"actor_mesh_{i}_normals"] = mesh.vertex_normals
            if mesh.visual.uv is not None:
                data[f"actor_mesh_{i}_uv"] = mesh.visual.uv
        mechanics: dict[str, Any] = {
            "actor_density_kg_m3": self.densities,
            "scoring_hand_offset_m": float(self.planner.hand_to_tcp[2, 3]),
            "hand_to_tcp": self.planner.hand_to_tcp.tolist(),
            "fixed_actors": [],
            "rigid_friction": self.task.friction or 0.5,
            "gravity_m_s2": [0, 0, -9.81],
            "substep_s": STEP_S / self.substeps,
            "robot_collision": self.preset is None,
        }
        if self.preset is None:
            mechanics["finger_feedback"] = (
                "IPC vertex contact forces, outward N, left/right"
                if self.ipc_enabled
                else "Genesis ContactForce, outward N, left/right"
            )
        else:
            mechanics.update(
                {
                    "reference_depth_profile_mm": self.depth_profile,
                    "grasp_depth_mm": self.grasp_depth,
                    "surface_grid": self.preset.gel.surface_grid,
                    "refine_levels": self.preset.bench_refine_levels,
                    "refine_scope": "full_surface",
                    "gel_friction": self.preset.gel.friction,
                    "rigid_coupling_friction": self.actor_coupling_friction,
                }
            )
            if self.ipc_enabled:
                mechanics.update(
                    bond="IPC soft position constraint on basal vertices",
                    ipc_bond_strength=IPC_BOND_STRENGTH,
                    fem_model="Stable Neo-Hookean",
                    finger_feedback="Previous tick IPC contact wrench",
                )
            else:
                mechanics.update(
                    sap_iterations=SAP_ITERS,
                    pcg_iterations=PCG_ITERS,
                    rigid_integrator="Euler",
                    bond="FEM basal vertex constraints attached to each finger",
                    finger_feedback="Previous tick SAP contact wrench",
                    hydroelastic_modulus_pa=GRASP_HYDROELASTIC_MODULUS_PA,
                )
        if self.ipc_enabled:
            mechanics["ipc_contact_distance_m"] = IPC_CONTACT_DISTANCE_M
            mechanics["ipc_linear_system_solver"] = "linear_pcg"
        report: dict[str, Any] = {
            "scenario": "franka_grasp" if self.preset else "franka_rigid",
            "task": self.task.name,
            "seed": seed,
            "success": success,
            "planner": self.planner_name,
            "sensor": self.sensor,
            "backend": self.backend,
            "steps": len(self.actions),
            "evaluation_step": self.steps,
            "step_s": STEP_S,
            "save_every": self.save_every,
            "sensors": {},
            "actors": list(self.task.actors),
            "actor_materials": {name: MATERIALS[name] for name in self.task.actors},
            "lighting": MANIFEST["illumination"],
            "plate_material": "Cherry",
            "object_size_m": contact_mesh.extents.tolist(),
            "mechanics": mechanics,
            "target_world": self.task.record_target.tolist(),
            "final_object_in_target": (
                np.linalg.inv(self.task.record_target) @ self.obj
            ).tolist(),
            "final_in_hand_z_m": float((np.linalg.inv(self.tcp) @ self.obj)[2, 3]),
            "approach_world": self.task.approach.tolist()
            if self.task.approach is not None
            else None,
            "turn_rad": -getattr(self.task, "key_rotation", 0.0),
            "expert_parameters": self.task.metadata,
            "slot_initial": self.slot_initial.tolist()
            if self.slot_initial is not None
            else None,
            "initial_actor_world": {
                name: frame.tolist() for name, frame in self.initial_actor_world.items()
            },
            "initial_in_hand_z_m": float(self.initial_z),
            "policy_action_limit": self.task.limit,
            "control_qpos": "Row i advances physics step i to i+1. Seven arm positions in rad and a symmetric finger position in m.",
            "source_revision": "univtac/UniVTAC@0dafa10262e22f486f160a55d6f11aeab12d8e7b",
            "grasp_world": self.grasp_world.tolist(),
            "robot_asset": ROBOT_ASSET,
        }
        if self.cameras:
            report["camera_intrinsics"] = self.head.intrinsics.tolist()
            report["wrist_intrinsics"] = self.wrist.intrinsics.tolist()
            report["extrinsics_convention"] = "World to camera, OpenCV axes"
        with staged(path, overwrite, "run.json") as folder, TemporaryDirectory() as tmp:
            raw = Path(tmp)
            if self.preset is not None:
                tracks = [
                    (
                        self._mounted[side].bound.rest_surface_m,
                        self._mounted[side].bound.surface_faces,
                        self._mounted[side].bound.marker_binding.faces,
                        self._mounted[side].bound.marker_binding.weights,
                        self._mounted[side].bound.metadata.get("tets"),
                    )
                    for side in SIDES
                ]
                save_finger_recordings(
                    raw,
                    report,
                    data,
                    self.frames,
                    tracks,
                    self.preset,
                    self.thickness,
                    self.substeps,
                    mechanics,
                    np.zeros(len(self.history), bool),
                    contact_source=IPC_CONTACT_SOURCE if self.ipc_enabled else None,
                    mount_translation=self.offset,
                    housing_front_translation=self.finger_offset,
                )
            np.savez(raw / "state.npz", **data)
            write_json(raw / "run.json", report)
            package(
                raw,
                folder,
                {
                    "task": self.task.name,
                    "seed": seed,
                    "sensor": self.sensor,
                    "planner": self.planner_name,
                    "recording": {
                        "level": "standard",
                        "save_every": self.save_every,
                        "cameras": self.cameras,
                    },
                },
            )
