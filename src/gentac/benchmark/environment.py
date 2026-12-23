"""Shared Genesis task environment with rigid or FEM finger feedback."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Self
from xml.etree import ElementTree

import genesis as gs
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .. import grasp
from ..bench import STEP_S, build_scene
from ..contact import contact_readings
from ..presets import get_sensor
from ..recording import package, staged, write_json
from ..tactile_camera import prepare_tactile
from ._base_task import BaseTask
from .assets import (
    ASSETS,
    MANIFEST,
    MATERIALS,
    add_support,
    apply_visual,
    lighting,
    plate_geometry,
)
from .feedback import DepthFeedback, ForceFeedback
from .ipc import (
    BOND_STRENGTH,
    CONTACT_DISTANCE_M,
    CONTACT_SOURCE,
    IPC_EPS_VELOCITY,
    IPC_PAD_ROTATION_STRENGTH,
    IPC_PAD_TRANSLATION_STRENGTH,
    BenchmarkIPC,
    benchmark_backend,
    require_ipc,
)
from .planning import Planner, pose, quat
from .preview import Preview

HOME = np.array([0.0, 0.0, 0.0, -2.46, 0.0, 2.5, 0.741, 0.02, 0.02])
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
_HAND_TO_FINGER_Z = 0.0584
# Rigid preview pad matches GelSight Mini's contact face (width, length, thickness).
_RIGID_PAD_SIZE_M = (0.02525, 0.02075, 0.006)


def _benchmark_finger_offset(gripper_offset: float, gel, housing) -> np.ndarray:
    """Place the gel front at UniVTAC's gripper_offset and inner face at y=0."""
    return np.array(
        [
            0.0,
            housing.plate_depth_m + gel.height_at(0.0),
            gripper_offset - _HAND_TO_FINGER_Z - gel.size_m[1] / 2,
        ],
        dtype=float,
    )


def _rigid_robot_asset(directory: Path, gripper_offset: float) -> Path:
    """Mount UniVTAC-aligned rigid finger pads on the Panda MJCF."""
    asset = Path(gs.__file__).parent / "assets" / grasp._ROBOT_ASSET
    model = ElementTree.parse(asset)
    model.getroot().find("compiler").set("meshdir", str(asset.parent / "assets"))
    width, length, thickness = _RIGID_PAD_SIZE_M
    center_z = gripper_offset - _HAND_TO_FINGER_Z - length / 2
    for name in grasp._FINGERS:
        finger = model.getroot().find(f".//body[@name='{name}']")
        for geom in list(finger.findall("geom")):
            cls = geom.attrib.get("class", "")
            if cls == "collision" or cls.startswith("fingertip_pad_collision_"):
                finger.remove(geom)
        ElementTree.SubElement(
            finger,
            "geom",
            name=f"{name}_pad",
            type="box",
            size=f"{width / 2} {thickness / 2} {length / 2}",
            pos=f"0 {thickness / 2} {center_z}",
            rgba="0.24 0.29 0.38 1",
        )
    path = directory / "franka_rigid.xml"
    model.write(path, encoding="unicode")
    return path


def transform(link) -> np.ndarray:
    """Read a Genesis link transform in world coordinates."""
    position, rotation = grasp._pose(link)
    result = pose(position)
    result[:3, :3] = rotation
    return result


def add_actors(
    scene: gs.Scene,
    task: BaseTask,
    coupling_friction: float | None,
    *,
    ipc: bool = False,
) -> tuple[list, list, list]:
    """Build the same task assets for rigid and FEM scenes."""
    actors = []
    meshes = []
    densities = []
    for actor in task.active_actors:
        name, frame, density = (
            actor.asset,
            actor.initial.to_transformation_matrix(),
            actor.density,
        )
        asset = ASSETS / (name + ".obj")
        densities.append(density)
        props = MATERIALS[name]
        color = (*[v / 255 for v in props["srgb8"]], props["alpha"])
        geometry = {}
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
            frame[2, 3] += max(0.0, CONTACT_DISTANCE_M - bottom)
        actor = scene.add_entity(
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
        meshes.append(apply_visual(actor, name))
        actors.append(actor)
    return actors, meshes, densities


class Environment:
    """Own one seeded scene, its robot, contact feedback and demonstration."""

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
        self.preview = None
        self.elapsed = 0
        self.paused = False
        self.slot_initial = None
        self.preset = None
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
            self.finger_offset = _benchmark_finger_offset(
                self.gripper_offset, self.preset.gel, self.preset.housing
            )
            self.offset = grasp._bond_offset(self.preset.housing, self.finger_offset)
        self.planner_name = planner
        self.save_every = save_every
        self.cameras = cameras
        self.scene = None
        self.history = []
        self.actions = []
        self.renderers = {}
        self.frames = [[], []]
        self.steps = 0
        self.recording = False
        self.grasp_world = self.task.grasp
        self.initial_z = None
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

    def _build_fem(self, folder, viewer_options):
        spec = self.preset.gel
        path, self.thickness = grasp._robot_asset(
            folder, spec, self.preset.housing, self.finger_offset
        )
        start_scene = gs.Scene(show_viewer=False, renderer=None)
        try:
            arm = grasp._add_robot(start_scene, path)
            build_scene(start_scene, capture_camera=False)
            arm.set_qpos(HOME.copy())
            poses = [
                grasp._sensor_pose(arm.get_link(name), self.offset)
                for name in grasp._FINGERS
            ]
        finally:
            start_scene.destroy()
        if self.ipc_enabled:
            self._build_ipc_scene(viewer_options)
        else:
            self.scene, self.substeps = grasp._grasp_scene(
                "fem",
                spec,
                0,
                self.cameras or self.video,
                None,
                rigid_pairs=len(self.task.actors) > 1,
                sap_iterations=SAP_ITERS,
                pcg_iterations=PCG_ITERS,
                # Genesis 1.4.6 midpoint integration can discard SAP angular impulses.
                rigid_integrator=gs.integrator.Euler,
                vis_options=lighting(),
                viewer_options=viewer_options,
            )
        scene = self.scene
        self.robot = grasp._add_robot(scene, path)
        add_support(scene, ipc=self.ipc_enabled)
        self.actors, self.meshes, self.densities = add_actors(
            scene, self.task, self.actor_coupling_friction, ipc=self.ipc_enabled
        )
        mesh_path = folder / "gel.obj"
        patch = grasp.ContactPatch.full_surface(spec, self.preset.bench_refine_levels)
        grasp.make_gel_mesh(spec, patch).export(mesh_path)
        self.gels = [
            grasp._add_fem(
                scene,
                spec,
                mesh_path,
                p,
                r,
                gs.utils.geom.R_to_quat(r.astype(float)),
                grasp._GRASP_HYDROELASTIC_MODULUS_PA,
            )
            for p, r in poses
        ]
        self.feedback = DepthFeedback(self)
        if self.ipc_enabled:
            coupler = self._bind_ipc()
            for name, gel, pose in zip(grasp._FINGERS, self.gels, poses, strict=True):
                coupler.attach_gel(gel, self.robot.get_link(name), self.offset, pose)
        return poses

    def _build_ipc_scene(self, viewer_options):
        self.substeps = 2
        self.scene = gs.Scene(
            show_viewer=self.viewer,
            viewer_options=viewer_options,
            renderer=gs.renderers.Rasterizer() if self.cameras or self.video else None,
            sim_options=gs.options.SimOptions(dt=STEP_S, substeps=self.substeps),
            rigid_options=gs.options.RigidOptions(enable_collision=False),
            coupler_options=gs.options.IPCCouplerOptions(
                contact_d_hat=CONTACT_DISTANCE_M,
                contact_constitution="ipc",
                contact_friction_enable=True,
                contact_eps_velocity=IPC_EPS_VELOCITY,
                constraint_strength_translation=IPC_PAD_TRANSLATION_STRENGTH,
                constraint_strength_rotation=IPC_PAD_ROTATION_STRENGTH,
                two_way_coupling=False,
            ),
            vis_options=lighting(),
        )

    def _bind_ipc(self) -> BenchmarkIPC:
        # Genesis dispatches on IPCCoupler; specialize the instance for this scene.
        coupler = BenchmarkIPC(self.scene, self.robot, HOME, self.actors[0])
        self.scene.sim._coupler = coupler
        return coupler

    def _build_rigid(self, folder, viewer_options):
        path = _rigid_robot_asset(folder, self.gripper_offset)
        if self.ipc_enabled:
            self._build_ipc_scene(viewer_options)
        else:
            self.substeps = 2
            self.scene = gs.Scene(
                show_viewer=self.viewer,
                viewer_options=viewer_options,
                sim_options=gs.options.SimOptions(dt=STEP_S, substeps=self.substeps),
                vis_options=lighting(),
            )
        add_support(self.scene, ipc=self.ipc_enabled)
        coupling = (
            {
                "coup_type": "two_way_soft_constraint",
                "coup_links": grasp._FINGERS,
                "friction": 1.0,
                "coup_friction": 1.0,
            }
            if self.ipc_enabled
            else {}
        )
        self.robot = self.scene.add_entity(
            gs.morphs.MJCF(file=str(path), collision=True),
            material=gs.materials.Rigid(gravity_compensation=1.0, **coupling),
            name="franka",
        )
        self.actors, self.meshes, self.densities = add_actors(
            self.scene, self.task, None, ipc=self.ipc_enabled
        )
        if self.ipc_enabled:
            self._bind_ipc()
        self.feedback = ForceFeedback(self)

    def _build(self, folder):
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
        self.arm, self.digits = grasp._configure_robot(self.robot, self.command)
        hand_to_tcp = self._grasp_frame()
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

            def toggle_pause():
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
        world_to_hand = np.linalg.inv(transform(self.robot.get_link("hand")))
        centers = []
        for name in grasp._FINGERS:
            finger = self.robot.get_link(name)
            if self.preset is None:
                vertices = np.concatenate(
                    [
                        grasp._numpy(g.get_verts())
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
                origin, rotation = grasp._sensor_pose(finger, self.offset)
                point = (
                    origin
                    + rotation[:, 2] * gel.height_at(0.0)
                    + rotation[:, 1] * (gel.size_m[1] / 2)
                )
            centers.append(point)
        # Keep the hand axes and a fixed tool frame during force control.
        center = world_to_hand @ np.r_[np.mean(centers, axis=0), 1.0]
        return pose(center[:3].round(9))

    def _add_cameras(self):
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

    def _bind_pads(self):
        spec = self.preset.gel
        self.fingers = [self.robot.get_link(name) for name in grasp._FINGERS]
        self.tracks = [
            grasp._setup_sensor(
                "fem",
                gel,
                spec,
                finger,
                frame,
                self.preset.markers.positions(spec),
                bind_vertices=not self.ipc_enabled,
            )
            for gel, finger, frame in zip(
                self.gels, self.fingers, self.pad_poses, strict=True
            )
        ]

    def reset(self) -> None:
        """Replay the same sampled scene in the live viewer."""
        self.scene.reset()
        if isinstance(self.feedback, ForceFeedback):
            self.feedback.drive_n = None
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
        return grasp._numpy(self.robot.get_qpos())

    def set_expert_target(
        self, action: np.ndarray, velocity: np.ndarray, phase: str
    ) -> None:
        """Keep force-driven fingers free to move while writing arm targets."""
        if isinstance(self.feedback, ForceFeedback):
            self.feedback.adjust_drive(phase, action[7] - self.qpos[7])
            if self.feedback.drive_n is not None:
                self.command = np.r_[action[:7], self.qpos[7:]]
                # Let the arm drive carry the load continuously during a grasp.
                # Teleporting the hand leaves a freely simulated object behind.
                self.robot.control_dofs_position_velocity(
                    action[:7], velocity[:7], self.arm
                )
                self.robot.control_dofs_force(
                    np.full(2, -self.feedback.drive_n), self.digits
                )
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
        if isinstance(self.feedback, ForceFeedback):
            self.feedback.drive_n = None
        self.command = np.r_[action, action[7]]
        self.robot.control_dofs_position(self.command[:7], self.arm)
        self.robot.control_dofs_position(self.command[7:], self.digits)
        self.advance(phase)

    def advance(self, phase: str) -> None:
        """Advance one Genesis step while retaining the current drive targets."""
        while self.paused and self.scene.viewer.is_alive():
            self.scene.viewer.sleep(0.05)
        if self.preset is not None and not self.ipc_enabled:
            for finger, (points, forces) in zip(
                self.fingers, self.contacts, strict=True
            ):
                if len(points):
                    torque = np.cross(
                        points - grasp._numpy(finger.get_pos()), forces
                    ).sum(0)
                    self.robot.apply_links_external_wrench(
                        force=forces.sum(0)[None],
                        torque=torque[None],
                        links_idx_local=[finger.idx_local],
                    )
        self.scene.step()
        if self.ipc_enabled:
            self.contacts = self.scene.sim.coupler.contacts
        elif self.preset is not None:
            self.contacts = grasp._sample_fem(self.scene, self.gels, None)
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
        for index in range(2):
            surface = self._finger(index)[2]
            rest = self.tracks[index][0]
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

    def _state(self, phase):
        row = {
            "step": self.steps,
            "time_s": self.steps * STEP_S,
            "phase": phase,
            "robot_qpos": grasp._numpy(self.robot.get_qpos()),
            "action_qpos": self.command[:8].copy(),
            "robot_link_xyz_m": grasp._numpy(self.robot.get_links_pos()),
            "robot_link_quat_wxyz": grasp._numpy(self.robot.get_links_quat()),
            "object_xyz_m": self.obj[:3, 3],
            "object_quat_wxyz": quat(self.obj),
            "tcp_world": self.tcp,
            "actor_world": np.stack([transform(actor) for actor in self.actors]),
        }
        if isinstance(self.feedback, ForceFeedback):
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

    def _finger(self, index):
        origin, rotation = grasp._sensor_pose(self.fingers[index], self.offset)
        surface, world = self.tracks[index][4]()
        points, forces = self.contacts[index]
        return (
            origin,
            rotation,
            (surface - origin) @ rotation,
            (points - origin) @ rotation,
            forces @ rotation,
            (world - origin) @ rotation,
        )

    def observe(self, *, tactile_rgb: bool = True) -> dict:
        """Read current policy inputs without exposing object poses or task labels."""
        state = self._state("policy")
        obs = {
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
        for i, side in enumerate(grasp._SIDES):
            rest, faces, indices, weights = self.tracks[i][:4]
            _, _, surface, points, forces, _ = self._finger(i)
            markers = np.einsum("kvi,kv->ki", surface[indices], weights)
            marker_rest = np.einsum("kvi,kv->ki", rest[indices], weights)
            obs[side] = {
                "surface_xyz_m": surface,
                "marker_xyz_m": markers,
                "marker_disp_m": markers - marker_rest,
                **contact_readings(
                    points, forces, self.preset.gel.size_m, (32, 24), (0.0, 0.0, 0.0)
                ),
            }
            if tactile_rgb:
                if side not in self.renderers:
                    self.renderers[side] = prepare_tactile(
                        rest, faces, marker_rest, self.preset.camera
                    )
                images, _ = self.renderers[side](
                    surface[None], markers[None], self.steps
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
        data = {k: np.stack([row[k] for row in self.history]) for k in self.history[0]}
        if any(not np.isfinite(a).all() for a in data.values() if a.dtype.kind == "f"):
            raise RuntimeError("Nonfinite benchmark state")
        data["control_qpos"] = np.asarray(self.actions).reshape(-1, 8)
        data.update(grasp._robot_mesh(self.robot))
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
        mechanics = {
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
                    ipc_bond_strength=BOND_STRENGTH,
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
                    hydroelastic_modulus_pa=grasp._GRASP_HYDROELASTIC_MODULUS_PA,
                )
        if self.ipc_enabled:
            mechanics["ipc_contact_distance_m"] = CONTACT_DISTANCE_M
            mechanics["ipc_linear_system_solver"] = "linear_pcg"
        report = {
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
            "robot_asset": grasp._ROBOT_ASSET,
        }
        if self.cameras:
            report["camera_intrinsics"] = self.head.intrinsics.tolist()
            report["wrist_intrinsics"] = self.wrist.intrinsics.tolist()
            report["extrinsics_convention"] = "World to camera, OpenCV axes"
        with staged(path, overwrite, "run.json") as folder, TemporaryDirectory() as tmp:
            raw = Path(tmp)
            if self.preset is not None:
                tracks = [(*track[:4], track[5]) for track in self.tracks]
                grasp._save_fingers(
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
                    contact_source=CONTACT_SOURCE if self.ipc_enabled else None,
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
