"""Film the UniVTAC expert with the stock rigid Panda, including preparation."""

from pathlib import Path

import genesis as gs
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import grasp
from ..bench import STEP_S
from ..media import encode
from ..recording import staged, write_json
from .assets import add_support, lighting
from .environment import add_actors, transform
from .expert import Expert
from .planning import Planner, PlanningError, pose
from .tasks import Task, sample


class RigidPreview:
    """Rigid Panda with a Genesis contact force sensor on each finger."""

    rigid_only = True
    hand_offset = 0.1014
    recording = False
    initial_z = None
    slot_initial = None

    def __init__(
        self, scene: gs.Scene, task: Task, planner: str, *, live: bool = False
    ) -> None:
        self.live = live
        self.paused = False
        self.scene = scene
        self.task = task
        add_support(scene)
        self.robot = scene.add_entity(
            gs.morphs.MJCF(file=grasp._ROBOT_ASSET, collision=True),
            material=gs.materials.Rigid(gravity_compensation=1.0),
            name="franka",
        )
        self.actors, _, _ = add_actors(scene, task, None)
        object_links = {link.idx for link in self.actors[0].links}
        ignored_links = tuple(
            link.idx
            for link in scene.rigid_solver.links
            if link.idx not in object_links
        )
        self.force_sensors = tuple(
            scene.add_sensor(
                gs.sensors.ContactForce(
                    entity_idx=self.robot.idx,
                    link_idx_local=self.robot.get_link(name).idx_local,
                    filter_link_idx=ignored_links,
                )
            )
            for name in grasp._FINGERS
        )
        if not live:
            x = task.grasp[0, 3]
            self.wide = scene.add_camera(
                res=(640, 480),
                pos=(1.25, -1.3, 0.85),
                lookat=(0.32, 0, 0.32),
                fov=36,
                GUI=False,
            )
            self.detail = scene.add_camera(
                res=(640, 480),
                pos=(x + 0.36, -0.48, 0.29),
                lookat=(x + 0.04, 0, 0.085),
                fov=32,
                near=0.01,
                GUI=False,
            )
        scene.build()
        self.planner = Planner(self.robot, planner, allow_contact=True)
        self.command = self.planner.solve(
            task.grasp @ pose([0, 0, -0.04]), grasp._JOINT_START
        )
        self.command[7:] = 0.039
        self.arm, self.digits = grasp._configure_robot(self.robot, self.command)
        self.frames = []
        self.steps = 0
        self.elapsed = 0
        self.capture("start")

    @property
    def tcp(self) -> np.ndarray:
        """Return the unmodified Panda fingertip centre."""
        return transform(self.planner.hand) @ pose([0, 0, self.hand_offset])

    @property
    def obj(self) -> np.ndarray:
        """Read the free manipulated body's pose."""
        return transform(self.actors[0])

    def grip_loads_n(self) -> np.ndarray:
        """Read each finger's outward load from the manipulated object, in N."""
        # Each Panda finger's local +Y is the direction its slider opens.
        return np.array(
            [max(0.0, float(sensor.read()[1])) for sensor in self.force_sensors]
        )

    def step(self, action: np.ndarray, phase: str) -> None:
        """Drive rigid joints and record at 25 Hz across the expert handoff."""
        while self.paused and self.scene.viewer.is_alive():
            self.scene.viewer.sleep(0.05)
        self.command = np.r_[action, action[7]]
        self.robot.control_dofs_position(self.command[:7], self.arm)
        self.robot.control_dofs_position(self.command[7:], self.digits)
        self.scene.step()
        self.steps += 1
        self.elapsed += 1
        if self.elapsed % 20 == 0:
            self.capture(phase)

    def capture(self, phase: str) -> None:
        """Capture synchronized full-arm and close views."""
        if self.live:
            return
        if self.frames and self.frames[-1][0] == self.elapsed:
            return
        if phase not in ("start", "end") and self.elapsed % 20:
            return
        rgb = np.hstack([cam.render(rgb=True)[0] for cam in (self.wide, self.detail)])
        self.frames.append((self.elapsed, phase, Image.fromarray(rgb)))

    def evaluate(self) -> tuple[bool, bool]:
        """Apply the pose criteria without optical depth termination."""
        return self.task.evaluate(
            self.obj,
            self.tcp,
            transform(self.actors[-1]),
            self.initial_z,
            hand_offset=self.hand_offset,
            slot_initial=self.slot_initial,
        )

    def frame(self, index: int) -> Image.Image:
        """Label a preview frame with the action and simulation clock."""
        step, phase, rgb = self.frames[index]
        im = Image.new("RGB", (1280, 534), "#112136")
        im.paste(rgb, (0, 54))
        draw = ImageDraw.Draw(im)
        font = ImageFont.load_default(size=22)
        draw.text(
            (22, 13),
            f"GenTac   /   {self.task.name}    ·    Rigid Panda",
            font=font,
            fill="white",
        )
        draw.text((662, 13), phase.replace("_", " ").upper(), font=font, fill="#73e4cb")
        draw.text(
            (1254, 26), f"{step * STEP_S:.2f} s", font=font, anchor="rm", fill="white"
        )
        return im


def preview(
    output: Path,
    task: str,
    seed: int = 0,
    planner: str = "genesis",
    overwrite: bool = False,
) -> Path:
    """Film one attempt, preserving partial motion on planning failure."""
    if not gs._initialized:
        gs.init(backend=gs.cpu, precision="64", logging_level="error", seed=seed)
    with staged(output, overwrite, "run.json") as folder:
        scene = gs.Scene(
            show_viewer=False,
            sim_options=gs.options.SimOptions(dt=STEP_S, substeps=2),
            vis_options=lighting(),
        )
        try:
            env = RigidPreview(scene, sample(task, seed), planner)
            expert = Expert(env, seed)
            report = {
                "task": task,
                "seed": seed,
                "sensor": "genesis-contact-force",
                "backend": "genesis-rigid",
                "planner": planner,
                "fps": 25,
            }
            try:
                expert.prepare()
                expert.run()
                report["completed"] = True
            except PlanningError as exc:
                report.update(completed=False, planning_error=str(exc))
                print(exc)
            env.capture("end")
            report["frames"] = len(env.frames)
            report["duration_s"] = env.elapsed * STEP_S
            encode(folder / "preview.mp4", len(env.frames), env.frame, fps=25)
            write_json(folder / "run.json", report)
        finally:
            scene.destroy()
    return output / "preview.mp4"


def view_expert(task: str, seed: int = 0, planner: str = "genesis") -> None:
    """Loop the rigid expert in the interactive Genesis viewer until closed."""
    from genesis.vis.keybindings import Key, Keybind

    if not gs._initialized:
        gs.init(backend=gs.cpu, precision="64", logging_level="error", seed=seed)
    initial = sample(task, seed)
    x = initial.grasp[0, 3]
    scene = gs.Scene(
        show_viewer=True,
        viewer_options=gs.options.ViewerOptions(
            run_in_thread=False,
            res=(1100, 720),
            refresh_rate=30,
            realtime_factor=0.65,
            camera_pos=(x + 0.55, -0.85, 0.52),
            camera_lookat=(x - 0.06, 0, 0.19),
            camera_fov=35,
        ),
        sim_options=gs.options.SimOptions(dt=STEP_S, substeps=2),
        vis_options=lighting(),
    )
    try:
        env = RigidPreview(scene, initial, planner, live=True)
        start = env.command.copy()

        def toggle_pause():
            env.paused = not env.paused

        scene.viewer.register_keybinds(
            Keybind(name="Pause expert", key=Key.SPACE, callback=toggle_pause)
        )
        print(f"Viewer ready · {task} · Space to pause or resume", flush=True)
        while scene.viewer.is_alive():
            expert = Expert(env, seed)
            try:
                expert.prepare()
                expert.run()
            except PlanningError as exc:
                print(exc, flush=True)
            print("Attempt ended", flush=True)
            scene.viewer.sleep(1.5)
            if not scene.viewer.is_alive():
                break
            scene.reset()
            env.task = sample(task, seed)
            env.command = start.copy()
            env.robot.set_qpos(env.command)
            env.steps = env.elapsed = 0
            env.recording = False
            env.initial_z = env.slot_initial = None
    except gs.GenesisException as exc:
        if "Viewer closed" not in str(exc):
            raise
    finally:
        scene.destroy()
