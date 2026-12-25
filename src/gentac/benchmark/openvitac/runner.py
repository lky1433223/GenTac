"""OpenViTacTask: BaseTask adapter running OpenViTac per-tick experts in Genesis."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.spatial.transform import Rotation

from ...sim.stage_rig import STEP_S
from ..core.task import BaseTask, BaseTaskCfg
from .assets import OPENVITAC_SCENE_HOOKS
from .base import EpisodeRandomization, Task
from .mechanics import FractureMonitor
from .spec import FRANKA_PANDA_GSMINI, SceneSpec
from .world import GenesisExpertWorld

if TYPE_CHECKING:
    from ..core.env import Environment
    from ..core.scene_spec import SceneHooks

# OpenViTac runs control and success evaluation at 120 Hz (_DT = 1/120 in openvitac_cli).
OV_CONTROL_DT_S = 1.0 / 120.0
FRACTURE_AFTERMATH_STEPS = 90
SETTLE_WINDOW = 5
SETTLE_POS_EPS_M = 1e-4
SETTLE_ROT_EPS_RAD = 1e-3


def _pose_matrix(
    pos: tuple[float, float, float], quat_xyzw: tuple[float, float, float, float]
) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
    mat[:3, 3] = pos
    return mat


class OpenViTacTask(BaseTask):
    """Wrap one official OpenViTac ``Task`` and drive its per-tick expert in Genesis."""

    def __init__(self, ov_task: Task, *, seed: int = 0) -> None:
        # Stage 1 uses PandaParallelGripper; normalize any Robotiq task to Panda embodiment
        # while preserving all task geometry, randomization, expert steps, and success checks.
        if ov_task.embodiment.gripper.kind != "panda_parallel":
            ov_task = ov_task.with_embodiment(FRANKA_PANDA_GSMINI)
        self.ov_task = ov_task
        self.name = ov_task.name
        self.seed = seed
        self.cfg = BaseTaskCfg()
        self.cfg.step_lim = max(1, round(ov_task.timeout_s / OV_CONTROL_DT_S))
        self.limit = self.cfg.step_lim
        # Match OpenViTac UIPC pad-object contact friction (mu = 2.5).
        self.friction = 2.5

        self.randomization: EpisodeRandomization = ov_task.setup(seed)
        self.scene_spec: SceneSpec = ov_task.scene_spec(self.randomization)
        self.metadata: dict[str, Any] = dict(self.randomization.to_metadata())

        # Determine primary manipulated actor for preview framing and recording.
        dynamic_actors = [a for a in self.scene_spec.actors if a.dynamic]
        contact_prim = self.randomization.contact_object
        if contact_prim is None:
            contact_actor = next(
                (a for a in dynamic_actors if a.contact_object),
                dynamic_actors[0] if dynamic_actors else self.scene_spec.actors[0],
            )
            contact_prim = contact_actor.prim_path
        self.primary_prim = contact_prim

        self.actors: dict[str, np.ndarray] = {}
        for actor in dynamic_actors:
            override = self.randomization.actor_poses.get(actor.prim_path)
            pos = override.position if override is not None else actor.pos
            rot = override.quaternion_xyzw if override is not None else actor.rot
            self.actors[actor.id] = _pose_matrix(pos, rot)

        primary_actor = next(
            (a for a in self.scene_spec.actors if a.prim_path == self.primary_prim),
            dynamic_actors[0],
        )
        p_ov = self.randomization.actor_poses.get(primary_actor.prim_path)
        self.grasp = _pose_matrix(
            p_ov.position if p_ov is not None else primary_actor.pos,
            p_ov.quaternion_xyzw if p_ov is not None else primary_actor.rot,
        )

        self.fracture_monitors: dict[str, FractureMonitor] = {}
        self.world: GenesisExpertWorld | None = None
        self._success_iter: Iterator[bool] | None = None
        self._succeeded = False
        self._early_failed = False
        self._ticks = 0
        self._scratch: TemporaryDirectory[str] | None = None

    @property
    def scratch_dir(self) -> Path:
        if self._scratch is None:
            self._scratch = TemporaryDirectory(prefix=f"gentac-ov-{self.name}-")
        return Path(self._scratch.name)

    @property
    def scene_hooks(self) -> SceneHooks:
        return OPENVITAC_SCENE_HOOKS

    @property
    def needs_rigid_pairs(self) -> bool:
        return True

    @property
    def needs_fem_object_solver(self) -> bool:
        return any(a.constitution == "fem" for a in self.scene_spec.actors)

    def bind(self, env: Environment) -> None:
        self.env = env
        # Match OpenViTac's high-PD finger grip capacity (~8-12 N tangential at
        # 1.0-1.5 mm overtravel) in rigid preview mode where MJCF geom friction is 1.0.
        if env.preset is None:
            env.robot.set_dofs_kp(np.array([15000.0, 15000.0]), env.digits)
            env.robot.set_dofs_kv(np.array([100.0, 100.0]), env.digits)
            env.robot.set_dofs_force_range(
                np.array([-80.0, -80.0]), np.array([80.0, 80.0]), env.digits
            )
        self.world = GenesisExpertWorld(
            env=env,
            spec=self.scene_spec,
            expert_context=self.randomization.expert_context(),
            fracture_monitors=self.fracture_monitors,
        )
        self._success_iter = None
        self._succeeded = False
        self._early_failed = False
        self._ticks = 0

    def _advance_ov_ticks(
        self, ticks: int, phase: str, *, is_save: bool = True
    ) -> None:
        recording = self.env.recording
        self.env.recording = recording and is_save
        try:
            previous = round(self._ticks * OV_CONTROL_DT_S / STEP_S)
            self._ticks += ticks
            n_steps = round(self._ticks * OV_CONTROL_DT_S / STEP_S) - previous
            for _ in range(max(1, n_steps)):
                self.env.advance(phase)
        finally:
            self.env.recording = recording

    def reset(self) -> None:
        assert self.world is not None
        self.env.recording = False
        # Run official settle_steps with pose convergence check.
        if self.ov_task.settle_steps > 0:
            stable = 0
            prev_pos = None
            for _ in range(self.ov_task.settle_steps):
                self._advance_ov_ticks(1, "settle", is_save=False)
                pos, _ = self.world.object_pose(self.primary_prim)
                if prev_pos is not None:
                    delta = np.linalg.norm(np.asarray(pos) - np.asarray(prev_pos))
                    stable = stable + 1 if delta < SETTLE_POS_EPS_M else 0
                    if stable >= SETTLE_WINDOW:
                        break
                prev_pos = pos

        self.env.grasp_world = self.grasp
        self.env.initial_z = float((np.linalg.inv(self.env.tcp) @ self.env.obj)[2, 3])
        self.env.steps = 0
        self.env.recording = True
        self.env.capture("ready")

    def play_once(self) -> bool:
        assert self.world is not None
        policy = self.ov_task.expert(self.ov_task)
        self._success_iter = self.ov_task.success_iter(self.world)
        self._succeeded = False
        self._early_failed = False

        max_ticks = self.limit
        for tick in range(max_ticks):
            action = policy.step(self.world)
            if action is None:
                break
            self.world.arm.solve_and_command(action)
            self._advance_ov_ticks(1, "expert", is_save=True)

            # Check fracture aftermath (grasp_chip).
            if any(m.fractured for m in self.fracture_monitors.values()):
                self._early_failed = True
                for _ in range(FRACTURE_AFTERMATH_STEPS):
                    self._advance_ov_ticks(1, "fracture_aftermath", is_save=True)
                return False

            if next(self._success_iter):
                self._succeeded = True
                return True

        return self._succeeded

    def check_success(self) -> bool:
        return self._succeeded

    def check_early_stop(self) -> bool:
        return self._early_failed


__all__ = ["FRACTURE_AFTERMATH_STEPS", "OV_CONTROL_DT_S", "OpenViTacTask"]
