"""Base task lifecycle, benchmark suite abstraction, and suite registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from ...robot.planning import SOURCE_DT
from ...sim.stage_rig import STEP_S
from .actor import Actor, ActorManager
from .transforms import Pose, construct_grasp_pose

if TYPE_CHECKING:
    from ..univtac.atom import Action
    from .env import Environment

__all__ = [
    "SUITES",
    "Actor",
    "BaseTask",
    "BaseTaskCfg",
    "BenchmarkSuite",
    "Pose",
    "SuiteRegistry",
    "construct_grasp_pose",
    "get_suite",
    "register_suite",
]


class BaseTaskCfg:
    """Defaults shared by manipulation benchmark task configurations."""

    step_lim = 300
    friction: float | None = None
    use_adaptive_grasp = True
    adaptive_grasp_depth_threshold: dict[str, float] | None = None


class BaseTask:
    """Declare actors before Genesis builds, then execute the sampled task."""

    variants: tuple[str, ...] = ()
    manipulated: str

    def __init__(
        self,
        cfg: BaseTaskCfg,
        mode: str = "collect",
        render_mode: str | None = None,
        *,
        seed: int = 0,
    ) -> None:
        self.cfg = cfg
        self.mode = mode
        self.name = type(self).__module__.split(".")[-1]
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.metadata: dict[str, Any] = {}
        self.friction = cfg.friction
        self.limit = cfg.step_lim
        self._actor_manager = ActorManager()
        self.create_actors()
        self._reset_actors()
        self.primary: Actor = getattr(self, self.manipulated)
        # Genesis builds only the chosen variant, omitting parked alternatives.
        self.active_actors = [self.primary] + [
            a
            for a in self._actor_manager.actors
            if a is not self.primary and a.asset not in self.variants
        ]
        self.actors = {
            a.asset: a.initial.to_transformation_matrix() for a in self.active_actors
        }
        self.grasp = self.primary.initial.to_transformation_matrix()

    def create_noise(self, vec=(0, 0, 0), euler=(0, 0, 0)) -> Pose:
        """Sample from the same episode RNG as the task."""
        return Pose.create_noise(vec, euler, rng=self.rng)

    def bind(self, env: Environment) -> None:
        """Connect declarations to live Genesis entities."""
        from ..univtac.atom import Atom
        from ..univtac.robot_manager import RobotManager
        from ..univtac.tactile_manager import TactileManager

        self.env = env
        for actor, entity in zip(self.active_actors, env.actors, strict=True):
            actor.entity = entity
        self._robot_manager = RobotManager(env)
        self._tactile_manager = TactileManager(env)
        self.cfg.adaptive_grasp_depth_threshold = env.grasp_depth
        self.atom = Atom(self)
        self.ticks = self.atom_id = self.take_action_cnt = 0
        self.atom_tag = "reset"
        self.plan_success = True

    def reset(self) -> None:
        """Prepare the sampled scene and hand off at the demonstration boundary."""
        self.env.recording = False
        self._advance(20, is_save=False)
        self._advance(5, is_save=False)
        self.in_pre_move = True
        try:
            self.pre_move()
        finally:
            self.in_pre_move = False
        e = self.env
        if self.primary.grasp_world is not None:
            self.grasp = self.primary.grasp_world
        e.grasp_world = self.grasp
        e.initial_z = float(
            self.origin_inhand_pose[2]
            if hasattr(self, "origin_inhand_pose")
            else self._robot_manager.get_inhand_pose(self.primary)[2]
        )
        if hasattr(self, "slot_init_pose"):
            e.slot_initial = self.slot_init_pose.to_transformation_matrix()
        e.steps = 0
        e.recording = True
        e.capture("ready")

    def play_once(self) -> bool:
        """Run the concrete task demonstration and evaluate its final state."""
        self._play_once()
        success, failed = self.env.evaluate()
        return success and not failed

    def check_early_stop(self) -> bool:
        """Tasks without an early stop run to completion."""
        return False

    @property
    def record_target(self) -> np.ndarray:
        """Return the reference used for the recorded relative object pose."""
        for key in ("target_pose", "place_target", "hole_pose"):
            if hasattr(self, key):
                return getattr(self, key).to_transformation_matrix()
        return np.eye(4)

    @property
    def approach(self) -> np.ndarray | None:
        """Return the sampled insertion approach when present."""
        if hasattr(self, "noise_pose"):
            return self.noise_pose.to_transformation_matrix()
        if hasattr(self, "hole_pose"):
            return self.hole_pose.add_offset(
                getattr(self, "random_noise", Pose())
            ).to_transformation_matrix()
        return None

    def _step(self, is_save: bool = True) -> None:
        recording = self.env.recording
        self.env.recording = recording and is_save
        try:
            self.env.advance(self.atom_tag)
        finally:
            self.env.recording = recording

    def _advance(self, ticks: int, is_save: bool = True) -> None:
        previous = round(self.ticks * SOURCE_DT / STEP_S)
        self.ticks += ticks
        for _ in range(round(self.ticks * SOURCE_DT / STEP_S) - previous):
            self._step(is_save)

    def delay(self, steps: int = 20, is_save: bool = False) -> None:
        """Wait in upstream control ticks."""
        self.atom_tag = "delay"
        self.atom_id += 1
        self._advance(steps, is_save)

    def move(
        self,
        actions: list[Action],
        tag: str = "move",
        is_save: bool = True,
        delay: bool = True,
        constraint_pose=None,
        time_dilation_factor=None,
        gripper_depth_threshold=None,
    ) -> bool:
        """Execute the atom's ordered actions, preserving per-action waits."""
        self.atom_id += 1
        self.atom_tag = tag
        for action in actions:
            if action.action == "move":
                path, velocity = self._robot_manager.plan_arm(
                    action.target_pose,
                    action.args.get("pre_dis"),
                    action.args.get("constraint_pose", constraint_pose),
                    action.args.get("time_dilation_factor", time_dilation_factor),
                )
                for q, v in zip(path, velocity, strict=True):
                    self._robot_manager.set_arm(q, v, tag)
                    self._advance(1, is_save)
            elif action.action == "gripper":
                goal = self._robot_manager.gripper_percent2qpos(
                    action.target_gripper_pos
                )
                threshold = action.args.get(
                    "gripper_depth_threshold", gripper_depth_threshold
                )
                if self.cfg.use_adaptive_grasp:
                    sequence = self.adaptive_set_gripper(goal, threshold)
                else:
                    sequence = self._robot_manager.plan_gripper(goal)
                for q, v, phase in sequence:
                    self._robot_manager.set_gripper(q, v, phase)
                    self._advance(1, is_save)
            else:
                raise ValueError(f"Unsupported expert action {action.action}")
            if self.env.recording and is_save:
                self.env.capture(tag)
            if delay:
                self.delay(10, is_save)
        return True

    def adaptive_set_gripper(self, qpos: float, depth_threshold: float | None = None):
        """Close on feedback and finish at the last measured opening."""
        last = self._robot_manager.get_gripper_qpos()
        opening = last < qpos
        phase = "open" if opening else "close"
        for _ in range(1000):
            current = self._robot_manager.get_gripper_qpos()
            step = self._tactile_manager.gripper_step(opening, depth_threshold)
            if step is None or np.isclose(current, qpos, atol=1e-5):
                last = current
                break
            target = (
                qpos
                if abs(current - qpos) < step
                else current + (step if opening else -step)
            )
            last = current
            yield target, (target - current) / SOURCE_DT, phase
        yield last, 0.0, phase

    def gravity_rotate(
        self, actor: Actor, target_vec, target_axis=(0, 0, 1), is_save: bool = True
    ):
        """Modulate the grip every five ticks while gravity turns the object."""
        if self.plan_success is False:
            return False

        max_steps = 200
        omega_threshold = 0.05

        target_axis = np.array(target_axis).reshape(3, 1)

        def get_axis():
            axis = (
                actor.get_pose().to_transformation_matrix()[:3, :3] @ target_axis
            ).reshape(-1)
            axis /= np.linalg.norm(axis)
            return axis

        target_vec = np.array(target_vec) / np.linalg.norm(target_vec)
        last_z = get_axis()
        last_theta = np.arccos(np.dot(last_z, target_vec))
        for _ in range(max_steps):
            curr_z = get_axis()
            curr_qpos = self._robot_manager.get_gripper_qpos()
            loosen, tighten = self.env.feedback.rotation_limits()

            theta = np.arccos(np.dot(curr_z, target_vec))
            if theta < 0.05 or theta > last_theta:
                break
            omega = theta - last_theta
            last_theta = theta

            if np.abs(omega) < omega_threshold:
                if loosen:
                    curr_qpos += 0.0001
            elif tighten:
                curr_qpos -= 0.0001

            self._robot_manager.set_gripper(curr_qpos, 0.0, "gravity_rotate")
            self._advance(5, is_save)
        self.move(self.atom.close_gripper())

    def gripper_rotate(
        self, actor: Actor, theta: float, steps: int = 6, is_save: bool = True
    ):
        """Orbit the current object centre while preserving the hand orientation."""
        from ..univtac.atom import Action

        if self.plan_success is False:
            return False

        for _ in range(steps):
            rpy = [0, theta / steps, 0]
            actor_pose = actor.get_pose()
            gripper_center_pose = self._robot_manager.get_gripper_center_pose()
            new_gripper_center = gripper_center_pose.add_rotation(rpy, coord=actor_pose)
            new_gripper_center.q = gripper_center_pose.q.copy()
            new_target_pose = self._robot_manager.gripper_center_to_ee(
                new_gripper_center
            )
            self.move(
                [Action(action="move", target_pose=new_target_pose)],
                tag="rotate",
                is_save=is_save,
                delay=False,
                time_dilation_factor=0.5,
            )

    def try_forward(
        self,
        actor: Actor,
        dis: float = 0.01,
        delta_d: float = 0.004,
        is_save: bool = True,
    ) -> bool:
        """Probe along local Z until the object travels less than one increment."""
        if self.plan_success is False:
            return False

        actor_last_pose = actor.get_pose()
        max_trials = int(np.ceil(np.abs(dis / delta_d)))
        delta = np.sign(dis) * delta_d
        for _ in range(max_trials):
            self.move(
                self.atom.move_by_displacement(z=delta, xyz_coord="local"),
                tag="try_forward",
                is_save=is_save,
                delay=False,
            )
            actor_pose = actor.get_pose()
            if np.linalg.norm(actor_pose.p - actor_last_pose.p) < np.abs(delta):
                return False
            actor_last_pose = actor_pose
        return True


class BenchmarkSuite(ABC):
    """Abstract benchmark suite grouping named manipulation tasks."""

    name: ClassVar[str]
    tasks: ClassVar[tuple[str, ...]]

    @abstractmethod
    def sample(self, task_name: str, seed: int) -> BaseTask:
        """Sample a deterministic task instance for ``task_name`` and ``seed``."""


class SuiteRegistry:
    """Registry mapping suite identifiers to ``BenchmarkSuite`` instances."""

    def __init__(self) -> None:
        self._classes: dict[str, type[BenchmarkSuite]] = {}
        self._instances: dict[str, BenchmarkSuite] = {}

    def register[T: BenchmarkSuite](self, cls: type[T]) -> type[T]:
        """Register a ``BenchmarkSuite`` subclass under its declared ``name``."""
        if not isinstance(cls, type) or not issubclass(cls, BenchmarkSuite):
            raise TypeError(f"{cls!r} must be a BenchmarkSuite subclass")
        suite_name = getattr(cls, "name", "")
        if not isinstance(suite_name, str) or not suite_name:
            raise ValueError(
                f"{cls.__name__} must define a non-empty class attribute 'name'"
            )
        if suite_name in self._classes and self._classes[suite_name] is not cls:
            raise ValueError(f"Benchmark suite {suite_name!r} is already registered")
        self._classes[suite_name] = cls
        self._instances.pop(suite_name, None)
        return cls

    def names(self) -> tuple[str, ...]:
        """Return registered benchmark suite names in registration order."""
        return tuple(self._classes)

    def get(self, name: str) -> BenchmarkSuite:
        """Look up the singleton ``BenchmarkSuite`` instance for ``name``."""
        if name not in self._classes:
            raise ValueError(
                f"Unknown benchmark suite {name!r}, choose from {', '.join(self._classes)}"
            )
        if name not in self._instances:
            self._instances[name] = self._classes[name]()
        return self._instances[name]

    def __contains__(self, name: object) -> bool:
        return name in self._classes

    def __iter__(self) -> Iterator[str]:
        return iter(self._classes)

    def __len__(self) -> int:
        return len(self._classes)


_REGISTRY = SuiteRegistry()
SUITES: tuple[str, ...] = ()


def register_suite[T: BenchmarkSuite](cls: type[T]) -> type[T]:
    """Class decorator registering a ``BenchmarkSuite`` subclass globally."""
    global SUITES
    registered = _REGISTRY.register(cls)
    SUITES = _REGISTRY.names()
    return registered


def get_suite(name: str) -> BenchmarkSuite:
    """Look up a registered ``BenchmarkSuite`` by name."""
    return _REGISTRY.get(name)
