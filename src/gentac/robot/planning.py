"""Franka motion planning with vertical IK, Genesis hybrid paths, and cuRobo."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from ..backends.base import Pose3D
from .base import GripperEmbodiment, to_numpy
from .franka import (
    FINGER_OFFSET,
    FINGERS,
    HAND_QUAT,
    HAND_TO_FINGER_Z,
    JOINT_START,
    FrankaManipulator,
    PandaParallelGripper,
)

SOURCE_DT = 1 / 120
# GenTac routing thresholds for individual IK segments, not UniVTAC task parameters.
DIRECT_DISTANCE_M = 0.05
DIRECT_JOINT_RAD = 0.25


class PlanningError(RuntimeError):
    """A waypoint could not be reached or connected."""


def pose(
    xyz: Sequence[float] | NDArray[np.floating],
    rpy: Sequence[float] | NDArray[np.floating] = (0.0, 0.0, 0.0),
) -> NDArray[np.float64]:
    """Construct a 4x4 SE(3) transform in metres and extrinsic XYZ radians."""
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    transform[:3, 3] = xyz
    return transform


def quat(transform: NDArray[np.floating]) -> NDArray[np.float64]:
    """Extract a Genesis scalar-first ``(w, x, y, z)`` quaternion from a 4x4 transform."""
    return np.roll(Rotation.from_matrix(transform[:3, :3]).as_quat(), 1).astype(
        np.float64
    )


def _unwrap_robot(robot: Any) -> Any:
    return robot.entity if isinstance(robot, FrankaManipulator) else robot


def _waypoints(
    current: NDArray[np.floating],
    target: NDArray[np.floating],
    pre_dis: float | None,
    hold: tuple[int, ...] | None,
    offset: NDArray[np.floating],
) -> list[NDArray[np.float64]]:
    """Approximate UniVTAC's tool-axis approach and partial-pose costs."""
    if not pre_dis and hold is None:
        return [np.asarray(target, dtype=np.float64)]
    points: list[NDArray[np.float64]] = []
    if pre_dis:
        current = target @ pose([0.0, 0.0, -pre_dis])
        points.append(current)
    # Interpolate the hand, not the TCP, so a wrist rotation holds hand XYZ.
    origin = current @ np.linalg.inv(offset)
    end = target @ np.linalg.inv(offset)
    relative = np.linalg.inv(end) @ origin
    rotvec = Rotation.from_matrix(relative[:3, :3]).as_rotvec()
    delta = np.r_[rotvec, relative[:3, 3]]
    mask = np.array(hold if hold is not None else (1, 1, 1, 1, 1, 0), dtype=bool)
    count = max(
        1,
        int(np.ceil(np.linalg.norm(delta[3:]) / 0.01)),
        int(np.ceil(np.linalg.norm(rotvec) / np.deg2rad(5))),
    )
    for i in range(1, count):
        remaining = delta * (1 - i / count)
        remaining[mask] = 0
        step = pose(remaining[3:])
        step[:3, :3] = Rotation.from_rotvec(remaining[:3]).as_matrix()
        points.append(end @ step @ offset)
    return [*points, np.asarray(target, dtype=np.float64)]


class MotionPlanner(ABC):
    """Abstract motion planner interface for Franka trajectories."""

    @abstractmethod
    def plan(self, *args: Any, **kwargs: Any) -> Any:
        """Compute joint waypoints or an interpolated trajectory."""


class VerticalWaypointPlanner(MotionPlanner):
    """Solve vertical Franka IK waypoints for offline two-finger grasp demonstrations."""

    def plan(
        self,
        mjcf_path: Path,
        elevations: Iterable[float],
        object_center: Sequence[float],
        bond_offset: NDArray[np.floating],
        opening_m: float,
        *,
        approach_m: float = 0.012,
        gripper: GripperEmbodiment | None = None,
    ) -> tuple[dict[float, NDArray[np.float64]], list[Pose3D]]:
        """Solve vertical grasp elevations in an isolated Genesis IK scene."""
        import genesis as gs

        from ..sim.session import build_scene

        embodiment = PandaParallelGripper() if gripper is None else gripper
        scene = gs.Scene(show_viewer=False, renderer=None)
        try:
            robot = FrankaManipulator.add_to_scene(
                scene,
                mjcf_path,
                material=gs.materials.Rigid(needs_coup=False, gravity_compensation=1.0),
                collision=False,
                gripper=embodiment,
            )
            build_scene(scene, capture_camera=False)
            hand_z = object_center[2] + HAND_TO_FINGER_Z + FINGER_OFFSET[2]
            waypoints: dict[float, NDArray[np.float64]] = {}
            seed = JOINT_START.copy()
            for elevation in elevations:
                seed, error = robot.solve_ik(
                    target_pos=[*object_center[:2], hand_z + elevation],
                    target_quat=HAND_QUAT,
                    seed_qpos=seed,
                    link_name="hand",
                    max_samples=4,
                    max_solver_iters=100,
                )
                if np.linalg.norm(error) > 1e-3:
                    raise RuntimeError("Franka could not reach the grasp waypoint")
                waypoint = seed.copy()
                waypoint[-2:] = opening_m
                waypoints[elevation] = waypoint
            robot.entity.set_qpos(waypoints[approach_m])
            poses = [
                robot.finger_pose(name, bond_offset)
                for name in embodiment.finger_link_names
            ]
            return waypoints, poses
        finally:
            scene.destroy()


class GenesisHybridPlanner(MotionPlanner):
    """Genesis IK + direct-or-RRTConnect hybrid arm planner for UniVTAC tasks."""

    def __init__(
        self,
        robot: Any,
        *,
        hand_to_tcp: NDArray[np.floating],
        contact_actor: Any = None,
    ) -> None:
        self.robot = _unwrap_robot(robot)
        self.hand_to_tcp = np.asarray(hand_to_tcp, dtype=np.float64)
        self.tcp_to_hand = np.linalg.inv(self.hand_to_tcp)
        self.allow_contact = contact_actor is not None
        self.allowed_pairs: set[tuple[int, int]] = set()
        if contact_actor is not None:
            self.allowed_pairs = {
                tuple(sorted((finger.idx, obj.idx)))
                for name in FINGERS
                for finger in self.robot.get_link(name).geoms
                for obj in contact_actor.geoms
            }
        self.hand = self.robot.get_link("hand")

    def solve(
        self, tcp: NDArray[np.floating], start: NDArray[np.floating]
    ) -> NDArray[np.float64]:
        """Solve hand IK while preserving both finger targets."""
        target = tcp @ self.tcp_to_hand
        solution, residual = self.robot.inverse_kinematics(
            self.hand,
            pos=target[:3, 3].copy(),
            quat=quat(target),
            init_qpos=start,
            max_samples=8,
            max_solver_iters=150,
            pos_tol=0.0001,
            rot_tol=0.001,
            return_error=True,
        )
        goal = to_numpy(solution)
        error = to_numpy(residual)
        if not np.isfinite(goal).all() or not np.linalg.norm(error) < 0.002:
            raise PlanningError(f"Unreachable TCP {tcp[:3, 3]}, residual {error}")
        goal[7:] = start[7:]
        return goal

    def _direct_clear(self, path: NDArray[np.floating]) -> bool:
        # FEM uses a collision-disabled arm. Gel contact is solved during execution.
        if not self.allow_contact:
            return True
        saved = to_numpy(self.robot.get_qpos())
        try:
            for q in path[1:]:
                self.robot.set_qpos(q, zero_velocity=False)
                if any(
                    tuple(sorted(pair)) not in self.allowed_pairs
                    for pair in self.robot.detect_collision()
                ):
                    return False
            return True
        finally:
            self.robot.set_qpos(saved, zero_velocity=False)
            self.robot.detect_collision()

    def _connect(
        self,
        start: NDArray[np.floating],
        goal: NDArray[np.floating],
        count: int,
        local: bool,
    ) -> NDArray[np.float64]:
        if local:
            direct = np.linspace(start, goal, count)
            if self._direct_clear(direct):
                return direct[:, :7]
        path, valid = self.robot.plan_path(
            qpos_start=start,
            qpos_goal=goal,
            num_waypoints=count,
            return_valid_mask=True,
            timeout=3.0,
            ignore_collision=self.allow_contact and not local,
        )
        if not valid.item():
            raise PlanningError("Genesis plan_path failed")
        return to_numpy(path)[:, :7]

    def path(
        self,
        start: NDArray[np.floating],
        current: NDArray[np.floating],
        target: NDArray[np.floating],
        *,
        scale: float,
        pre_dis: float | None,
        hold: tuple[int, ...] | None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Plan one Atom action and return arm joint positions and velocities at 120 Hz."""
        # Genesis has no PoseCostMetric. Sample the approach and constrained
        # hand motion in Cartesian space, then connect IK solutions natively.
        points = _waypoints(current, target, pre_dis, hold, self.hand_to_tcp)
        lower, upper = map(to_numpy, self.robot.get_dofs_limit())
        segments = []
        # Contact forces can push the sliders a fraction beyond their stops.
        # Only the planning copy is bounded. The solver owns the live fingers.
        q = np.asarray(start, dtype=np.float64).copy()
        q[7:] = np.clip(q[7:], lower[7:], upper[7:])
        for point in points:
            goal = self.solve(point, q)
            distance = float(np.linalg.norm(point[:3, 3] - current[:3, 3]))
            joint_delta = float(np.max(np.abs(goal[:7] - q[:7])))
            local = bool(
                distance <= DIRECT_DISTANCE_M + 1e-12
                and joint_delta <= DIRECT_JOINT_RAD
                and np.all(goal[:7] >= lower[:7])
                and np.all(goal[:7] <= upper[:7])
            )
            duration = (
                max(
                    distance / 0.16,
                    joint_delta / 1.5,
                    0.12 / len(points),
                )
                / scale
            )
            count = max(2, round(duration / SOURCE_DT) + 1)
            joints = self._connect(q, goal, count, local)
            if not np.isfinite(joints).all() or not np.allclose(
                joints[-1], goal[:7], atol=0.002
            ):
                raise PlanningError("Invalid path endpoint")
            # RRTConnect can leave a sharp detour even on a clear transfer.
            # Shortcut only while touching the workpiece, retaining the planned
            # duration and falling back to the original path on any obstruction.
            if (
                not local
                and self.allow_contact
                and any(
                    tuple(sorted(pair)) in self.allowed_pairs
                    for pair in self.robot.detect_collision()
                )
            ):
                direct = np.linspace(q, goal, count)
                if self._direct_clear(direct):
                    joints = direct[:, :7]
            segments.append(joints[1:] if segments else joints)
            q, current = goal, point
        joints = np.concatenate(segments)
        velocities = np.gradient(joints, SOURCE_DT, axis=0)
        velocities[[0, -1]] = 0
        return joints, velocities

    def plan(
        self,
        start: NDArray[np.floating],
        current: NDArray[np.floating],
        target: NDArray[np.floating],
        *,
        scale: float,
        pre_dis: float | None,
        hold: tuple[int, ...] | None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Delegate to :meth:`path`."""
        return self.path(
            start, current, target, scale=scale, pre_dis=pre_dis, hold=hold
        )


class CuRoboPlanner(MotionPlanner):
    """GPU cuRobo MotionGen arm planner using Genesis IK for single-pose queries."""

    def __init__(
        self,
        robot: Any,
        *,
        hand_to_tcp: NDArray[np.floating],
        contact_actor: Any = None,
    ) -> None:
        from curobo.util_file import get_robot_configs_path, join_path, load_yaml
        from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig

        self._ik_helper = GenesisHybridPlanner(
            robot, hand_to_tcp=hand_to_tcp, contact_actor=contact_actor
        )
        self.robot = self._ik_helper.robot
        self.hand = self._ik_helper.hand
        self.hand_to_tcp = self._ik_helper.hand_to_tcp
        self.tcp_to_hand = self._ik_helper.tcp_to_hand

        robot_cfg = load_yaml(join_path(get_robot_configs_path(), "franka.yml"))
        robot_cfg["robot_cfg"]["kinematics"]["ee_link"] = "panda_hand"
        config = MotionGenConfig.load_from_robot_config(
            robot_cfg,
            None,
            interpolation_dt=SOURCE_DT,
            position_threshold=0.001,
            rotation_threshold=0.01,
            high_precision=True,
            collision_activation_distance=0.0,
        )
        self.motion = MotionGen(config)

    def solve(
        self, tcp: NDArray[np.floating], start: NDArray[np.floating]
    ) -> NDArray[np.float64]:
        """Solve single-pose hand IK via Genesis while keeping finger targets."""
        return self._ik_helper.solve(tcp, start)

    def path(
        self,
        start: NDArray[np.floating],
        current: NDArray[np.floating],
        target: NDArray[np.floating],
        *,
        scale: float,
        pre_dis: float | None,
        hold: tuple[int, ...] | None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Plan one Atom action with cuRobo ``plan_single`` at 120 Hz."""
        del current
        from curobo.types.math import Pose
        from curobo.types.robot import JointState
        from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig, PoseCostMetric

        device = self.motion.tensor_args
        position = device.to_device(start[None, :7])
        velocity = device.to_device(to_numpy(self.robot.get_dofs_velocity())[None, :7])
        state = JointState(
            position=position,
            velocity=velocity,
            acceleration=velocity * 0,
            jerk=velocity * 0,
            joint_names=[f"panda_joint{i}" for i in range(1, 8)],
        )
        hand = target @ self.tcp_to_hand
        goal = Pose.from_list(
            np.r_[hand[:3, 3], quat(hand)].tolist(), tensor_args=device
        )
        config = MotionGenPlanConfig(max_attempts=10, time_dilation_factor=scale)
        if hold is not None:
            config.pose_cost_metric = PoseCostMetric(
                hold_partial_pose=True,
                hold_vec_weight=device.to_device(list(hold)),
                offset_position=None
                if pre_dis is None
                else device.to_device([0.0, 0.0, pre_dis]),
            )
        elif pre_dis:
            config.pose_cost_metric = PoseCostMetric.create_grasp_approach_metric(
                offset_position=pre_dis, tstep_fraction=0.6, linear_axis=2
            )
        result = self.motion.plan_single(state, goal, config)
        if not result.success.item():
            raise PlanningError("cuRobo plan_single failed")
        plan = result.get_interpolated_plan()
        return to_numpy(plan.position).reshape(-1, 7), to_numpy(plan.velocity).reshape(
            -1, 7
        )

    def plan(
        self,
        start: NDArray[np.floating],
        current: NDArray[np.floating],
        target: NDArray[np.floating],
        *,
        scale: float,
        pre_dis: float | None,
        hold: tuple[int, ...] | None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Delegate to :meth:`path`."""
        return self.path(
            start, current, target, scale=scale, pre_dis=pre_dis, hold=hold
        )


class Planner:
    """Facade selecting Genesis hybrid or cuRobo planning for the hand TCP."""

    def __init__(
        self,
        robot: Any,
        backend: str,
        *,
        hand_to_tcp: NDArray[np.floating],
        contact_actor: Any = None,
    ) -> None:
        self.backend = backend
        if backend == "genesis":
            self._impl: GenesisHybridPlanner | CuRoboPlanner = GenesisHybridPlanner(
                robot, hand_to_tcp=hand_to_tcp, contact_actor=contact_actor
            )
        elif backend == "curobo":
            self._impl = CuRoboPlanner(
                robot, hand_to_tcp=hand_to_tcp, contact_actor=contact_actor
            )
        else:
            raise ValueError("Choose genesis or curobo")
        self.robot = self._impl.robot
        self.hand = self._impl.hand
        self.hand_to_tcp = self._impl.hand_to_tcp
        self.tcp_to_hand = self._impl.tcp_to_hand
        self.allow_contact = contact_actor is not None
        self.allowed_pairs = getattr(self._impl, "allowed_pairs", set())

    def solve(
        self, tcp: NDArray[np.floating], start: NDArray[np.floating]
    ) -> NDArray[np.float64]:
        """Solve hand IK while preserving both finger targets."""
        return self._impl.solve(tcp, start)

    def path(
        self,
        start: NDArray[np.floating],
        current: NDArray[np.floating],
        target: NDArray[np.floating],
        *,
        scale: float,
        pre_dis: float | None,
        hold: tuple[int, ...] | None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Plan one Atom action and return its arm targets at the source rate."""
        return self._impl.path(
            start, current, target, scale=scale, pre_dis=pre_dis, hold=hold
        )
