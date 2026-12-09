"""Franka planning with Genesis IK and selectable joint path generation."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..bench import STEP_S
from ..grasp import _numpy


class PlanningError(RuntimeError):
    """A waypoint could not be reached or connected."""


def pose(xyz, rpy=(0, 0, 0)) -> np.ndarray:
    """Construct a world or relative transform in metres and radians."""
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
    transform[:3, 3] = xyz
    return transform


def quat(transform: np.ndarray) -> np.ndarray:
    """Get a Genesis scalar-first quaternion."""
    return np.roll(Rotation.from_matrix(transform[:3, :3]).as_quat(), 1)


class Planner:
    """Plan for the hand link using the centre between tactile pads as TCP."""

    def __init__(self, robot, backend: str, *, allow_contact: bool = False) -> None:
        self.robot = robot
        self.allow_contact = allow_contact
        self.hand = robot.get_link("hand")
        self.backend = backend
        if backend == "curobo":
            from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig

            config = MotionGenConfig.load_from_robot_config(
                "franka.yml", None, interpolation_dt=STEP_S
            )
            self.motion = MotionGen(config)
        elif backend != "genesis":
            raise ValueError("Choose genesis or curobo")

    def solve(self, tcp: np.ndarray, start: np.ndarray) -> np.ndarray:
        """Solve hand IK while preserving both finger targets."""
        target = tcp @ pose([0, 0, -0.1014])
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
        goal = _numpy(solution)
        error = _numpy(residual)
        if not np.isfinite(goal).all() or not np.linalg.norm(error) < 0.002:
            raise PlanningError(f"Unreachable TCP {tcp[:3, 3]}, residual {error}")
        goal[7:] = start[7:]
        return goal

    def path(
        self, start: np.ndarray, target: np.ndarray, duration: float
    ) -> np.ndarray:
        """Connect a TCP waypoint and resample to physics ticks."""
        goal = self.solve(target, start)
        count = max(
            2, round(duration / STEP_S), int(np.max(abs(goal - start)) / (1.5 * STEP_S))
        )
        if self.backend == "genesis":
            path, valid = self.robot.plan_path(
                qpos_start=start,
                qpos_goal=goal,
                num_waypoints=count,
                return_valid_mask=True,
                timeout=3.0,
                ignore_collision=self.allow_contact,
            )
            if not valid.item():
                raise PlanningError("Genesis plan_path failed")
            joints = _numpy(path)[:, :7]
        else:
            import torch
            from curobo.types.robot import JointState
            from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig

            def state(q):
                return JointState.from_position(
                    torch.as_tensor(q[None, :7], device="cuda", dtype=torch.float32)
                )

            result = self.motion.plan_single_js(
                state(start), state(goal), MotionGenPlanConfig()
            )
            if not result.success.item():
                raise PlanningError("cuRobo plan_single_js failed")
            joints = _numpy(result.get_interpolated_plan().position).reshape(-1, 7)
            count = max(count, len(joints))
        if not np.isfinite(joints).all() or not np.allclose(
            joints[-1], goal[:7], atol=0.002
        ):
            raise PlanningError("Invalid path endpoint")
        t = np.linspace(0, 1, count)
        source = np.linspace(0, 1, len(joints))
        return np.column_stack(
            [np.interp(t * t * (3 - 2 * t), source, col) for col in joints.T]
        )
