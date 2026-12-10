"""Franka planning with Genesis IK and selectable joint path generation."""

import numpy as np
from scipy.spatial.transform import Rotation

from ..grasp import _FINGERS, _numpy

SOURCE_DT = 1 / 120
# GenTac routing thresholds for individual IK segments, not UniVTAC task parameters.
DIRECT_DISTANCE_M = 0.05
DIRECT_JOINT_RAD = 0.25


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

    def __init__(
        self, robot, backend: str, *, hand_to_tcp: np.ndarray, contact_actor=None
    ) -> None:
        self.robot = robot
        self.hand_to_tcp = hand_to_tcp
        self.tcp_to_hand = np.linalg.inv(hand_to_tcp)
        self.allow_contact = contact_actor is not None
        self.allowed_pairs = set()
        if contact_actor is not None:
            self.allowed_pairs = {
                tuple(sorted((finger.idx, obj.idx)))
                for name in _FINGERS
                for finger in robot.get_link(name).geoms
                for obj in contact_actor.geoms
            }
        self.hand = robot.get_link("hand")
        self.backend = backend
        if backend == "curobo":
            from curobo.util_file import get_robot_configs_path, join_path, load_yaml
            from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig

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
        elif backend != "genesis":
            raise ValueError("Choose genesis or curobo")

    def solve(self, tcp: np.ndarray, start: np.ndarray) -> np.ndarray:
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
        goal = _numpy(solution)
        error = _numpy(residual)
        if not np.isfinite(goal).all() or not np.linalg.norm(error) < 0.002:
            raise PlanningError(f"Unreachable TCP {tcp[:3, 3]}, residual {error}")
        goal[7:] = start[7:]
        return goal

    def _direct_clear(self, path):
        # FEM uses a collision-disabled arm. Gel contact is solved during execution.
        if not self.allow_contact:
            return True
        saved = _numpy(self.robot.get_qpos())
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

    def _connect(self, start, goal, count, local):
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
        return _numpy(path)[:, :7]

    def path(
        self,
        start: np.ndarray,
        current: np.ndarray,
        target: np.ndarray,
        *,
        scale: float,
        pre_dis: float | None,
        hold: tuple[int, ...] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Plan one Atom action and return its arm targets at the source rate."""
        if self.backend == "curobo":
            return self._curobo(start, target, scale, pre_dis, hold)
        # Genesis has no PoseCostMetric. Sample the approach and constrained
        # hand motion in Cartesian space, then connect IK solutions natively.
        points = _waypoints(current, target, pre_dis, hold, self.hand_to_tcp)
        lower, upper = map(_numpy, self.robot.get_dofs_limit())
        segments = []
        # Contact forces can push the sliders a fraction beyond their stops.
        # Only the planning copy is bounded. The solver owns the live fingers.
        q = start.copy()
        q[7:] = np.clip(q[7:], lower[7:], upper[7:])
        for point in points:
            goal = self.solve(point, q)
            distance = np.linalg.norm(point[:3, 3] - current[:3, 3])
            joint_delta = np.max(abs(goal[:7] - q[:7]))
            local = (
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

    def _curobo(self, start, target, scale, pre_dis, hold):
        from curobo.types.math import Pose
        from curobo.types.robot import JointState
        from curobo.wrap.reacher.motion_gen import MotionGenPlanConfig, PoseCostMetric

        device = self.motion.tensor_args
        position = device.to_device(start[None, :7])
        velocity = device.to_device(_numpy(self.robot.get_dofs_velocity())[None, :7])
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
        return _numpy(plan.position).reshape(-1, 7), _numpy(plan.velocity).reshape(
            -1, 7
        )


def _waypoints(current, target, pre_dis, hold, offset):
    """Approximate UniVTAC's tool-axis approach and partial-pose costs."""
    if not pre_dis and hold is None:
        return [target]
    points = []
    if pre_dis:
        current = target @ pose([0, 0, -pre_dis])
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
    return [*points, target]
