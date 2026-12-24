"""UniVTAC action objects and task-level manipulation helpers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

from ..core.transforms import Pose, _quat_from_matrix, get_place_pose

if TYPE_CHECKING:
    from ..core.task import BaseTask


GRASP_DIRECTION_DIC = {
    "left": [0, 0, 0, -1],
    "front_left": [-0.383, 0, 0, -0.924],
    "front": [-0.707, 0, 0, -0.707],
    "front_right": [-0.924, 0, 0, -0.383],
    "right": [-1, 0, 0, 0],
    "top_down": [-0.5, 0.5, -0.5, -0.5],
    "down_right": [-0.707, 0, -0.707, 0],
    "down_left": [0, 0.707, 0, -0.707],
    "top_down_little_left": [-0.353523, 0.61239, -0.353524, -0.61239],
    "top_down_little_right": [-0.61239, 0.353523, -0.61239, -0.353524],
    "left_arm_perf": [-0.853532, 0.146484, -0.353542, -0.3536],
    "right_arm_perf": [-0.353518, 0.353564, -0.14642, -0.853568],
}


def cal_quat_dis(q1, q2) -> float:
    """Geodesic angular distance in radians between two quaternions."""
    a, b = np.asarray(q1, float), np.asarray(q2, float)
    return float(
        2
        * np.arccos(
            np.clip(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)
        )
    )


class Action:
    """One upstream-style move or gripper command."""

    def __init__(
        self,
        action: Literal["move", "open", "close", "gripper", "all"],
        target_pose: Pose | None = None,
        target_gripper_pos: float | None = None,
        **args,
    ) -> None:
        self.args = args
        self.target_pose = target_pose
        self.target_gripper_pos = target_gripper_pos
        if action == "move":
            if target_pose is None:
                raise ValueError("target_pose required for move")
            self.action = "move"
        elif action in ("open", "close", "gripper"):
            self.action = "gripper"
            if target_gripper_pos is None:
                target_gripper_pos = 1.0 if action == "open" else 0.0
            self.target_gripper_pos = target_gripper_pos
        elif action == "all":
            if target_pose is None or target_gripper_pos is None:
                raise ValueError("pose and gripper target required")
            self.action = action
        else:
            raise ValueError(f"Invalid action {action!r}")

    def __str__(self) -> str:
        return f"{self.action}({self.target_pose if self.action == 'move' else self.target_gripper_pos})"


class Atom:
    """UniVTAC task action helper routed through a Genesis-backed robot manager."""

    def __init__(self, task: BaseTask) -> None:
        self.task = task
        self.robot = task._robot_manager

    def get_grasp_pose(self, actor, contact_point_id=0, pre_dis=0.0):
        if not self.task.plan_success:
            return None
        return actor.get_point("contact", contact_point_id, "pose").add_bias(
            [0, 0, -pre_dis]
        )

    def choose_grasp_pose(
        self, actor, pre_dis=0.1, target_dis=0, contact_point_id=None
    ):
        if not self.task.plan_success:
            return None, None
        ids = (
            [
                (i, None)
                for i in (
                    [contact_point_id]
                    if np.isscalar(contact_point_id)
                    else contact_point_id
                )
            ]
            if contact_point_id is not None
            else actor.iter_point("contact")
        )
        best = None
        for i, *_ in ids:
            pre = self.get_grasp_pose(actor, i, pre_dis)
            if pre is None:
                continue
            grasp = pre.add_bias([0, 0, pre_dis - target_dis])
            side = self.robot.get_grasp_perfect_direction()
            td, sd = (
                cal_quat_dis(grasp.q, GRASP_DIRECTION_DIC["top_down"]),
                cal_quat_dis(grasp.q, GRASP_DIRECTION_DIC[side]),
            )
            score = (
                0 if td < 0.15 else 1 if sd < 0.15 else 2,
                td if td < 0.15 else sd if sd < 0.15 else 0.7 * td + 0.3 * sd,
            )
            if best is None or score < best[0]:
                best = score, pre, grasp
        return (None, None) if best is None else (best[1], best[2])

    def grasp_actor(
        self,
        actor,
        pre_dis=0.1,
        dis=0,
        gripper_pos=0,
        contact_point_id=None,
        is_close=True,
    ):
        if not self.task.plan_success:
            return None
        _, grasp = self.choose_grasp_pose(actor, pre_dis, dis, contact_point_id)
        actions = [
            Action(
                "move",
                target_pose=self.robot.gripper_center_to_ee(grasp),
                pre_dis=pre_dis - dis,
            )
        ]
        if is_close:
            actions.extend(self.close_gripper(gripper_pos))
        return actions

    def get_place_pose(
        self,
        actor,
        target_pose,
        constrain="align",
        align_axis=None,
        actor_axis=(1, 0, 0),
        actor_axis_type="actor",
        functional_point_id=None,
        pre_dis=0.1,
        pre_dis_axis="grasp",
    ):
        if not self.task.plan_success:
            return None
        actor_pose = actor.get_pose()
        point = (
            actor.get_point("functional", functional_point_id, "pose")
            if functional_point_id is not None
            else actor_pose
        )
        ee = self.robot.get_ee_pose()
        placed = get_place_pose(
            point, target_pose, constrain, align_axis, actor_axis, actor_axis_type
        )
        rot = placed.R @ point.R.T
        target_point = rot @ (actor_pose.p - point.p) + placed.p
        target_grasp = rot @ ee.R
        grasp_bias = target_grasp @ (ee.R.T @ (actor_pose.p - np.asarray(ee[:3])))
        if pre_dis_axis == "grasp":
            direction = target_grasp @ (ee.R.T @ (actor_pose.p - np.asarray(ee[:3])))
        else:
            axis = (
                np.array([0.0, 0.0, 1.0])
                if pre_dis_axis == "fp"
                else np.asarray(pre_dis_axis, float)
            )
            direction = target_pose.R @ (axis / np.linalg.norm(axis))
        direction = direction / np.linalg.norm(direction)
        return Pose(
            target_point - grasp_bias - pre_dis * direction,
            _quat_from_matrix(target_grasp),
        )

    def place_actor(
        self,
        actor,
        target_pose,
        functional_point_id=None,
        pre_dis=0.1,
        dis=0.02,
        gripper_pos=1.0,
        is_open=True,
        **args,
    ):
        if not self.task.plan_success:
            return None
        place = self.get_place_pose(
            actor,
            target_pose,
            functional_point_id=functional_point_id,
            pre_dis=dis,
            **args,
        )
        actions = [Action("move", target_pose=place, pre_dis=pre_dis - dis)]
        if is_open:
            actions.extend(self.open_gripper(gripper_pos))
        return actions

    def move_by_displacement(
        self, x=0, y=0, z=0, xyz_coord="world", rpy=None, rpy_coord="local"
    ):
        pose = self.robot.get_ee_pose().add_bias([x, y, z], xyz_coord)
        if rpy is not None:
            if rpy_coord == "gripper":
                rpy_coord = self.robot.get_gripper_center_pose()
            pose = pose.add_rotation(rpy, rpy_coord)
        return [Action("move", target_pose=pose)]

    def move_to_pose(self, target_pose):
        return [Action("move", target_pose=target_pose)]

    def close_gripper(self, pos=0.0, depth_threshold="auto"):
        if depth_threshold == "auto":
            cfg = self.task.cfg
            depth_threshold = (
                cfg.adaptive_grasp_depth_threshold if cfg.use_adaptive_grasp else None
            )
        return [
            Action(
                "close", target_gripper_pos=pos, gripper_depth_threshold=depth_threshold
            )
        ]

    def open_gripper(self, pos=1.0, depth_threshold=None):
        return [
            Action(
                "open", target_gripper_pos=pos, gripper_depth_threshold=depth_threshold
            )
        ]

    def back_to_origin(self):
        return [Action("move", target_pose=self.robot.origin_pose)]

    def get_arm_pose(self):
        return self.robot.get_ee_pose()
