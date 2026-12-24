"""Franka pose conversions using the mounted Genesis finger geometry."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ...robot.planning import SOURCE_DT
from ..core.transforms import Pose

if TYPE_CHECKING:
    from ..core.actor import Actor
    from ..core.env import Environment


class RobotManager:
    """Expose the UniVTAC hand and gripper frames in the Genesis world."""

    gripper_max_qpos = 0.039

    def __init__(self, env: Environment) -> None:
        self.env = env
        self.origin_pose = self.get_gripper_center_pose()

    def get_ee_pose(self) -> Pose:
        """Read the actual Franka hand link."""
        from ..core.env import transform

        return Pose.from_matrix(transform(self.env.planner.hand))

    def get_gripper_center_pose(self) -> Pose:
        """Return the current centre between the pads."""
        return Pose.from_matrix(self.env.tcp)

    def gripper_center_to_ee(self, gripper_center_pose: Pose) -> Pose:
        """Map a pad-centre target to the hand."""
        return Pose.from_matrix(
            gripper_center_pose.to_transformation_matrix()
            @ self.env.planner.tcp_to_hand
        )

    def ee_to_gripper_center(self, ee_pose: Pose) -> Pose:
        """Map a hand target to the planner's TCP."""
        return Pose.from_matrix(
            ee_pose.to_transformation_matrix() @ self.env.planner.hand_to_tcp
        )

    def get_inhand_pose(self, actor: Actor) -> Pose:
        """Read the object in the moving gripper frame."""
        return actor.get_pose().rebase(self.get_gripper_center_pose())

    def get_gripper_qpos(self) -> float:
        """Return measured single-finger opening in metres."""
        return float(self.env.qpos[7])

    def get_grasp_perfect_direction(self) -> str:
        """Use UniVTAC's default candidate preference."""
        return "top_down"

    def plan_arm(self, target: Pose, pre_dis, constraint_pose, time_dilation_factor):
        """Translate an upstream hand goal to a Genesis pad-centre path."""
        return self.env.planner.path(
            self.env.qpos,
            self.env.tcp,
            self.ee_to_gripper_center(target).to_transformation_matrix(),
            scale=time_dilation_factor or 1.0,
            pre_dis=pre_dis,
            hold=constraint_pose,
        )

    def set_arm(self, q, velocity, phase: str) -> None:
        """Keep the current finger command during an arm motion."""
        self.env.set_expert_target(
            np.r_[q, self.env.command[7]], np.r_[velocity, 0.0], phase
        )

    def set_gripper(self, q: float, velocity: float, phase: str) -> None:
        """Drive the two finger joints symmetrically."""
        self.env.set_expert_target(
            np.r_[self.env.command[:7], q], np.r_[np.zeros(7), velocity], phase
        )

    def gripper_percent2qpos(self, percentage: float) -> float:
        """Convert a normalized opening to a single-finger displacement."""
        return percentage * self.gripper_max_qpos

    def plan_gripper(self, goal: float):
        """Generate the original fixed-opening sequence for classification."""
        start = self.get_gripper_qpos()
        count = int(np.ceil(abs(goal - start) / 0.0005))
        for q in np.linspace(start, goal, count):
            yield (
                q,
                np.clip((q - start) / SOURCE_DT, -0.0001, 0.0001),
                "open" if goal > start else "close",
            )
