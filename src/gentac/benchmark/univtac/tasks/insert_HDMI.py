# ruff: noqa: N999 -- Preserve the upstream task identifier.
from typing import Literal

import numpy as np

from ..base_task import BaseTaskCfg, Pose, construct_grasp_pose
from ..base_task import UniVTACTask as BaseTask


class TaskCfg(BaseTaskCfg):
    step_lim = 600
    friction = 2.5


class Task(BaseTask):
    manipulated = "prism"

    def __init__(
        self,
        cfg: BaseTaskCfg,
        mode: Literal["collect", "eval"] = "collect",
        render_mode: str | None = None,
        **kwargs,
    ):
        super().__init__(cfg, mode, render_mode, **kwargs)

    def create_actors(self):
        base_pose = Pose([0.55, 0.0, 0.002], [1, 0, 0, 0])
        prism_pose = Pose([0.4, 0.0, 0.002], [1, 0, 0, 0])

        self.slot = self._actor_manager.add_from_usd_file(
            name="slot", asset_path="HDMISlot.usd", pose=base_pose, density=1e5
        )

        self.prism = self._actor_manager.add_from_usd_file(
            name="prism", asset_path="HDMI.usd", pose=prism_pose
        )

    def _reset_actors(self):
        base_offset = self.create_noise([0.005, 0.005, 0.0])
        base_pose = Pose([0.55, 0.0, self.slot.get_pose()[2]], [1, 0, 0, 0]).add_offset(
            base_offset
        )
        self.slot.set_pose(base_pose)

    def pre_move(self):
        self.delay(10)

        self.move(self.atom.open_gripper(0.5))
        grasp_rotate = self.rng.uniform(-np.pi / 18, np.pi / 18)
        target_pose = (
            self.prism.get_pose()
            .add_bias([0, 0, 0.012])
            .add_rotation([0, grasp_rotate, 0])
        )
        target_mat = target_pose.to_transformation_matrix()
        cpose = construct_grasp_pose(
            target_pose.p, target_mat[:3, 2], target_mat[:3, 0]
        )
        cid = self.prism.register_point(cpose, type="contact")
        self.move(
            self.atom.grasp_actor(self.prism, contact_point_id=cid, is_close=False)
        )
        self.move(self.atom.close_gripper())
        self.move(self.atom.move_by_displacement(z=0.02))

        self.target_pose = self.slot.get_pose().add_bias([0.0, 0.0, 0.005])
        self.hole_pose = self.slot.get_pose().add_bias([0.0, 0.0, 0.0128])
        noise = self.create_noise([0.005, 0.005, 0.0])
        self.noise_pose = self.hole_pose.add_offset(noise)
        self.move(
            self.atom.place_actor(
                self.prism,
                target_pose=self.noise_pose,
                pre_dis=0.02,
                dis=0.01,
                is_open=False,
            )
        )

    def _play_once(self):
        self.move(
            self.atom.place_actor(
                self.prism,
                target_pose=self.hole_pose,
                pre_dis=0.01,
                dis=0.002,
                is_open=False,
            ),
            time_dilation_factor=0.5,
        )
        self.move(
            self.atom.move_by_displacement(z=0.005, xyz_coord="local"),
            time_dilation_factor=0.5,
            constraint_pose=[1, 1, 1, 1, 1, 0],
        )
        self.move(
            self.atom.move_by_displacement(z=0.002, xyz_coord="local"),
            time_dilation_factor=0.5,
            constraint_pose=[1, 1, 1, 1, 1, 0],
        )
        self.delay(20, is_save=True)

    def check_success(self, z_threshold=0.005):
        prism_pose = self.prism.get_pose().rebase(self.target_pose)
        ee_pose = self._robot_manager.get_ee_pose()
        self.metadata["rel_pose"] = prism_pose.tolist()
        return (
            np.all(np.abs(prism_pose.p[0:2]) < np.array([0.005, 0.005]))
            and prism_pose.p[2] < z_threshold
            and ee_pose[2] > 0.145
            and np.dot(
                prism_pose.to_transformation_matrix()[:3, 2], np.array([0, 0, 1])
            )
            > 0.965
        )  # 15°
