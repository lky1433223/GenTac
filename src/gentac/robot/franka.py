"""Franka Emika Panda manipulator wrapper and gripper embodiments."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from ..backends.base import Pose3D, quat_wxyz_to_matrix
from ..sensors.spec import GelSpec, HousingSpec
from .base import GripperEmbodiment, to_numpy
from .mjcf import (
    FINGER_OFFSET,
    FINGER_ROTATION,
    FINGERS,
    FRANKA_ROBOT_ASSET,
    HAND_TO_FINGER_Z,
    RIGID_PAD_SIZE_M,
    FrankaMjcfBuilder,
)

ROBOT_ASSET = FRANKA_ROBOT_ASSET
SIDES = ("left", "right")
OPEN_M = 0.024
JOINT_START = np.array(
    [0.0, 0.3, 0.0, -2.1, 0.0, 2.4, 0.7854, OPEN_M, OPEN_M], dtype=np.float64
)
HAND_QUAT = (0.0, 1.0, 0.0, 0.0)
HOME = np.array([0.0, 0.0, 0.0, -2.46, 0.0, 2.5, 0.741, 0.02, 0.02], dtype=np.float64)
ARM_KP = (4500.0, 4500.0, 3500.0, 3500.0, 2000.0, 1500.0, 1200.0)
ARM_KV = (450.0, 450.0, 350.0, 350.0, 200.0, 150.0, 120.0)
FINGER_KP = (2000.0, 2000.0)
FINGER_KV = (20.0, 20.0)
FINGER_FORCE_LIMIT_N = 12.0


class PandaParallelGripper(GripperEmbodiment):
    """Standard Franka Emika Panda parallel-jaw gripper embodiment."""

    name: ClassVar[str] = "panda_parallel"
    finger_link_names: ClassVar[tuple[str, ...]] = FINGERS
    finger_rotation: ClassVar[NDArray[np.float64]] = FINGER_ROTATION
    max_opening_m: ClassVar[float] = 0.04

    def prepare_mjcf(
        self,
        directory: Path,
        gel: GelSpec | None = None,
        housing: HousingSpec | None = None,
        *,
        finger_offset: NDArray[np.floating] = FINGER_OFFSET,
        rigid_gripper_offset: float | None = None,
        pad_size_m: tuple[float, float, float] = RIGID_PAD_SIZE_M,
    ) -> Path | tuple[Path, float]:
        """Build a Panda MJCF with tactile carriers or UniVTAC rigid finger pads."""
        if rigid_gripper_offset is not None:
            return FrankaMjcfBuilder.build_rigid_pad_mjcf(
                directory, rigid_gripper_offset, pad_size_m=pad_size_m
            )
        if gel is None or housing is None:
            raise ValueError(
                "Tactile MJCF generation requires both gel and housing specs"
            )
        return FrankaMjcfBuilder.build_tactile_mjcf(
            directory, gel, housing, finger_offset=finger_offset
        )

    def configure_dofs(self, entity: Any) -> list[int]:
        """Set Panda finger PD gains and +/-12 N actuator limits."""
        fingers = [
            entity.get_joint(f"finger_joint{index}").dofs_idx_local[0]
            for index in (1, 2)
        ]
        entity.set_dofs_kp(list(FINGER_KP), fingers)
        entity.set_dofs_kv(list(FINGER_KV), fingers)
        entity.set_dofs_force_range(
            [-FINGER_FORCE_LIMIT_N, -FINGER_FORCE_LIMIT_N],
            [FINGER_FORCE_LIMIT_N, FINGER_FORCE_LIMIT_N],
            fingers,
        )
        return fingers

    def bond_offset(
        self,
        housing: HousingSpec,
        finger_offset: NDArray[np.floating] | None = None,
    ) -> NDArray[np.float64]:
        """Offset from the authored finger frame origin to the gel's bonded face."""
        base = (
            FINGER_OFFSET
            if finger_offset is None
            else np.asarray(finger_offset, dtype=np.float64)
        )
        return base + self.finger_rotation[:, 2] * housing.plate_depth_m

    @staticmethod
    def benchmark_finger_offset(
        gripper_offset: float,
        gel: GelSpec,
        housing: HousingSpec,
    ) -> NDArray[np.float64]:
        """Place the gel front at UniVTAC's ``gripper_offset`` and inner face at y=0."""
        return np.array(
            [
                0.0,
                housing.plate_depth_m + gel.height_at(0.0),
                gripper_offset - HAND_TO_FINGER_Z - gel.size_m[1] / 2,
            ],
            dtype=np.float64,
        )

    def finger_pose(
        self,
        entity: Any,
        link_name: str,
        offset: NDArray[np.floating],
    ) -> Pose3D:
        """Compute the world-frame sensor pose mounted on ``link_name``."""
        link = entity.get_link(link_name)
        position = to_numpy(link.get_pos()).reshape(3)
        rotation = quat_wxyz_to_matrix(to_numpy(link.get_quat()).reshape(4))
        offset_vec = np.asarray(offset, dtype=np.float64).reshape(3)
        return Pose3D(
            position=position + rotation @ offset_vec,
            rotation=rotation @ self.finger_rotation,
        )


class Robotiq2F85Gripper(GripperEmbodiment):
    """Reserved gripper embodiment for OpenViTac ``franka_robotiq_*`` suites."""

    name: ClassVar[str] = "robotiq_2f85"
    finger_link_names: ClassVar[tuple[str, ...]] = (
        "left_inner_finger_pad",
        "right_inner_finger_pad",
    )
    finger_rotation: ClassVar[NDArray[np.float64]] = FINGER_ROTATION
    max_opening_m: ClassVar[float] = 0.085

    def prepare_mjcf(
        self,
        directory: Path,
        gel: GelSpec | None = None,
        housing: HousingSpec | None = None,
        **kwargs: Any,
    ) -> Path | tuple[Path, float]:
        """Raise ``NotImplementedError`` until Robotiq 2F-85 MJCF assets are integrated."""
        del directory, gel, housing, kwargs
        raise NotImplementedError(
            "Robotiq2F85Gripper MJCF assembly is reserved for OpenViTac embodiments "
            "and is not yet implemented."
        )

    def configure_dofs(self, entity: Any) -> list[int]:
        """Raise ``NotImplementedError`` until Robotiq 2F-85 actuation is integrated."""
        del entity
        raise NotImplementedError(
            "Robotiq2F85Gripper DOF configuration is reserved for OpenViTac "
            "embodiments and is not yet implemented."
        )

    def bond_offset(
        self,
        housing: HousingSpec,
        finger_offset: NDArray[np.floating] | None = None,
    ) -> NDArray[np.float64]:
        """Compute gel bonded-face offset along the pad normal in the finger frame."""
        base = (
            np.zeros(3, dtype=np.float64)
            if finger_offset is None
            else np.asarray(finger_offset, dtype=np.float64)
        )
        return base + self.finger_rotation[:, 2] * housing.plate_depth_m

    def finger_pose(
        self,
        entity: Any,
        link_name: str,
        offset: NDArray[np.floating],
    ) -> Pose3D:
        """Compute the world-frame sensor pose mounted on ``link_name``."""
        link = entity.get_link(link_name)
        position = to_numpy(link.get_pos()).reshape(3)
        rotation = quat_wxyz_to_matrix(to_numpy(link.get_quat()).reshape(4))
        offset_vec = np.asarray(offset, dtype=np.float64).reshape(3)
        return Pose3D(
            position=position + rotation @ offset_vec,
            rotation=rotation @ self.finger_rotation,
        )


class FrankaManipulator:
    """High-level wrapper around a Genesis Franka ``RigidEntity`` and its gripper."""

    def __init__(
        self,
        entity: Any,
        gripper: GripperEmbodiment | None = None,
        *,
        hand_to_tcp: NDArray[np.floating] | None = None,
    ) -> None:
        self.entity = entity
        self.gripper: GripperEmbodiment = (
            PandaParallelGripper() if gripper is None else gripper
        )
        self.hand_to_tcp: NDArray[np.float64] = (
            np.eye(4, dtype=np.float64)
            if hand_to_tcp is None
            else np.asarray(hand_to_tcp, dtype=np.float64).copy()
        )
        self.arm_dofs: list[int] = []
        self.finger_dofs: list[int] = []

    @classmethod
    def add_to_scene(
        cls,
        scene: Any,
        mjcf_path: Path,
        *,
        material: Any,
        collision: bool = False,
        name: str = "franka",
        gripper: GripperEmbodiment | None = None,
        hand_to_tcp: NDArray[np.floating] | None = None,
    ) -> FrankaManipulator:
        """Load a patched Franka MJCF into ``scene`` and wrap the resulting entity."""
        import genesis as gs

        entity = scene.add_entity(
            gs.morphs.MJCF(file=str(mjcf_path), collision=collision),
            material=material,
            name=name,
        )
        return cls(entity, gripper=gripper, hand_to_tcp=hand_to_tcp)

    def configure(
        self, start_qpos: NDArray[np.floating]
    ) -> tuple[list[int], list[int]]:
        """Apply initial joint positions, arm PD gains, and gripper actuator limits."""
        self.entity.set_qpos(start_qpos)
        self.arm_dofs = [
            self.entity.get_joint(f"joint{index}").dofs_idx_local[0]
            for index in range(1, 8)
        ]
        self.entity.set_dofs_kp(list(ARM_KP), self.arm_dofs)
        self.entity.set_dofs_kv(list(ARM_KV), self.arm_dofs)
        self.finger_dofs = self.gripper.configure_dofs(self.entity)
        return self.arm_dofs, self.finger_dofs

    def qpos(self) -> NDArray[np.float64]:
        """Return the measured arm and gripper joint positions."""
        return to_numpy(self.entity.get_qpos())

    def link_pose(self, link_name: str) -> Pose3D:
        """Return the world-frame ``Pose3D`` of the named Franka link."""
        link = self.entity.get_link(link_name)
        return Pose3D.from_quat_wxyz(
            to_numpy(link.get_pos()).reshape(3),
            to_numpy(link.get_quat()).reshape(4),
        )

    def hand_pose(self) -> Pose3D:
        """Return the world-frame ``Pose3D`` of the Franka ``hand`` link."""
        return self.link_pose("hand")

    def tcp_pose(self) -> Pose3D:
        """Return the world-frame ``Pose3D`` of the TCP derived from ``hand_to_tcp``."""
        hand = self.hand_pose()
        hand_mat = np.eye(4, dtype=np.float64)
        hand_mat[:3, :3] = hand.rotation
        hand_mat[:3, 3] = hand.position
        tcp_mat = hand_mat @ self.hand_to_tcp
        return Pose3D(position=tcp_mat[:3, 3], rotation=tcp_mat[:3, :3])

    def finger_pose(self, link_name: str, offset: NDArray[np.floating]) -> Pose3D:
        """Return the world-frame sensor pose on ``link_name`` at ``offset``."""
        return self.gripper.finger_pose(self.entity, link_name, offset)

    def solve_ik(
        self,
        target_pos: NDArray[np.floating] | Sequence[float],
        target_quat: NDArray[np.floating] | Sequence[float],
        seed_qpos: NDArray[np.floating],
        *,
        link_name: str = "hand",
        max_samples: int = 8,
        max_solver_iters: int = 150,
        pos_tol: float | None = None,
        rot_tol: float | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Solve Genesis inverse kinematics for ``link_name`` and return ``(qpos, error)``."""
        link = self.entity.get_link(link_name)
        kwargs: dict[str, Any] = {
            "pos": np.asarray(target_pos, dtype=np.float64).tolist(),
            "quat": np.asarray(target_quat, dtype=np.float64).tolist(),
            "init_qpos": seed_qpos,
            "max_samples": max_samples,
            "max_solver_iters": max_solver_iters,
            "return_error": True,
        }
        if pos_tol is not None:
            kwargs["pos_tol"] = pos_tol
        if rot_tol is not None:
            kwargs["rot_tol"] = rot_tol
        solution, error = self.entity.inverse_kinematics(link, **kwargs)
        return to_numpy(solution), to_numpy(error)

    def command_arm(
        self,
        qpos: NDArray[np.floating] | Sequence[float],
        velocity: NDArray[np.floating] | Sequence[float] | None = None,
    ) -> None:
        """Command arm joint position targets with optional feedforward velocities."""
        if velocity is None:
            self.entity.control_dofs_position(qpos, self.arm_dofs)
        else:
            self.entity.control_dofs_position_velocity(qpos, velocity, self.arm_dofs)

    def command_fingers_position(
        self,
        opening_m: float | Sequence[float],
        velocity: float | Sequence[float] | None = None,
    ) -> None:
        """Command symmetric or per-finger position targets in metres."""
        if isinstance(opening_m, (int, float, np.floating)):
            targets: Any = [float(opening_m)] * len(self.finger_dofs)
        else:
            targets = list(opening_m)
        if velocity is None:
            self.entity.control_dofs_position(targets, self.finger_dofs)
        else:
            if isinstance(velocity, (int, float, np.floating)):
                velocities: Any = [float(velocity)] * len(self.finger_dofs)
            else:
                velocities = list(velocity)
            self.entity.control_dofs_position_velocity(
                targets, velocities, self.finger_dofs
            )

    def command_fingers_force(self, inward_force_n: float | Sequence[float]) -> None:
        """Command inward gripping forces (positive values close the fingers)."""
        if isinstance(inward_force_n, (int, float, np.floating)):
            forces: Any = np.full(
                len(self.finger_dofs), -float(inward_force_n), dtype=np.float64
            )
        else:
            forces = -np.asarray(inward_force_n, dtype=np.float64)
        self.entity.control_dofs_force(forces, self.finger_dofs)

    def apply_finger_wrench(
        self,
        link_name: str,
        force: NDArray[np.floating],
        torque: NDArray[np.floating],
    ) -> None:
        """Apply an external world-frame reaction wrench to the named finger link."""
        link = self.entity.get_link(link_name)
        self.entity.apply_links_external_wrench(
            force=np.asarray(force, dtype=np.float64).reshape(1, 3),
            torque=np.asarray(torque, dtype=np.float64).reshape(1, 3),
            links_idx_local=[link.idx_local],
        )

    def visual_mesh_arrays(self) -> dict[str, NDArray[Any]]:
        """Pack the robot's visual link meshes for offline playback recordings."""
        import genesis as gs

        vertices, faces, links, colors = [], [], [], []
        vertex_offset = 0
        for geom in self.entity.vgeoms:
            rotation = gs.utils.geom.quat_to_R(geom.init_quat)
            vertex = geom.init_vverts @ rotation.T + geom.init_pos
            face = geom.init_vfaces
            texture = geom.surface.get_rgba()
            rgba = getattr(texture, "color", (0.72, 0.74, 0.77, 1.0))
            if len(rgba) == 3:
                rgba = (*rgba, 1.0)
            vertices.append(vertex)
            faces.append(face + vertex_offset)
            links.append(np.full(len(face), geom.link.idx_local, dtype=np.int32))
            colors.append(np.broadcast_to(rgba, (len(face), 4)))
            vertex_offset += len(vertex)
        return {
            "robot_link_names": np.asarray([link.name for link in self.entity.links]),
            "robot_mesh_vertices_m": np.concatenate(vertices),
            "robot_mesh_faces": np.concatenate(faces),
            "robot_mesh_face_link": np.concatenate(links),
            "robot_mesh_face_rgba": np.concatenate(colors),
        }
