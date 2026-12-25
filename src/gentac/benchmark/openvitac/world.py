"""Genesis implementation of OpenViTac's ExpertWorld, ArmHandle, and GripperHandle."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from ...robot import FINGERS, to_numpy
from ..core.env import transform
from .expert import Action, Quat, TaskLogger, Vec3
from .spec import SceneSpec, ToolGeometry

if TYPE_CHECKING:
    from ..core.env import Environment
    from .mechanics import FractureMonitor

_LOGGER = logging.getLogger("gentac.benchmark.openvitac")


def _wxyz_to_xyzw(q: np.ndarray) -> Quat:
    return (float(q[1]), float(q[2]), float(q[3]), float(q[0]))


def _xyzw_to_wxyz(q: Quat) -> np.ndarray:
    return np.array([q[3], q[0], q[1], q[2]], dtype=np.float64)


def _measure_live_tool_geometry(env: Environment) -> ToolGeometry:
    """Measure ToolGeometry directly from the built Genesis robot pad midpoints.

    Ensures ``center_in_ee`` (pad face midpoint, not finger tip) and
    ``pad_gap_closed`` match the actual Genesis finger pad geometry so
    OpenViTac's ``ee_for_tool_center`` and ``pad_close_q`` reproduce the exact
    authored grasp height and overtravel.
    """
    assert env.manipulator is not None
    q_curr = float(np.mean(env.qpos[7:9]))
    hand_frame = transform(env.robot.get_link("hand"))
    hand_inv = np.linalg.inv(hand_frame)
    face_centers_hand = []
    for name in FINGERS:
        finger = env.robot.get_link(name)
        if env.preset is None:
            verts = np.concatenate([to_numpy(g.get_verts()) for g in finger.geoms])
            in_hand = (np.c_[verts, np.ones(len(verts))] @ hand_inv.T)[:, :3]
            lo, hi = in_hand.min(axis=0), in_hand.max(axis=0)
            y_inner = float(lo[1]) if "left" in name else float(hi[1])
            face_centers_hand.append(
                np.array(
                    [0.5 * (lo[0] + hi[0]), y_inner, 0.5 * (lo[2] + hi[2])],
                    dtype=np.float64,
                )
            )
        else:
            sensor_pose = env.manipulator.finger_pose(name, env.offset)
            face_world = sensor_pose.position + sensor_pose.rotation[
                :, 2
            ] * env.preset.gel.height_at(0.0)
            face_hand = (hand_inv @ np.r_[face_world, 1.0])[:3]
            face_centers_hand.append(face_hand)

    midpoint = np.mean(face_centers_hand, axis=0)
    center = (float(midpoint[0]), float(midpoint[1]), float(midpoint[2]))
    live_gap = float(abs(face_centers_hand[0][1] - face_centers_hand[1][1]))
    pad_gap_closed = max(0.0, live_gap - 2.0 * q_curr)

    if env.preset is not None:
        gel = env.preset.gel
        extent = (
            float(gel.size_m[0]),
            float(gel.height_at(0.0)),
            float(gel.size_m[1]),
        )
    else:
        extent = (0.02075, 0.004, 0.02525)

    return ToolGeometry(
        ee_link="hand",
        center_in_ee=center,
        pad_normal_in_ee=(0.0, -1.0, 0.0),
        pad_extent=extent,
        pad_gap_closed=pad_gap_closed,
        open_travel=0.04,
        finger_count=2,
        finger_q=(0.0, 0.04),
        closed_at_upper=False,
    )


class GenesisGripperHandle:
    """OpenViTac GripperHandle backed by Genesis Panda parallel fingers."""

    def __init__(self, env: Environment, tool: ToolGeometry) -> None:
        self._env = env
        self._tool = tool
        self._target_qpos = float(np.mean(env.qpos[7:9]))

    @property
    def open_qpos(self) -> float:
        return 0.039

    @property
    def close_qpos(self) -> float:
        return 0.0

    def set_target(self, qpos: float) -> None:
        lo, hi = self._tool.finger_q
        self._target_qpos = float(np.clip(qpos, lo, hi))

    def joint_pos(self) -> float:
        return float(np.mean(self._env.qpos[7:9]))

    @property
    def target_qpos(self) -> float:
        return self._target_qpos


class GenesisArmHandle:
    """OpenViTac ArmHandle backed by Genesis Franka arm and damped-LS IK."""

    def __init__(self, env: Environment, tool: ToolGeometry) -> None:
        self._env = env
        self._tool = tool
        self._hand_link = env.robot.get_link("hand")
        self._gripper = GenesisGripperHandle(env, tool)
        self._target_pos, self._target_quat = self.ee_pose()

    @property
    def gripper(self) -> GenesisGripperHandle:
        return self._gripper

    @property
    def tool(self) -> ToolGeometry:
        return self._tool

    def ee_pose(self) -> tuple[Vec3, Quat]:
        pos = to_numpy(self._hand_link.get_pos()).reshape(3)
        quat_wxyz = to_numpy(self._hand_link.get_quat()).reshape(4)
        return (
            (float(pos[0]), float(pos[1]), float(pos[2])),
            _wxyz_to_xyzw(quat_wxyz),
        )

    def set_ee_target(self, pos: Vec3, quat: Quat) -> None:
        self._target_pos = pos
        self._target_quat = quat

    def joint_pos(self) -> np.ndarray:
        return self._env.qpos.copy()

    def gripper_contact(self, *, force_threshold: float = 1.0) -> tuple[bool, bool]:
        if self._env.preset is None:
            loads = self._env.feedback.loads_n()
            return (
                float(loads[0]) >= force_threshold,
                float(loads[1]) >= force_threshold,
            )
        flags = []
        for _, forces in self._env.contacts:
            mag = float(np.linalg.norm(np.sum(forces, axis=0))) if len(forces) else 0.0
            flags.append(mag >= force_threshold)
        return (flags[0], flags[1]) if len(flags) == 2 else (False, False)

    def solve_and_command(self, action: Action) -> None:
        """Solve continuous IK from live qpos for ``action`` and command Genesis."""
        self.set_ee_target(action.ee_pos, action.ee_quat)
        self._gripper.set_target(action.gripper_qpos)

        q_curr = self._env.qpos
        quat_wxyz = _xyzw_to_wxyz(action.ee_quat)
        solved = to_numpy(
            self._env.robot.inverse_kinematics(
                link=self._hand_link,
                pos=np.asarray(action.ee_pos, dtype=np.float64),
                quat=quat_wxyz,
                init_qpos=q_curr,
                dofs_idx_local=self._env.arm,
                max_solver_iters=25,
                damping=0.05,
            )
        ).reshape(-1)
        arm_target = solved[:7]
        finger_q = self._gripper.target_qpos
        self._env.command = np.r_[arm_target, finger_q, finger_q]
        assert self._env.manipulator is not None
        self._env.manipulator.command_arm(arm_target)
        self._env.manipulator.command_fingers_position(
            np.array([finger_q, finger_q], dtype=np.float64)
        )


class GenesisExpertWorld:
    """Genesis runtime structurally satisfying ``openvitac.expert.ExpertWorld``."""

    def __init__(
        self,
        env: Environment,
        spec: SceneSpec,
        expert_context: dict[str, float | str],
        fracture_monitors: dict[str, FractureMonitor],
    ) -> None:
        self._env = env
        self.spec = spec
        self._expert_context = dict(expert_context)
        self._fracture_monitors = fracture_monitors
        self._tool = _measure_live_tool_geometry(env)
        self._arm = GenesisArmHandle(env, self._tool)
        self._logger: TaskLogger = logging.LoggerAdapter(_LOGGER, {})
        # Index leaf names -> full prim paths for convenience lookups.
        self._leaf_to_prim = {
            a.prim_path.rsplit("/", 1)[-1]: a.prim_path for a in spec.actors
        }
        self._fem_rest_offset: dict[str, np.ndarray] = {}
        for a in spec.actors:
            if a.constitution == "fem":
                handle = env.actor_handles.get(a.prim_path)
                if handle is not None and not hasattr(handle, "get_quat"):
                    pts = to_numpy(handle.get_state().pos).reshape(-1, 3)
                    override = None
                    init_pos = np.asarray(a.pos, dtype=np.float64)
                    self._fem_rest_offset[a.prim_path] = pts.mean(axis=0) - init_pos
                    del override

    @property
    def arm(self) -> GenesisArmHandle:
        return self._arm

    @property
    def logger(self) -> TaskLogger:
        return self._logger

    def _resolve_prim(self, prim_name: str) -> str:
        if prim_name in self._env.actor_handles:
            return prim_name
        return self._leaf_to_prim.get(prim_name, prim_name)

    def object_pose(self, prim_name: str) -> tuple[Vec3, Quat]:
        prim_path = self._resolve_prim(prim_name)
        handle = self._env.actor_handles[prim_path]
        if hasattr(handle, "get_pos") and hasattr(handle, "get_quat"):
            pos = to_numpy(handle.get_pos()).reshape(3)
            quat_wxyz = to_numpy(handle.get_quat()).reshape(4)
            return (
                (float(pos[0]), float(pos[1]), float(pos[2])),
                _wxyz_to_xyzw(quat_wxyz),
            )
        # FEMEntity fallback: read mean vertex position minus rest centroid offset.
        state = handle.get_state()
        pts = to_numpy(state.pos).reshape(-1, 3)
        offset = self._fem_rest_offset.get(prim_path, np.zeros(3, dtype=np.float64))
        origin = pts.mean(axis=0) - offset
        return (
            (float(origin[0]), float(origin[1]), float(origin[2])),
            (0.0, 0.0, 0.0, 1.0),
        )

    def object_strain(self, prim_name: str) -> float:
        prim_path = self._resolve_prim(prim_name)
        monitor = self._fracture_monitors.get(prim_path)
        return float(monitor.latest_strain) if monitor is not None else 0.0

    def object_fractured(self, prim_name: str) -> bool:
        prim_path = self._resolve_prim(prim_name)
        monitor = self._fracture_monitors.get(prim_path)
        return bool(monitor.fractured) if monitor is not None else False

    def expert_param(self, name: str) -> str | float:
        if name not in self._expert_context:
            raise KeyError(f"Unknown OpenViTac expert_param {name!r}")
        return self._expert_context[name]


__all__ = ["GenesisArmHandle", "GenesisExpertWorld", "GenesisGripperHandle"]
