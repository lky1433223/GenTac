"""Specialized Genesis mechanics for OpenViTac tasks (articulated joints and fracture)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.spatial.transform import Rotation

from ...robot import to_numpy
from .spec import Actor, FractureSpec, RevoluteJoint

if TYPE_CHECKING:
    from ..core.env import Environment


def _xyzw_to_wxyz(
    q: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    return (q[3], q[0], q[1], q[2])


def build_revolute_pair_mjcf(
    folder: Path,
    parent_actor: Actor,
    child_actor: Actor,
    joint: RevoluteJoint,
    child_mesh_path: Path,
    parent_pos: tuple[float, float, float],
    parent_rot_xyzw: tuple[float, float, float, float],
    child_pos: tuple[float, float, float],
    child_rot_xyzw: tuple[float, float, float, float],
    parent_color: tuple[float, float, float, float],
    child_color: tuple[float, float, float, float],
) -> Path:
    """Build a 1-DOF MJCF combining a fixed base and a revolute child mesh body."""
    p_rot = Rotation.from_quat(parent_rot_xyzw).as_matrix()
    c_rot = Rotation.from_quat(child_rot_xyzw).as_matrix()
    rel_pos = p_rot.T @ (np.asarray(child_pos) - np.asarray(parent_pos))
    rel_rot = Rotation.from_matrix(p_rot.T @ c_rot).as_quat()  # xyzw
    rel_wxyz = _xyzw_to_wxyz(tuple(float(v) for v in rel_rot))
    p_wxyz = _xyzw_to_wxyz(parent_rot_xyzw)

    axis_map = {"X": "1 0 0", "Y": "0 1 0", "Z": "0 0 1"}
    axis_str = axis_map[joint.axis]
    limit_attr = ""
    if joint.limits is not None:
        limit_attr = f' limited="true" range="{joint.limits[0]} {joint.limits[1]}"'

    box_geoms = []
    for idx, (center, half_ext) in enumerate(parent_actor.uipc_fixed_boxes):
        box_geoms.append(
            f'      <geom name="{parent_actor.id}_box_{idx}" type="box" '
            f'pos="{center[0]} {center[1]} {center[2]}" '
            f'size="{half_ext[0]} {half_ext[1]} {half_ext[2]}" '
            f'rgba="{parent_color[0]} {parent_color[1]} {parent_color[2]} {parent_color[3]}"/>'
        )
    boxes_xml = "\n".join(box_geoms)
    density = child_actor.density or 500.0

    # Joint origin relative to child body frame: joint.pos is in parent frame.
    joint_in_parent = np.asarray(joint.pos, dtype=np.float64)
    joint_in_child = (p_rot.T @ c_rot).T @ (joint_in_parent - rel_pos)

    mjcf_xml = f"""<mujoco model="{parent_actor.id}_{child_actor.id}">
  <compiler angle="radian" meshdir="{child_mesh_path.parent}"/>
  <asset>
    <mesh name="{child_actor.id}_mesh" file="{child_mesh_path.name}"/>
  </asset>
  <worldbody>
    <body name="{parent_actor.id}" pos="{parent_pos[0]} {parent_pos[1]} {parent_pos[2]}" quat="{p_wxyz[0]} {p_wxyz[1]} {p_wxyz[2]} {p_wxyz[3]}">
{boxes_xml}
      <body name="{child_actor.id}" pos="{rel_pos[0]} {rel_pos[1]} {rel_pos[2]}" quat="{rel_wxyz[0]} {rel_wxyz[1]} {rel_wxyz[2]} {rel_wxyz[3]}">
        <joint name="{child_actor.id}_revolute" type="hinge" axis="{axis_str}" pos="{joint_in_child[0]} {joint_in_child[1]} {joint_in_child[2]}" damping="{joint.damping}"{limit_attr}/>
        <geom name="{child_actor.id}_geom" type="mesh" mesh="{child_actor.id}_mesh" density="{density}" rgba="{child_color[0]} {child_color[1]} {child_color[2]} {child_color[3]}"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
    out = folder / f"{parent_actor.id}_{child_actor.id}.xml"
    out.write_text(mjcf_xml, encoding="utf-8")
    return out


@dataclass
class FractureMonitor:
    """Monitor squeeze strain and downward impact speed, swapping to shards on failure."""

    intact_prim: str
    spec: FractureSpec
    shard_prims: tuple[str, ...]
    # Effective normal-force-to-strain calibration (strain per Newton of squeeze).
    # Calibrated so ~1.8 N gentle pinch hits _TARGET_GRIP_STRAIN (0.00022) while
    # >6.7 N over-squeeze exceeds _FRACTURE_STRAIN (0.0008).
    strain_per_newton: float = 0.00012

    step_count: int = 0
    latest_strain: float = 0.0
    fractured: bool = False
    _in_flight: bool = False
    _prev_z: float | None = None
    _min_vz: float = 0.0

    def reset(self) -> None:
        """Reset monitor state for episode replay."""
        self.step_count = 0
        self.latest_strain = 0.0
        self.fractured = False
        self._in_flight = False
        self._prev_z = None
        self._min_vz = 0.0

    def __call__(self, env: Environment) -> None:
        """Post-step hook checking strain/impact limits and managing dormant shards."""
        intact = env.actor_handles.get(self.intact_prim)
        if intact is None:
            return
        self.step_count += 1

        if not self.fractured:
            # Keep dormant shards parked with zero velocity.
            for idx, shard_prim in enumerate(self.shard_prims):
                shard = env.actor_handles.get(shard_prim)
                if shard is not None:
                    px, py, pz = self.spec.park_pos
                    shard.set_pos(np.array([px, py - 0.08 * idx, pz], dtype=np.float64))
                    shard.zero_all_dofs_velocity()

            # Compute squeeze force from active finger contact readings.
            squeeze_n = self._measure_squeeze_force_n(env)
            self.latest_strain = float(squeeze_n * self.strain_per_newton)

            pos = to_numpy(intact.get_pos()).reshape(3)
            vel = to_numpy(intact.get_vel()).reshape(3)
            vz = float(vel[2])
            if pos[2] > 0.025 and squeeze_n < 0.05:
                self._in_flight = True
            elif squeeze_n >= 0.05:
                self._in_flight = False

            impact_triggered = (
                self._in_flight
                and pos[2] <= 0.015
                and (-vz) >= self.spec.critical_impact_speed_mps
            )
            if self.step_count > self.spec.arm_after_steps and (
                self.latest_strain >= self.spec.fracture_strain or impact_triggered
            ):
                self._trigger_fracture(env, intact, pos, vel)
        else:
            # Keep parked intact body stationary.
            intact.set_pos(np.asarray(self.spec.park_pos, dtype=np.float64))
            intact.zero_all_dofs_velocity()

    def _measure_squeeze_force_n(self, env: Environment) -> float:
        if env.preset is None:
            loads = env.feedback.loads_n()
            return float(min(loads[0], loads[1]))
        norms = []
        for _, forces in env.contacts:
            if len(forces) == 0:
                norms.append(0.0)
            else:
                norms.append(float(np.linalg.norm(np.sum(forces, axis=0))))
        return min(norms) if len(norms) == 2 else 0.0

    def _trigger_fracture(
        self,
        env: Environment,
        intact: Any,
        pos: np.ndarray,
        vel: np.ndarray,
    ) -> None:
        quat_wxyz = to_numpy(intact.get_quat()).reshape(4)
        self.fractured = True
        intact.set_pos(np.asarray(self.spec.park_pos, dtype=np.float64))
        intact.zero_all_dofs_velocity()
        for idx, shard_prim in enumerate(self.shard_prims):
            shard = env.actor_handles.get(shard_prim)
            if shard is None:
                continue
            angle = 2.0 * np.pi * idx / max(1, len(self.shard_prims))
            offset = np.array([0.002 * np.cos(angle), 0.002 * np.sin(angle), 0.0])
            shard.set_pos(pos + offset)
            shard.set_quat(quat_wxyz)
            if hasattr(shard, "set_dofs_velocity"):
                shard.set_dofs_velocity(
                    np.r_[vel + offset * 5.0, np.zeros(3, dtype=np.float64)]
                )


__all__ = ["FractureMonitor", "build_revolute_pair_mjcf"]
