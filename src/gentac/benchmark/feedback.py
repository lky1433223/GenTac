"""Translate sensor readings into the expert's existing grip decisions."""

from typing import TYPE_CHECKING

import genesis as gs
import numpy as np

from .. import grasp

if TYPE_CHECKING:
    from .environment import Environment


class ForceFeedback:
    """Measure the manipulated object's opening force on each Panda finger."""

    # Per-finger drive for rigid previews, not a measured UniVTAC force.
    DEFAULT_GRIP_N = 3.0
    # Both fingers retained load at the end of each pivot on CPU, seed 0.
    BOTTLE_PIVOT_N = 5.0
    ROTATION_STEP_N = 0.2  # 0.1 mm at the Panda finger gain of 2000 N/m.

    def __init__(self, env: "Environment") -> None:
        self.grip_n = (
            self.BOTTLE_PIVOT_N
            if env.task.name == "lift_bottle"
            else self.DEFAULT_GRIP_N
        )
        self.drive_n: float | None = None
        self.env = env
        self._ipc_load_streak = 0
        if env.ipc_enabled:
            return
        object_links = {link.idx for link in env.actors[0].links}
        ignored = tuple(
            link.idx
            for link in env.scene.rigid_solver.links
            if link.idx not in object_links
        )
        self.sensors = tuple(
            env.scene.add_sensor(
                gs.sensors.ContactForce(
                    entity_idx=env.robot.idx,
                    link_idx_local=env.robot.get_link(name).idx_local,
                    filter_link_idx=ignored,
                )
            )
            for name in grasp._FINGERS
        )

    def loads_n(self) -> np.ndarray:
        """Each finger's local +Y points along its opening direction."""
        if self.env.ipc_enabled:
            loads = []
            for name, force in zip(
                grasp._FINGERS,
                self.env.scene.sim.coupler.primary_pad_forces,
                strict=True,
            ):
                _, rotation = grasp._pose(self.env.robot.get_link(name))
                loads.append(max(0.0, float(force @ rotation[:, 1])))
            return np.array(loads)
        return np.array([max(0.0, float(sensor.read()[1])) for sensor in self.sensors])

    def close_step_m(self) -> float | None:
        """Approach in position mode, then hold inward force or compliant IPC load."""
        if self.env.ipc_enabled:
            loads = self.loads_n()
            if np.all(loads >= self.grip_n):
                self._ipc_load_streak += 1
                if self._ipc_load_streak >= 3:
                    self._ipc_load_streak = 0
                    return None
                return 0.00002
            self._ipc_load_streak = 0
            return 0.00005 if np.any(loads > 0.0) else 0.0005
        if self.drive_n is not None or np.any(self.loads_n() > 0):
            self.drive_n = self.grip_n
            return None
        return 0.0005

    def adjust_drive(self, phase: str, delta_m: float) -> None:
        """Translate the expert's opening and gravity adjustments into drive changes."""
        if phase == "open":
            self.drive_n = None
        elif self.drive_n is not None:
            if phase == "close":
                self.drive_n = self.grip_n
            elif phase == "gravity_rotate":
                change = np.sign(delta_m) * self.ROTATION_STEP_N
                self.drive_n = float(np.clip(self.drive_n - change, 0, self.grip_n))

    def rotation_limits(self) -> tuple[bool, bool]:
        """Return whether to loosen on slow rotation or tighten on fast rotation."""
        load = self.loads_n().max()
        if self.env.ipc_enabled:
            return bool(load > 2.5), bool(load < 3.5)
        return bool(load > 1.5), bool(load < 2.5)

    def min_depth_mm(self) -> float:
        """Disable optical-depth termination when no gel is present."""
        return np.inf


class DepthFeedback:
    """Use the FEM surface on the UniVTAC reference depth scale."""

    def __init__(self, env: "Environment") -> None:
        self.env = env

    def close_step_m(self) -> float | None:
        """Keep the original depth-dependent approach and stop conditions."""
        e = self.env
        depth = e.depth_mm()
        far = {"gelsight_mini": 34.0, "gf225": 29.0, "xense_photon": 30.0}.get(
            e.sensor, 34.0
        )
        if np.allclose(depth, far, atol=1e-5):
            return 0.0005
        if np.all(depth < e.grasp_depth):
            return None
        return min(0.00005, np.min(abs(depth - e.grasp_depth)) / 1000)

    def rotation_limits(self) -> tuple[bool, bool]:
        """Return whether to loosen on slow rotation or tighten on fast rotation."""
        low, high = self.env.depth_profile[2:]
        depth = self.min_depth_mm()
        return depth < high, depth > low

    def min_depth_mm(self) -> float:
        """Read the most compressed finger."""
        return float(self.env.depth_mm().min())
