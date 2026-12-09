"""Translate sensor readings into the expert's existing grip decisions."""

from typing import TYPE_CHECKING

import genesis as gs
import numpy as np

from .. import grasp

if TYPE_CHECKING:
    from .environment import Environment


class ForceFeedback:
    """Measure the manipulated object's opening force on each Panda finger."""

    def __init__(self, env: "Environment") -> None:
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
        return np.array([max(0.0, float(sensor.read()[1])) for sensor in self.sensors])

    def close_step_m(self) -> float | None:
        """Stop at 3 N on both fingers and slow down at first contact."""
        loads = self.loads_n()
        if np.all(loads >= 3.0):
            return None
        return 0.00005 if np.any(loads > 0) else 0.0005

    def rotation_limits(self) -> tuple[bool, bool]:
        """Return whether to loosen on slow rotation or tighten on fast rotation."""
        load = self.loads_n().max()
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
