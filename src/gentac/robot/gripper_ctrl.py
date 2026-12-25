"""Gripper controllers for prescribed grasps, rigid force feedback, and depth feedback."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray

from ..backends.base import quat_wxyz_to_matrix
from .base import GripperCommand, to_numpy
from .franka import FINGERS


def _smooth_ramp(phase: float) -> float:
    clamped = min(max(phase, 0.0), 1.0)
    return clamped**2 * (3.0 - 2.0 * clamped)


class GripperController(ABC):
    """Abstract controller translating sensor or schedule state into gripper decisions."""

    @abstractmethod
    def close_step_m(self) -> float | None:
        """Return the next symmetric closing step (m), or ``None`` when grasp is complete."""

    @abstractmethod
    def rotation_limits(self) -> tuple[bool, bool]:
        """Return ``(can_loosen, can_tighten)`` flags during gravity-assisted pivoting."""

    @abstractmethod
    def min_depth_mm(self) -> float:
        """Return the current minimum optical reference depth (mm), or ``inf`` if unused."""

    def adjust_drive(self, phase: str, delta_m: float) -> None:
        """Update internal drive state for ``phase`` and position increment ``delta_m``."""
        del phase, delta_m

    def reset(self) -> None:
        """Reset any stateful controller accumulators between episodes."""


class PositionGripperController(GripperController):
    """Prescribed symmetric opening schedule for offline Franka grasp demonstrations."""

    DEFAULT_PHASE_END: ClassVar[dict[str, float]] = {
        "approach": 0.10,
        "close": 0.30,
        "lift": 0.56,
        "hold": 0.70,
        "release": 0.84,
    }

    def __init__(
        self,
        opening_m: float,
        uncompressed_m: float,
        compression_m: float,
        steps: int,
        *,
        phases: list[tuple[str, int, int, float]] | None = None,
    ) -> None:
        self.opening_m = float(opening_m)
        self.uncompressed_m = float(uncompressed_m)
        self.compression_m = float(compression_m)
        self.steps = int(steps)
        self.phases = phases

    def default_opening(self, step: int) -> float:
        """Evaluate the default smooth approach-close-hold-open trajectory at ``step``."""
        fraction = step / self.steps
        close = _smooth_ramp((fraction - self.DEFAULT_PHASE_END["approach"]) / 0.20)
        close -= _smooth_ramp((fraction - self.DEFAULT_PHASE_END["hold"]) / 0.14)
        closed = self.uncompressed_m - self.compression_m
        return self.opening_m + close * (closed - self.opening_m)

    def command_for_step(self, step: int) -> GripperCommand:
        """Build a position ``GripperCommand`` for ``step`` on the default schedule."""
        return GripperCommand(opening_m=self.default_opening(step))

    def iter_timed_openings(self) -> Iterator[tuple[float, str]]:
        """Yield ``(opening_m, phase_name)`` for each step of a timed action schedule."""
        if not self.phases:
            raise ValueError("PositionGripperController requires phases for timed mode")
        fingers = self.opening_m
        yield fingers, self.phases[0][0]
        for action, start, end, value in self.phases:
            target = fingers
            if action == "close":
                target = self.uncompressed_m - value
            elif action == "open":
                target = self.opening_m
            for index in range(1, end - start + 1):
                fraction = _smooth_ramp(index / (end - start))
                yield fingers + fraction * (target - fingers), action
            fingers = target

    def close_step_m(self) -> float | None:
        """Prescribed trajectories do not use closed-loop closing steps."""
        return None

    def rotation_limits(self) -> tuple[bool, bool]:
        """Prescribed trajectories do not adjust grip during gravity rotation."""
        return False, False

    def min_depth_mm(self) -> float:
        """Disable optical depth termination for prescribed opening trajectories."""
        return float(np.inf)


class ForceAdaptiveGripper(GripperController):
    """Measure the manipulated object's opening force on each Panda finger.

    Supports both Genesis native ``ContactForce`` sensors (SAP/rigid preview) and
    libuipc ``primary_pad_forces`` (rigid-IPC benchmark).
    """

    # Per-finger drive for rigid previews, not a measured UniVTAC force.
    DEFAULT_GRIP_N = 3.0
    # Both fingers retained load at the end of each pivot on CPU, seed 0.
    BOTTLE_PIVOT_N = 5.0
    ROTATION_STEP_N = 0.2  # 0.1 mm at the Panda finger gain of 2000 N/m.

    def __init__(self, env: Any) -> None:
        self.grip_n = (
            self.BOTTLE_PIVOT_N
            if env.task.name == "lift_bottle"
            else self.DEFAULT_GRIP_N
        )
        self.drive_n: float | None = None
        self.env = env
        self._ipc_load_streak = 0
        self.sensors: tuple[Any, ...] = ()
        if getattr(env, "ipc_enabled", False):
            return
        import genesis as gs

        primary = getattr(env, "primary_entity", None) or env.actors[0]
        object_links = {link.idx for link in getattr(primary, "links", ())}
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
            for name in FINGERS
        )

    def loads_n(self) -> NDArray[np.float64]:
        """Each finger's local +Y points along its opening direction."""
        if getattr(self.env, "ipc_enabled", False):
            loads = []
            for name, force in zip(
                FINGERS,
                self.env.scene.sim.coupler.primary_pad_forces,
                strict=True,
            ):
                link = self.env.robot.get_link(name)
                rotation = quat_wxyz_to_matrix(to_numpy(link.get_quat()).reshape(4))
                loads.append(
                    max(
                        0.0, float(np.asarray(force, dtype=np.float64) @ rotation[:, 1])
                    )
                )
            return np.array(loads, dtype=np.float64)
        return np.array(
            [max(0.0, float(sensor.read()[1])) for sensor in self.sensors],
            dtype=np.float64,
        )

    def close_step_m(self) -> float | None:
        """Approach in position mode, then hold inward force or compliant IPC load."""
        if getattr(self.env, "ipc_enabled", False):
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
        load = float(self.loads_n().max())
        if getattr(self.env, "ipc_enabled", False):
            return bool(load > 2.5), bool(load < 3.5)
        return bool(load > 1.5), bool(load < 2.5)

    def min_depth_mm(self) -> float:
        """Disable optical-depth termination when no gel is present."""
        return float(np.inf)

    def reset(self) -> None:
        """Clear active force drive and IPC contact streak."""
        self.drive_n = None
        self._ipc_load_streak = 0


class DepthAdaptiveGripper(GripperController):
    """Use the deformed gel surface on the UniVTAC reference depth scale."""

    FAR_DEPTH_MM: ClassVar[dict[str, float]] = {
        "gelsight_mini": 34.0,
        "gf225": 29.0,
        "xense_photon": 30.0,
    }

    def __init__(self, env: Any) -> None:
        self.env = env

    def close_step_m(self) -> float | None:
        """Keep the original depth-dependent approach and stop conditions."""
        env = self.env
        depth = np.asarray(env.depth_mm(), dtype=np.float64)
        far = self.FAR_DEPTH_MM.get(env.sensor, 34.0)
        if np.allclose(depth, far, atol=1e-5):
            return 0.0005
        if np.all(depth < env.grasp_depth):
            return None
        return float(min(0.00005, np.min(np.abs(depth - env.grasp_depth)) / 1000.0))

    def rotation_limits(self) -> tuple[bool, bool]:
        """Return whether to loosen on slow rotation or tighten on fast rotation."""
        low, high = self.env.depth_profile[2:]
        depth = self.min_depth_mm()
        return bool(depth < high), bool(depth > low)

    def min_depth_mm(self) -> float:
        """Read the most compressed finger."""
        return float(np.asarray(self.env.depth_mm(), dtype=np.float64).min())
