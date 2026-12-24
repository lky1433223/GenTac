"""Compile timed bench actions into position or wrench targets."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Motion:
    """Commands at every solver step, including the initial sample."""

    mode: str
    targets: np.ndarray
    action_index: np.ndarray
    action_phase: np.ndarray
    action_name: np.ndarray
    boundaries: np.ndarray

    @property
    def steps(self) -> int:
        """Return the number of physical steps."""
        return len(self.targets) - 1


def compile_motion(
    actions: list[dict[str, Any]],
    mode: str,
    dt: float,
    *,
    contact_z: Callable[[float, float], float],
    gap_m: float,
    max_depth_m: float,
) -> Motion:
    """Validate action fields and interpolate targets on the solver time grid."""
    if mode not in ("position", "force"):
        raise ValueError("control_mode must be position or force")
    if not isinstance(actions, list) or not actions:
        raise ValueError("motion must be a nonempty list of actions")
    position_fields = {
        "press": {"depth_mm"},
        "hold": set(),
        "slide": {"dx_mm", "dy_mm"},
        "rotate": {"axis", "angle_deg"},
        "move": {"dx_mm", "dy_mm", "dz_mm"},
        "release": set(),
    }
    force_fields = {"wrench": {"force_n", "torque_nm"}, "hold": set(), "unload": set()}
    allowed = position_fields if mode == "position" else force_fields
    previous = np.zeros(4 if mode == "position" else 6)
    targets = [previous.copy()[None]]
    indices, phases, names = [-1], [0.0], ["initial"]
    boundaries = []
    for index, action in enumerate(actions):
        if not isinstance(action, dict):
            raise TypeError(f"Motion action {index + 1} must be a mapping")
        name = action.get("action", action.get("type"))
        if not isinstance(name, str) or name not in allowed:
            raise ValueError(f"Invalid {mode} motion action {index + 1}: {name!r}")
        extra = action.keys() - allowed[name] - {"action", "type", "duration_s"}
        if extra:
            raise ValueError(
                f"Unexpected fields for {name}: {', '.join(sorted(map(str, extra)))}"
            )
        duration = _value(action, "duration_s")
        if duration <= 0:
            raise ValueError(f"{name} duration_s must be positive")
        count = round(duration / dt)
        if count < 1 or not np.isclose(count * dt, duration, rtol=1e-9, atol=0.0):
            raise ValueError(f"{name} duration_s must be a positive multiple of dt_s")
        target = previous.copy()
        if name == "press":
            depth = _value(action, "depth_mm") * 1e-3
            if not 0 < depth < max_depth_m:
                raise ValueError(
                    "Press depth must be positive and smaller than the gel thickness and tool half-height"
                )
            target[2] = contact_z(target[1], target[3]) - gap_m - depth
        elif name in ("slide", "move"):
            axes = "xy" if name == "slide" else "xyz"
            for axis_index, axis in enumerate(axes):
                target[axis_index] += 1e-3 * _value(action, f"d{axis}_mm", 0.0)
        elif name == "rotate":
            if action.get("axis", "z") != "z":
                raise ValueError("Position motion supports rotation about the Z axis")
            target[3] += np.deg2rad(_value(action, "angle_deg"))
        elif name == "release":
            target[2] = contact_z(target[1], target[3])
        elif name == "wrench":
            target[:3] = _vector(action, "force_n")
            target[3:] = _vector(action, "torque_nm")
        elif name == "unload":
            target[:] = 0
        phase = np.arange(1, count + 1) / count
        blend = phase**2 * (3 - 2 * phase)
        targets.append(previous + blend[:, None] * (target - previous))
        boundaries.append(len(indices) + count - 1)
        indices.extend([index] * count)
        phases.extend(phase)
        names.extend([name] * count)
        previous = target
    return Motion(
        mode,
        np.concatenate(targets),
        np.asarray(indices),
        np.asarray(phases),
        np.asarray(names),
        np.asarray(boundaries),
    )


class MotionCompiler:
    """Compiler wrapper that translates timed stage actions into Motion trajectories."""

    @staticmethod
    def compile(
        actions: list[dict[str, Any]],
        mode: str,
        dt: float,
        *,
        contact_z: Callable[[float, float], float],
        gap_m: float,
        max_depth_m: float,
    ) -> Motion:
        """Validate action fields and interpolate targets on the solver time grid."""
        return compile_motion(
            actions,
            mode,
            dt,
            contact_z=contact_z,
            gap_m=gap_m,
            max_depth_m=max_depth_m,
        )


def _value(action: dict, key: str, default: float | None = None) -> float:
    value = action.get(key, default)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not np.isfinite(value)
    ):
        raise ValueError(f"{key} must be a finite number")
    return float(value)


def _vector(action: dict, key: str) -> np.ndarray:
    value = action.get(key, [0.0, 0.0, 0.0])
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{key} must have three components")
    return np.asarray([_value({"component": item}, "component") for item in value])
