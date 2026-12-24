"""Known loads on a free indenter in the fixed bench's sensor frame."""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class HoldCriteria:
    """Conservative kinematic screening thresholds, evaluated at every scene step."""

    speed_m_s: float = 1e-4
    angular_speed_rad_s: float = 0.1
    acceleration_m_s2: float = 0.05
    angular_acceleration_rad_s2: float = 50.0
    consecutive_steps: int = 5

    def quiet(self, twist: np.ndarray, previous: np.ndarray, dt: float) -> bool:
        """Check motion without using the contact forces under evaluation."""
        accel = (twist - previous) / dt
        return bool(
            np.linalg.norm(twist[:3]) < self.speed_m_s
            and np.linalg.norm(twist[3:]) < self.angular_speed_rad_s
            and np.linalg.norm(accel[:3]) < self.acceleration_m_s2
            and np.linalg.norm(accel[3:]) < self.angular_acceleration_rad_s2
        )


HOLD = HoldCriteria()


@dataclass(frozen=True)
class ForceControl:
    """Target wrench at the tool datum and optional downward gravity on the tool only."""

    force_n: tuple[float, float, float]
    torque_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    gravity_m_s2: float = 0.0
    cycles: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.cycles, int) or self.cycles < 0:
            raise ValueError("Load cycles must be a nonnegative integer")
        for vector in (self.force_n, self.torque_nm):
            if np.shape(vector) != (3,) or not np.isfinite(vector).all():
                raise ValueError(
                    "Force and torque must each have three finite components"
                )
        if not np.isfinite(self.gravity_m_s2) or self.gravity_m_s2 < 0:
            raise ValueError("Tool gravity must be finite and nonnegative")
        if self.force_n[2] >= 0 and not self.gravity_m_s2:
            raise ValueError("Use a negative Fz to load the gel in zero gravity")

    def command(self, fraction: float, release: bool) -> np.ndarray:
        """Preload in Z before adding shear and torque, then optionally unload."""

        def ramp(x: float) -> float:
            x = min(max(x, 0.0), 1.0)
            return x * x * (3 - 2 * x)

        t = fraction / (0.7 if release else 1.0)
        load = np.r_[self.force_n, self.torque_nm]
        scale = np.full(6, ramp((t - 0.4) / 0.2))
        scale[2] = ramp(t / 0.3)
        if self.cycles and t >= 0.6:
            # One cosine cycle goes from full command to zero and back to full.
            scale *= 0.5 * (
                1 + np.cos(2 * np.pi * self.cycles * (min(t, 1.0) - 0.6) / 0.4)
            )
        if release:
            scale *= 1 - ramp((fraction - 0.7) / 0.2)
        return load * scale


def summarize_loads(
    control: ForceControl,
    state: dict,
    reference_m: tuple[float, float, float],
    measured: np.ndarray,
) -> tuple[dict, dict]:
    """Translate commanded loads to the contact reference and score quiet hold samples."""
    commands = state["command_wrench"]
    applied = commands.copy()
    mass = float(state["tool_mass_kg"])
    applied[1:, 2] -= mass * control.gravity_m_s2
    applied[:, 3:] += np.cross(state["indenter_center"] - reference_m, applied[:, :3])
    # Keep a missing contact visible as an error during a quiet loaded hold.
    mask = state["quiet_hold"] & (applied[:, 2] < 0)
    missing = mask & (np.diff(state["contact_offsets"]) == 0)
    residual = measured[mask] - applied[mask]
    report = {
        "control": "force",
        **asdict(control),
        "tool_mass_kg": mass,
        "application": "world axes at free tool datum (COM); tool gravity included only in applied_wrench",
        "reference": "applied_wrench about wrench_reference_m; quasi-static candidates only",
        "criteria": asdict(HOLD),
        "missing_contact_samples": int(missing.sum()),
        "hold_samples": int(mask.sum()),
        "mean_error": residual.mean(axis=0).tolist() if mask.any() else None,
        "rmse": np.sqrt(np.mean(residual**2, axis=0)).tolist() if mask.any() else None,
    }
    arrays = {
        k: state[k]
        for k in (
            "command_wrench",
            "indenter_quat_wxyz",
            "indenter_angular_velocity_rad_s",
        )
    }
    arrays.update(applied_wrench=applied, quasistatic_mask=mask)
    return arrays, report
