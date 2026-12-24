"""Expose Genesis finger feedback on the UniVTAC depth scale."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..core.env import Environment


class TactileManager:
    """Provide per-finger optical depth to the task's stop conditions."""

    def __init__(self, env: Environment) -> None:
        self.env = env

    def get_min_depth(self) -> torch.Tensor:
        """Rigid previews have no optical depth and skip optical termination."""
        if self.env.preset is None:
            return torch.full((2,), float("inf"))
        return torch.as_tensor(self.env.depth_mm())

    def gripper_step(self, opening: bool, threshold: float | None) -> float | None:
        """Map optical thresholds or the rigid contact surrogate to a finger step."""
        if threshold is None:
            return 0.0005
        if self.env.preset is None or (
            not opening and threshold == self.env.grasp_depth
        ):
            return self.env.feedback.close_step_m() if not opening else 0.0005
        depth = self.env.depth_mm()
        if (depth > threshold if opening else depth < threshold).all():
            return None
        return min(0.00005, float(abs(depth - threshold).min()) / 1000)
