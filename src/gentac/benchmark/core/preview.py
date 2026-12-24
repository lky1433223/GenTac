"""Optional dual-camera output for either expert sensor configuration."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import genesis as gs
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ...sim.stage_rig import STEP_S
from ...viz.media import encode

if TYPE_CHECKING:
    from .task import BaseTask


class Preview:
    """Film preparation and demonstration on one continuous clock."""

    def __init__(self, scene: gs.Scene, task: BaseTask, sensor: str) -> None:
        self.task = task
        self.sensor = sensor
        self.frames: list[tuple[int, str, Image.Image]] = []
        x = task.grasp[0, 3]
        self.wide = scene.add_camera(
            res=(640, 480),
            pos=(1.25, -1.3, 0.85),
            lookat=(0.32, 0, 0.32),
            fov=36,
            GUI=False,
        )
        self.detail = scene.add_camera(
            res=(640, 480),
            pos=(x + 0.36, -0.48, 0.29),
            lookat=(x + 0.04, 0, 0.085),
            fov=32,
            near=0.01,
            GUI=False,
        )

    def capture(self, elapsed: int, phase: str) -> None:
        """Sample both views at 25 Hz and at the endpoints."""
        if self.frames and self.frames[-1][0] == elapsed:
            return
        if phase not in ("start", "end") and elapsed % 20:
            return
        rgb = np.hstack([cam.render(rgb=True)[0] for cam in (self.wide, self.detail)])
        self.frames.append((elapsed, phase, Image.fromarray(rgb)))

    def frame(self, index: int) -> Image.Image:
        """Label a preview frame with the action and simulation clock."""
        step, phase, rgb = self.frames[index]
        im = Image.new("RGB", (1280, 534), "#112136")
        im.paste(rgb, (0, 54))
        draw = ImageDraw.Draw(im)
        font = ImageFont.load_default(size=22)
        draw.text(
            (22, 13),
            f"GenTac   /   {self.task.name}    ·    {self.sensor}",
            font=font,
            fill="white",
        )
        draw.text((662, 13), phase.replace("_", " ").upper(), font=font, fill="#73e4cb")
        draw.text(
            (1254, 26), f"{step * STEP_S:.2f} s", font=font, anchor="rm", fill="white"
        )
        return im

    def save(self, path: Path) -> None:
        """Encode the completed attempt."""
        encode(path, len(self.frames), self.frame, fps=25)
