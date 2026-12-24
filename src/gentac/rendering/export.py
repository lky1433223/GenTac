"""Offline tactile-camera outputs; each render preserves its source experiment."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from ..io.progress import timed
from ..io.recording import Recording, staged, write_json
from ..sensors.presets import camera_for
from ..viz.media import encode
from .base import render_tactile

if TYPE_CHECKING:
    import torch


def render(
    source: Path,
    *,
    renderer: str | None = None,
    device: str | torch.device = "cpu",
    optics: Path | None = None,
    texture: Path | None = None,
    spp: int | None = None,
    output: Path | None = None,
    name: str | None = None,
    fps: int = 10,
    overwrite: bool = False,
) -> Path:
    """Render one tactile stream per sensor at native resolution."""
    if fps <= 0:
        raise ValueError("Use a positive video frame rate")
    run = Recording.load(source, backend=False)
    sensor = run.report["sensor"]
    camera = camera_for(sensor, renderer, optics, spp, texture)
    profile = renderer or camera.profile
    label = name or profile
    if label in (".", "..") or Path(label).name != label:
        raise ValueError("Use a single directory name for --name")
    dest = output or source / "renders" / label
    if source.resolve().is_relative_to(dest.resolve()):
        raise ValueError("A render cannot replace the source experiment")
    device_label = str(device)
    description = (
        f"{sensor} · {profile} · {device_label} · {camera.width_px}×{camera.height_px}"
    )
    if camera.profile == "pathtrace":
        description += f" · Mitsuba scalar_rgb · {camera.spp} spp"
    with timed(description, dest), staged(dest, overwrite, "config.json") as folder:
        metadata = {
            "sensor": sensor,
            "renderer": profile,
            "device": device_label,
            "fps": fps,
            "source": str(source.resolve()),
            "cameras": {},
        }
        for side, (report, data) in run.sensors().items():
            if side:
                print(f"Rendering {side} finger", flush=True)
            out = folder / side
            out.mkdir(exist_ok=True)
            if camera.profile in ("raster", "pathtrace") and "plate" in report:
                plate = report["plate"]
                if bool(plate) != bool(camera.plate) or (
                    plate and plate["thickness_m"] != camera.plate.thickness_m
                ):
                    raise ValueError(
                        "Recorded support plate differs from the optics preset"
                    )
            images, info = render_tactile(
                data["surface_rest_m"],
                data["surface_xyz_m"],
                data["surface_faces"],
                data["marker_xyz_m"],
                camera,
                marker_rest=data["marker_rest_m"],
                device=device,
            )
            metadata["cameras"][side or "press"] = info
            rgb = images["tactile_rgb"]
            np.savez_compressed(
                out / "tactile.npz", step=data["step"], time_s=data["time_s"], **images
            )
            peak = int(np.argmin(data["contact_wrench"][:, 2]))
            Image.fromarray(np.concatenate(rgb[[0, peak, -1]], axis=1)).save(
                out / "preview.png"
            )
            encode(
                out / "tactile.mp4",
                len(rgb),
                lambda i, frames=rgb: Image.fromarray(frames[i]),
                fps=fps,
            )
        write_json(folder / "config.json", metadata)
    return dest
