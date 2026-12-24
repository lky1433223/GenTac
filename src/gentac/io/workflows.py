"""Small reusable workflows for the repository examples."""

from __future__ import annotations

from pathlib import Path

from .config import resolve, simulate
from .recording import destination


def experiment(
    motion: str,
    *,
    sensor: str = "gelsight_mini",
    backend: str = "fem",
    shape: str | None = None,
    texture: Path | None = None,
    output: Path | None = None,
    config: Path | None = None,
) -> Path:
    """Simulate once and export standalone videos and an inspection dashboard."""
    from ..rendering.export import render
    from ..viz.dashboard import review
    from ..viz.media import export_views

    task = "grasp" if motion == "lift" else "press"
    folder = output or destination(motion)
    settings = resolve(
        task, motion=motion, sensor=sensor, backend=backend, shape=shape, config=config
    )
    simulate(task, settings, folder)
    render(folder, texture=texture)
    export_views(folder)
    review([folder])
    return folder
