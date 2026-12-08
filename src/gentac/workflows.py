"""Small reusable workflows for the repository examples."""

from pathlib import Path

from .dashboard import review
from .experiment import resolve, simulate
from .media import export_views
from .optical_export import render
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
    task = "grasp" if motion == "lift" else "press"
    folder = output or destination(motion)
    settings = resolve(
        task, motion=motion, sensor=sensor, backend=backend, shape=shape, config=config
    )
    simulate(task, settings, folder)
    render(folder, texture=texture)
    export_views(folder, ["all"])
    review([folder])
    return folder
