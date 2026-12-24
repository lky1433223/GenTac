"""Genesis simulation session lifecycle helpers."""

from __future__ import annotations

import os
from typing import Any


def init_device(device: str | None = None) -> str:
    """Initialize Genesis on ``cpu`` or ``cuda`` with float64 precision.

    Uses ``device`` if provided, otherwise falls back to ``GENTAC_DEVICE``
    (defaulting to ``cpu``). Returns the active device string.
    """
    import genesis as gs

    requested = (
        (device if device is not None else os.environ.get("GENTAC_DEVICE", "cpu"))
        .strip()
        .lower()
    )
    if requested not in ("cpu", "cuda"):
        raise ValueError("Device must be 'cpu' or 'cuda'")
    backend = gs.cuda if requested == "cuda" else gs.cpu
    if not gs._initialized:
        gs.init(backend=backend, precision="64", logging_level="warning")
    if (device is not None or "GENTAC_DEVICE" in os.environ) and gs.backend != backend:
        raise RuntimeError(
            f"Requested {requested}, but Genesis initialized {gs.backend}"
        )
    return "cuda" if gs.backend == gs.cuda else "cpu"


def build_scene(scene: Any, *, capture_camera: bool = False) -> None:
    """Build a Genesis scene without allocating OpenGL for camera-free runs."""
    if not capture_camera:
        # Genesis 1.4.6 also builds a rasterizer when renderer=None. A rasterizer
        # without a context skips OpenGL allocation in its build method.
        scene._visualizer._rasterizer._context = None
    scene.build()
