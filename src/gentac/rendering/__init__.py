"""Tactile optical rendering backends: CPU Raster, PyTorch (CUDA/MPS/CPU) Raster, and Mitsuba."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .base import (
    TactileFrame,
    TactileRenderer,
    create_renderer,
    prepare_tactile,
    render_tactile,
)
from .camera import (
    CameraSpec,
    DirectionalLight,
    EdgeLight,
    Led,
    PreparedOptics,
    Vector3,
)
from .cpu_raster import CpuRasterRenderer, direct_light
from .imager import distort, inverse_grid, readout, resample, speckle_texture
from .pathtrace import MitsubaPathtraceRenderer, trace
from .refraction import add_plate, edge_emitters, edge_samples, fresnel, project, rays
from .shadow import boundary_topology, rasterize, visible_from_led
from .torch_raster import TorchLighting, TorchRasterRenderer, resolve_torch_device

if TYPE_CHECKING:
    from .evaluation import compare_spheres
    from .export import render

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "compare_spheres": (".evaluation", "compare_spheres"),
    "render": (".export", "render"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        from importlib import import_module

        module_name, attr_name = _LAZY_EXPORTS[name]
        value = getattr(import_module(module_name, __package__), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CameraSpec",
    "CpuRasterRenderer",
    "DirectionalLight",
    "EdgeLight",
    "Led",
    "MitsubaPathtraceRenderer",
    "PreparedOptics",
    "TactileFrame",
    "TactileRenderer",
    "TorchLighting",
    "TorchRasterRenderer",
    "Vector3",
    "add_plate",
    "boundary_topology",
    "compare_spheres",
    "create_renderer",
    "direct_light",
    "distort",
    "edge_emitters",
    "edge_samples",
    "fresnel",
    "inverse_grid",
    "prepare_tactile",
    "project",
    "rasterize",
    "rays",
    "readout",
    "render",
    "render_tactile",
    "resample",
    "resolve_torch_device",
    "speckle_texture",
    "trace",
    "visible_from_led",
]
