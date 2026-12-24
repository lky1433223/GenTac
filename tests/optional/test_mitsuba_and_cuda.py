"""Optional tests for Mitsuba path tracing and NVIDIA CUDA TorchRaster parity."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch

from gentac.rendering.base import render_tactile
from tests.conftest import build_synthetic_indentation, make_lowres_camera

EXPECTED_OUTPUT_KEYS = {
    "tactile_rgb",
    "tactile_depth_m",
    "tactile_depth_delta_m",
    "tactile_shading_normal",
    "tactile_normal",
    "tactile_marker_uv_px",
    "tactile_marker_disp_px",
}


# ---------------------------------------------------------------------------
# O1: Mitsuba scalar_rgb volumetric path tracing (plate-backed & plate-free)
# ---------------------------------------------------------------------------


@pytest.mark.mitsuba
@pytest.mark.parametrize("sensor_name", ("gelsight_mini", "xense_n1"))
def test_mitsuba_pathtrace_render(sensor_name: str) -> None:
    """Mitsuba volpath renders plate-backed side-lit and plate-free LED sensors."""
    pytest.importorskip("mitsuba")

    sim = build_synthetic_indentation(sensor_name, depth_m=4e-4)
    cam = make_lowres_camera(sensor_name, renderer="pathtrace", scale=0.10, spp=2)

    # Use 2 frames (rest frame 0 and peak indented frame 1) to keep CPU path tracing fast.
    surface_2f = sim["surface_xyz_m"][:2]
    markers_2f = sim["marker_xyz_m"][:2]

    out, meta = render_tactile(
        sim["surface_rest_m"],
        surface_2f,
        sim["surface_faces"],
        markers_2f,
        cam,
        marker_rest=sim["marker_rest_m"],
    )

    assert set(out.keys()) == EXPECTED_OUTPUT_KEYS
    assert meta["profile"] == "pathtrace"
    assert "Mitsuba volpath" in meta["model"]

    h, w = cam.height_px, cam.width_px
    rgb = out["tactile_rgb"]
    depth = out["tactile_depth_m"]
    normal = out["tactile_normal"]
    shading_normal = out["tactile_shading_normal"]
    marker_uv = out["tactile_marker_uv_px"]

    assert rgb.shape == (2, h, w, 3)
    assert rgb.dtype == np.uint8
    assert depth.shape == (2, h, w)
    assert normal.shape == (2, h, w, 3)
    assert shading_normal.shape == (2, h, w, 3)
    assert np.isfinite(marker_uv).all()

    # Covered gel surface pixels must have finite depth and unit-length normals.
    valid = np.isfinite(depth)
    assert valid[:, h // 2, w // 2].all()
    assert valid.mean() > 0.5
    assert np.isfinite(normal[valid]).all()
    assert np.isfinite(shading_normal[valid]).all()
    assert np.allclose(np.linalg.norm(normal[valid], axis=-1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(shading_normal[valid], axis=-1), 1.0, atol=1e-5)

    # Non-black illumination on both frames and nonzero optical indentation response.
    assert float(rgb[0].mean()) > 1.0
    assert float(rgb[1].mean()) > 1.0
    rgb_diff = float(np.linalg.norm(rgb[1].astype(float) - rgb[0].astype(float)))
    assert rgb_diff > 0.0
    assert float(out["tactile_depth_delta_m"][1, h // 2, w // 2]) < 0.0


# ---------------------------------------------------------------------------
# O2: End-to-end CUDA TorchRaster vs CPU Raster parity
# ---------------------------------------------------------------------------


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required for TorchRaster",
)
@pytest.mark.parametrize("sensor_name", ("gelsight_mini", "xense_n1"))
def test_cuda_torch_raster_parity(sensor_name: str) -> None:
    """End-to-end CUDA TorchRaster matches CPU Raster on RGB, depth, normals, and markers."""
    sim = build_synthetic_indentation(sensor_name, depth_m=4e-4)
    cam = replace(
        make_lowres_camera(sensor_name, renderer="raster", scale=0.15),
        full_well_e=0.0,
        read_noise_e=0.0,
    )

    cpu_out, cpu_meta = render_tactile(
        sim["surface_rest_m"],
        sim["surface_xyz_m"],
        sim["surface_faces"],
        sim["marker_xyz_m"],
        cam,
        marker_rest=sim["marker_rest_m"],
        device="cpu",
    )
    cuda_out, cuda_meta = render_tactile(
        sim["surface_rest_m"],
        sim["surface_xyz_m"],
        sim["surface_faces"],
        sim["marker_xyz_m"],
        cam,
        marker_rest=sim["marker_rest_m"],
        device="cuda",
    )

    assert set(cuda_out.keys()) == EXPECTED_OUTPUT_KEYS
    assert cuda_meta["profile"] == cpu_meta["profile"] == "raster"
    assert cuda_meta["image_size_px"] == cpu_meta["image_size_px"]

    # RGB parity (allow at most 1 uint8 rounding step from float32/float64 boundary ties).
    cpu_rgb = cpu_out["tactile_rgb"]
    cuda_rgb = cuda_out["tactile_rgb"]
    assert cuda_rgb.shape == cpu_rgb.shape
    assert cuda_rgb.dtype == np.uint8
    rgb_abs_diff = np.abs(cuda_rgb.astype(np.int16) - cpu_rgb.astype(np.int16))
    assert int(rgb_abs_diff.max()) <= 1
    assert float(rgb_abs_diff.mean()) < 0.05

    # Depth and smooth shading normals are continuous across shared triangle edges.
    cpu_depth = cpu_out["tactile_depth_m"]
    cuda_depth = cuda_out["tactile_depth_m"]
    valid_cpu = np.isfinite(cpu_depth)
    valid_cuda = np.isfinite(cuda_depth)
    assert np.array_equal(valid_cpu, valid_cuda)
    assert np.allclose(cuda_depth[valid_cpu], cpu_depth[valid_cpu], atol=1e-5)
    assert np.allclose(
        cuda_out["tactile_depth_delta_m"][valid_cpu],
        cpu_out["tactile_depth_delta_m"][valid_cpu],
        atol=1e-5,
    )
    assert np.allclose(
        cuda_out["tactile_shading_normal"][valid_cpu],
        cpu_out["tactile_shading_normal"][valid_cpu],
        atol=1e-4,
    )

    # Flat face normals agree everywhere except possibly tie-broken regular-grid shared edges.
    flat_match = np.isclose(
        cuda_out["tactile_normal"][valid_cpu],
        cpu_out["tactile_normal"][valid_cpu],
        atol=1e-4,
    ).all(axis=-1)
    assert float(flat_match.mean()) >= 0.99

    # Marker pixel coordinates and displacements match closely.
    assert np.allclose(
        cuda_out["tactile_marker_uv_px"],
        cpu_out["tactile_marker_uv_px"],
        atol=1e-5,
    )
    assert np.allclose(
        cuda_out["tactile_marker_disp_px"],
        cpu_out["tactile_marker_disp_px"],
        atol=1e-5,
    )
