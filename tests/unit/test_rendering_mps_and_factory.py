"""Unit tests for gentac.rendering factory dispatch, CPU/Torch parity, and Apple MPS."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from gentac.rendering import (
    CameraSpec,
    CpuRasterRenderer,
    MitsubaPathtraceRenderer,
    PreparedOptics,
    TactileFrame,
    TorchRasterRenderer,
    create_renderer,
    prepare_tactile,
    render_tactile,
)
from gentac.sensors import get_sensor_model
from tests.conftest import build_synthetic_indentation

_OPTICS_DIR = Path(__file__).resolve().parents[2] / "src" / "gentac" / "optics"


def _lowres_rendering_camera(
    sensor_name: str = "gelsight_mini",
    *,
    profile: str = "raster",
    scale: float = 0.15,
    edge_samples_wh: tuple[int, int] | None = (2, 2),
) -> CameraSpec:
    """Build a downscaled gentac.rendering.CameraSpec directly from sensor optics JSON."""
    model = get_sensor_model(sensor_name)
    cam = CameraSpec.from_json(
        _OPTICS_DIR / model.optics_file,
        plate=model.plate,
    )
    cam = replace(cam, profile=profile)
    width = max(24, round(cam.width_px * scale))
    height = max(18, round(cam.height_px * scale))
    width += width % 2
    height += height % 2
    sx = width / cam.width_px
    focal = cam.focal_length_px * sx if cam.focal_length_px is not None else None
    updates: dict[str, object] = {
        "width_px": width,
        "height_px": height,
        "focal_length_px": focal,
        "blur_sigma_px": cam.blur_sigma_px * sx if cam.blur_sigma_px else 0.0,
    }
    if cam.edge_lights and edge_samples_wh is not None:
        updates["edge_samples_wh"] = edge_samples_wh
    return replace(cam, **updates)


# ---------------------------------------------------------------------------
# Factory dispatch and PreparedOptics validation
# ---------------------------------------------------------------------------


class TestRendererFactory:
    """Verify create_renderer dispatches cleanly across profiles and devices."""

    def test_factory_dispatches_cpu_torch_cpu_and_pathtrace(self) -> None:
        """Factory instantiates CpuRasterRenderer, TorchRasterRenderer, and MitsubaPathtraceRenderer."""
        sim = build_synthetic_indentation("gelsight_mini")
        cam_raster = _lowres_rendering_camera("gelsight_mini", profile="raster")
        cam_trace = _lowres_rendering_camera("gelsight_mini", profile="pathtrace")
        cam_analytic = CameraSpec(width_px=32, height_px=24, profile="analytic")

        r_cpu = create_renderer(
            sim["surface_rest_m"],
            sim["surface_faces"],
            sim["marker_rest_m"],
            cam_raster,
            device="cpu",
        )
        assert isinstance(r_cpu, CpuRasterRenderer)
        assert isinstance(r_cpu.optics, PreparedOptics)
        assert r_cpu.optics.marker_radius_px > 0

        r_torch_str = create_renderer(
            sim["surface_rest_m"],
            sim["surface_faces"],
            sim["marker_rest_m"],
            cam_raster,
            device="torch-cpu",
        )
        assert isinstance(r_torch_str, TorchRasterRenderer)
        assert r_torch_str.device == torch.device("cpu")
        assert r_torch_str.compute_dtype == torch.float64

        r_torch_dev = create_renderer(
            sim["surface_rest_m"],
            sim["surface_faces"],
            sim["marker_rest_m"],
            cam_raster,
            device=torch.device("cpu"),
        )
        assert isinstance(r_torch_dev, TorchRasterRenderer)
        assert r_torch_dev.device == torch.device("cpu")
        assert r_torch_dev.compute_dtype == torch.float64

        r_trace = create_renderer(
            sim["surface_rest_m"],
            sim["surface_faces"],
            sim["marker_rest_m"],
            cam_trace,
            device="cpu",
        )
        assert isinstance(r_trace, MitsubaPathtraceRenderer)
        assert r_trace.variant == "scalar_rgb"

        r_analytic = create_renderer(
            sim["surface_rest_m"],
            sim["surface_faces"],
            sim["marker_rest_m"],
            cam_analytic,
            device="cpu",
        )
        assert isinstance(r_analytic, CpuRasterRenderer)
        assert not r_analytic.optics.physical

    def test_factory_rejects_invalid_device_and_profile_combinations(self) -> None:
        """Non-CPU devices on pathtrace/analytic and unknown devices raise ValueError."""
        sim = build_synthetic_indentation("gelsight_mini")
        cam_raster = _lowres_rendering_camera("gelsight_mini", profile="raster")
        cam_trace = _lowres_rendering_camera("gelsight_mini", profile="pathtrace")

        with pytest.raises(ValueError, match="requires the raster renderer"):
            create_renderer(
                sim["surface_rest_m"],
                sim["surface_faces"],
                sim["marker_rest_m"],
                cam_trace,
                device="torch-cpu",
            )

        with pytest.raises(ValueError, match="Unsupported device"):
            create_renderer(
                sim["surface_rest_m"],
                sim["surface_faces"],
                sim["marker_rest_m"],
                cam_raster,
                device="invalid_accel",
            )


# ---------------------------------------------------------------------------
# CPU golden regression & Torch CPU end-to-end parity
# ---------------------------------------------------------------------------


class TestCpuAndTorchCpuParity:
    """Verify CpuRasterRenderer golden stats and TorchRasterRenderer CPU parity."""

    @pytest.mark.parametrize(
        ("sensor_name", "expected"),
        [
            (
                "gelsight_mini",
                {
                    "rgb_mean_f0": [42.19155093, 44.10532407, 45.48611111],
                    "rgb_mean_f1": [42.17881944, 44.09606481, 45.48148148],
                    "rgb_l2_delta_f1_f0": 27.56809750,
                    "center_depth_f0": 0.02450000,
                    "center_depth_f1": 0.02419229,
                    "center_depth_delta_f1": -0.00030771,
                    "marker_uv_f0_0": [6.84470203, 4.47758866],
                    "max_marker_disp_px_f1": 0.00947205,
                },
            ),
            (
                "xense_n1",
                {
                    "rgb_mean_f0": [63.16635220, 63.15754717, 75.75188679],
                    "rgb_mean_f1": [63.16446541, 63.15660377, 75.75157233],
                    "rgb_l2_delta_f1_f0": 23.15167381,
                    "center_depth_f0": 0.02199528,
                    "center_depth_f1": 0.02165298,
                    "center_depth_delta_f1": -0.00034230,
                    "marker_uv_f0_0": [4.67212005, 5.32399069],
                    "max_marker_disp_px_f1": 0.04027306,
                },
            ),
        ],
    )
    def test_cpu_raster_matches_golden_statistics(
        self, sensor_name: str, expected: dict[str, object]
    ) -> None:
        """New CpuRasterRenderer matches the existing golden statistics to machine precision."""
        sim = build_synthetic_indentation(sensor_name)
        cam = _lowres_rendering_camera(sensor_name)
        out, _ = render_tactile(
            sim["surface_rest_m"],
            sim["surface_xyz_m"],
            sim["surface_faces"],
            sim["marker_xyz_m"],
            cam,
            marker_rest=sim["marker_rest_m"],
            device="cpu",
        )
        rgb = out["tactile_rgb"]
        depth = out["tactile_depth_m"]
        depth_delta = out["tactile_depth_delta_m"]
        marker_uv = out["tactile_marker_uv_px"]
        marker_disp = out["tactile_marker_disp_px"]
        h, w = depth.shape[1:]

        assert np.allclose(rgb[0].mean(axis=(0, 1)), expected["rgb_mean_f0"], atol=1e-6)
        assert np.allclose(rgb[1].mean(axis=(0, 1)), expected["rgb_mean_f1"], atol=1e-6)
        l2_delta = float(np.linalg.norm(rgb[1].astype(float) - rgb[0].astype(float)))
        assert np.isclose(l2_delta, expected["rgb_l2_delta_f1_f0"], atol=1e-6)
        assert np.isclose(
            float(depth[0, h // 2, w // 2]), expected["center_depth_f0"], atol=1e-6
        )
        assert np.isclose(
            float(depth[1, h // 2, w // 2]), expected["center_depth_f1"], atol=1e-6
        )
        assert np.isclose(
            float(depth_delta[1, h // 2, w // 2]),
            expected["center_depth_delta_f1"],
            atol=1e-6,
        )
        assert np.allclose(marker_uv[0, 0], expected["marker_uv_f0_0"], atol=1e-6)
        max_disp = float(np.linalg.norm(marker_disp[1], axis=-1).max())
        assert np.isclose(max_disp, expected["max_marker_disp_px_f1"], atol=1e-6)

    @pytest.mark.parametrize("sensor_name", ("gelsight_mini", "xense_n1", "gf225"))
    def test_torch_cpu_matches_cpu_raster_end_to_end(self, sensor_name: str) -> None:
        """TorchRasterRenderer on torch-cpu (float64) matches CpuRasterRenderer tightly."""
        sim = build_synthetic_indentation(sensor_name)
        cam = _lowres_rendering_camera(sensor_name)

        cpu_out, cpu_meta = render_tactile(
            sim["surface_rest_m"],
            sim["surface_xyz_m"],
            sim["surface_faces"],
            sim["marker_xyz_m"],
            cam,
            marker_rest=sim["marker_rest_m"],
            device="cpu",
        )
        th_out, th_meta = render_tactile(
            sim["surface_rest_m"],
            sim["surface_xyz_m"],
            sim["surface_faces"],
            sim["marker_xyz_m"],
            cam,
            marker_rest=sim["marker_rest_m"],
            device="torch-cpu",
        )

        assert set(cpu_out.keys()) == set(th_out.keys())
        assert cpu_meta["profile"] == th_meta["profile"]
        assert cpu_meta["image_size_px"] == th_meta["image_size_px"]
        assert cpu_meta["axes"] == th_meta["axes"]

        rgb_diff = np.abs(
            cpu_out["tactile_rgb"].astype(np.int16)
            - th_out["tactile_rgb"].astype(np.int16)
        )
        assert int(rgb_diff.max()) <= 1
        assert float(rgb_diff.mean()) < 0.05

        valid = np.isfinite(cpu_out["tactile_depth_m"]) & np.isfinite(
            th_out["tactile_depth_m"]
        )
        assert np.array_equal(
            np.isfinite(cpu_out["tactile_depth_m"]),
            np.isfinite(th_out["tactile_depth_m"]),
        )
        assert np.allclose(
            cpu_out["tactile_depth_m"][valid],
            th_out["tactile_depth_m"][valid],
            atol=1e-6,
        )
        assert np.allclose(
            cpu_out["tactile_normal"][valid],
            th_out["tactile_normal"][valid],
            atol=1e-5,
        )
        assert np.allclose(
            cpu_out["tactile_shading_normal"][valid],
            th_out["tactile_shading_normal"][valid],
            atol=1e-5,
        )
        assert np.allclose(
            cpu_out["tactile_marker_uv_px"],
            th_out["tactile_marker_uv_px"],
            atol=1e-6,
        )

    def test_torch_cpu_with_distortion_and_blur(self) -> None:
        """Radial distortion resampling and Gaussian blur match between CPU and Torch CPU."""
        sim = build_synthetic_indentation("gelsight_mini")
        cam = replace(
            _lowres_rendering_camera("gelsight_mini"),
            radial_k1=-0.08,
            radial_k2=0.02,
            blur_sigma_px=0.8,
        )
        cpu_out, _ = render_tactile(
            sim["surface_rest_m"],
            sim["surface_xyz_m"],
            sim["surface_faces"],
            sim["marker_xyz_m"],
            cam,
            marker_rest=sim["marker_rest_m"],
            device="cpu",
        )
        th_out, _ = render_tactile(
            sim["surface_rest_m"],
            sim["surface_xyz_m"],
            sim["surface_faces"],
            sim["marker_xyz_m"],
            cam,
            marker_rest=sim["marker_rest_m"],
            device="torch-cpu",
        )
        rgb_diff = np.abs(
            cpu_out["tactile_rgb"].astype(np.int16)
            - th_out["tactile_rgb"].astype(np.int16)
        )
        assert int(rgb_diff.max()) <= 1
        assert np.allclose(
            cpu_out["tactile_marker_uv_px"],
            th_out["tactile_marker_uv_px"],
            atol=1e-6,
        )

    def test_prepare_tactile_and_render_frame_api(self) -> None:
        """prepare_tactile and TactileRenderer.render_frame match render_tactile."""
        sim = build_synthetic_indentation("gelsight_mini")
        cam = _lowres_rendering_camera("gelsight_mini")

        batch_out, _ = render_tactile(
            sim["surface_rest_m"],
            sim["surface_xyz_m"],
            sim["surface_faces"],
            sim["marker_xyz_m"],
            cam,
            marker_rest=sim["marker_rest_m"],
            device="torch-cpu",
        )
        stream_fn = prepare_tactile(
            sim["surface_rest_m"],
            sim["surface_faces"],
            sim["marker_rest_m"],
            cam,
            device="torch-cpu",
        )
        renderer = create_renderer(
            sim["surface_rest_m"],
            sim["surface_faces"],
            sim["marker_rest_m"],
            cam,
            device="torch-cpu",
        )
        frame1 = renderer.render_frame(
            sim["surface_xyz_m"][1, renderer.optics.vertices], 1
        )
        assert isinstance(frame1, TactileFrame)
        assert np.array_equal(frame1.rgb, batch_out["tactile_rgb"][1])

        step1_out, _ = stream_fn(sim["surface_xyz_m"][1:2], sim["marker_xyz_m"][1:2], 1)
        assert np.array_equal(step1_out["tactile_rgb"][0], batch_out["tactile_rgb"][1])


# ---------------------------------------------------------------------------
# Apple Silicon MPS end-to-end verification
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not torch.backends.mps.is_available(),
    reason="Apple Silicon MPS device not available",
)
class TestAppleSiliconMpsRaster:
    """Verify TorchRasterRenderer runs cleanly in float32 on Apple Silicon MPS."""

    @pytest.mark.parametrize("sensor_name", ("gelsight_mini", "xense_n1", "gf225"))
    def test_mps_end_to_end_matches_cpu_raster(self, sensor_name: str) -> None:
        """MPS float32 renderer runs cleanly and closely matches CpuRasterRenderer."""
        sim = build_synthetic_indentation(sensor_name)
        cam = _lowres_rendering_camera(sensor_name)

        renderer = create_renderer(
            sim["surface_rest_m"],
            sim["surface_faces"],
            sim["marker_rest_m"],
            cam,
            device="mps",
        )
        assert isinstance(renderer, TorchRasterRenderer)
        assert renderer.device.type == "mps"
        assert renderer.compute_dtype == torch.float32

        mps_out, mps_meta = renderer.render_batch(
            sim["surface_xyz_m"], sim["marker_xyz_m"]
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

        assert mps_meta["image_size_px"] == cpu_meta["image_size_px"]
        assert mps_out["tactile_rgb"].dtype == np.uint8

        valid_cpu = np.isfinite(cpu_out["tactile_depth_m"])
        valid_mps = np.isfinite(mps_out["tactile_depth_m"])
        assert np.array_equal(valid_cpu, valid_mps)

        rgb_diff = np.abs(
            cpu_out["tactile_rgb"].astype(np.int16)
            - mps_out["tactile_rgb"].astype(np.int16)
        )
        assert int(rgb_diff.max()) <= 2
        assert float(rgb_diff.mean()) < 0.1

        assert np.allclose(
            cpu_out["tactile_depth_m"][valid_cpu],
            mps_out["tactile_depth_m"][valid_cpu],
            atol=1e-5,
        )
        assert np.allclose(
            cpu_out["tactile_normal"][valid_cpu],
            mps_out["tactile_normal"][valid_cpu],
            atol=1e-4,
        )
        assert np.allclose(
            cpu_out["tactile_shading_normal"][valid_cpu],
            mps_out["tactile_shading_normal"][valid_cpu],
            atol=1e-4,
        )
        assert np.allclose(
            cpu_out["tactile_marker_uv_px"],
            mps_out["tactile_marker_uv_px"],
            atol=1e-3,
        )

    def test_mps_with_distortion_blur_and_shot_noise(self) -> None:
        """MPS supports lens distortion, Gaussian blur, and Poisson/readout noise."""
        sim = build_synthetic_indentation("gelsight_mini")
        cam = replace(
            _lowres_rendering_camera("gelsight_mini"),
            radial_k1=-0.08,
            radial_k2=0.02,
            blur_sigma_px=0.8,
            full_well_e=5000.0,
            read_noise_e=2.5,
        )
        mps_out, _ = render_tactile(
            sim["surface_rest_m"],
            sim["surface_xyz_m"],
            sim["surface_faces"],
            sim["marker_xyz_m"],
            cam,
            marker_rest=sim["marker_rest_m"],
            device="mps",
        )
        assert mps_out["tactile_rgb"].shape == (3, cam.height_px, cam.width_px, 3)
        assert np.isfinite(mps_out["tactile_marker_uv_px"]).all()
        valid = np.isfinite(mps_out["tactile_depth_m"])
        assert valid.any()
        assert np.isfinite(mps_out["tactile_normal"][valid]).all()

    def test_mps_occluded_visibility_matches_cpu(self) -> None:
        """MPS float32 shadow-ray binning and scatter_reduce match CPU under deep occlusion."""
        from gentac.rendering.shadow import boundary_topology, visible_from_led
        from gentac.rendering.torch_raster import visibility as th_visibility
        from gentac.sensors import contact_face_mask

        sim = build_synthetic_indentation("xense_n1", depth_m=1.2e-3, radius_m=2.5e-3)
        cam = _lowres_rendering_camera("xense_n1")
        rest, faces = sim["surface_rest_m"], sim["surface_faces"]
        verts_idx, tris = np.unique(
            faces[contact_face_mask(rest, faces)], return_inverse=True
        )
        tris = tris.reshape(-1, 3)
        frame = sim["surface_xyz_m"][1, verts_idx]
        points = frame[tris].mean(axis=1)
        led_positions = np.array(
            [led.position_m for led in cam.leds]
            + [[-0.015, 0.0, 0.0], [0.015, 0.0, 0.0]],
            dtype=np.float64,
        )
        topo = boundary_topology(tris)
        assert topo is not None

        np_vis = np.stack(
            [visible_from_led(frame, tris, points, pos, topo) for pos in led_positions],
            axis=0,
        )
        assert np.any(~np_vis)

        mps = torch.device("mps")
        mps_topo = tuple(torch.as_tensor(v, device=mps) for v in topo)
        mps_vis = (
            th_visibility(
                torch.as_tensor(frame, dtype=torch.float32, device=mps),
                torch.as_tensor(tris, dtype=torch.long, device=mps),
                torch.as_tensor(points, dtype=torch.float32, device=mps),
                torch.as_tensor(led_positions, dtype=torch.float32, device=mps)[
                    :, None, :
                ],
                mps_topo,
            )
            .cpu()
            .numpy()
        )
        agreement = float((np_vis == mps_vis).mean())
        assert agreement >= 0.995
