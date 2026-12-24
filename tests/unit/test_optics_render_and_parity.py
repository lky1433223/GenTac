"""Unit tests for physical Raster rendering, sensor invariants, CPU/PyTorch parity, and golden metrics."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
import torch
from scipy.ndimage import gaussian_filter1d

from gentac.rendering.base import prepare_tactile, render_tactile
from gentac.rendering.camera import CameraSpec
from gentac.rendering.cpu_raster import _refracted_samples
from gentac.rendering.refraction import edge_emitters, edge_samples, project, rays
from gentac.rendering.shadow import boundary_topology, visible_from_led
from gentac.rendering.shadow import rasterize as np_rasterize
from gentac.rendering.torch_raster import (
    _blur,
    _plate_light,
    _project,
    _rays,
    _samples,
)
from gentac.rendering.torch_raster import rasterize as th_rasterize
from gentac.rendering.torch_raster import visibility as th_visibility
from gentac.sensors.markers import contact_face_mask
from gentac.sensors.presets import camera_for, get_sensor
from tests.conftest import build_synthetic_indentation

ALL_SENSORS = ("gelsight_mini", "gf225", "xense_n1", "xense_photon", "lab_white")

EXPECTED_OUTPUT_KEYS = {
    "tactile_rgb",
    "tactile_depth_m",
    "tactile_depth_delta_m",
    "tactile_shading_normal",
    "tactile_normal",
    "tactile_marker_uv_px",
    "tactile_marker_disp_px",
}


def _lowres_camera(
    sensor_name: str = "gelsight_mini",
    *,
    scale: float = 0.15,
    edge_samples_wh: tuple[int, int] | None = (2, 2),
) -> CameraSpec:
    """Build a downscaled physical raster CameraSpec for fast deterministic tests."""
    cam = camera_for(sensor_name, renderer="raster")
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
# U6.1: Physical Raster rendering across all 5 sensor presets
# ---------------------------------------------------------------------------


class TestAllSensorsRasterRender:
    """Verify physical raster output schema, shapes, dtypes, and indentation response."""

    @pytest.mark.parametrize("sensor_name", ALL_SENSORS)
    def test_physical_raster_render_all_five_sensors(self, sensor_name: str) -> None:
        """All 5 sensor presets produce valid RGB, depth, normal, and marker outputs."""
        depth_m = 4e-4
        sim = build_synthetic_indentation(sensor_name, depth_m=depth_m)
        cam = _lowres_camera(sensor_name)

        out, meta = render_tactile(
            sim["surface_rest_m"],
            sim["surface_xyz_m"],
            sim["surface_faces"],
            sim["marker_xyz_m"],
            cam,
            marker_rest=sim["marker_rest_m"],
        )

        assert set(out.keys()) == EXPECTED_OUTPUT_KEYS
        assert meta["profile"] == "raster"
        assert meta["image_size_px"] == [cam.width_px, cam.height_px]

        h, w = cam.height_px, cam.width_px
        n_markers = sim["marker_rest_m"].shape[0]
        rgb = out["tactile_rgb"]
        depth = out["tactile_depth_m"]
        depth_delta = out["tactile_depth_delta_m"]
        normal = out["tactile_normal"]
        shading_normal = out["tactile_shading_normal"]
        marker_uv = out["tactile_marker_uv_px"]
        marker_disp = out["tactile_marker_disp_px"]

        assert rgb.shape == (3, h, w, 3)
        assert rgb.dtype == np.uint8
        assert depth.shape == (3, h, w)
        assert depth.dtype == np.float32
        assert depth_delta.shape == (3, h, w)
        assert normal.shape == (3, h, w, 3)
        assert shading_normal.shape == (3, h, w, 3)
        assert marker_uv.shape == (3, n_markers, 2)
        assert marker_disp.shape == (3, n_markers, 2)

        # Finite values on markers and covered gel pixels; unit-length normals.
        assert np.isfinite(marker_uv).all()
        assert np.isfinite(marker_disp).all()
        assert np.allclose(marker_disp[0], 0.0, atol=1e-12)
        valid = np.isfinite(depth)
        assert valid[:, h // 2, w // 2].all()
        assert np.isfinite(normal[valid]).all()
        assert np.isfinite(shading_normal[valid]).all()
        assert np.allclose(np.linalg.norm(normal[valid], axis=-1), 1.0, atol=1e-5)
        assert np.allclose(
            np.linalg.norm(shading_normal[valid], axis=-1), 1.0, atol=1e-5
        )

        # Peak indentation (frame 1) causes a clear optical RGB change; partial release (frame 2) is smaller.
        delta_peak = float(np.linalg.norm(rgb[1].astype(float) - rgb[0].astype(float)))
        delta_release = float(
            np.linalg.norm(rgb[2].astype(float) - rgb[0].astype(float))
        )
        assert delta_peak > 5.0
        assert 0.0 < delta_release < delta_peak

        # Center depth decreases on indentation by ~depth_m (accounting for triangle interpolation).
        center_dd_peak = float(depth_delta[1, h // 2, w // 2])
        center_dd_release = float(depth_delta[2, h // 2, w // 2])
        assert -depth_m - 1e-5 <= center_dd_peak <= -0.6 * depth_m
        assert np.isclose(center_dd_release, 0.25 * center_dd_peak, rtol=0.15)


# ---------------------------------------------------------------------------
# U6.2: Sensor-specific invariants, prepare_tactile streaming & error guards
# ---------------------------------------------------------------------------


class TestOpticalInvariantsAndGuards:
    """Verify lab_white symmetry, gf225 Y-mirroring, streaming parity, and geometry guards."""

    def test_lab_white_four_way_and_grayscale_symmetry(self) -> None:
        """Centered indentation on lab_white with uniform albedo yields symmetric grayscale RGB."""
        sim = build_synthetic_indentation("lab_white")
        cam = replace(
            _lowres_camera("lab_white"),
            texture_path=None,
            draw_markers=False,
            full_well_e=0.0,
            read_noise_e=0.0,
        )
        out, _ = render_tactile(
            sim["surface_rest_m"],
            sim["surface_xyz_m"],
            sim["surface_faces"],
            sim["marker_xyz_m"],
            cam,
            marker_rest=sim["marker_rest_m"],
        )
        rgb = out["tactile_rgb"]

        # Equal white emitters and uniform white albedo produce exact R == G == B.
        for fi in (0, 1):
            assert np.array_equal(rgb[fi, ..., 0], rgb[fi, ..., 1])
            assert np.array_equal(rgb[fi, ..., 0], rgb[fi, ..., 2])

        # Rest frame has exact left-right, top-bottom, and 90-degree symmetry.
        f0 = rgb[0]
        assert np.array_equal(f0, f0[:, ::-1])
        assert np.array_equal(f0, f0[::-1, :])
        assert np.array_equal(f0, np.rot90(f0))

        # Indented frame has exact 180-degree symmetry (grid diagonal is C2-invariant)
        # and <= 1 uint8 level difference under reflection / 90-degree rotation.
        f1 = rgb[1].astype(np.int16)
        assert np.array_equal(f1, f1[::-1, ::-1])
        assert np.abs(f1 - f1[:, ::-1]).max() <= 1
        assert np.abs(f1 - f1[::-1, :]).max() <= 1
        assert np.abs(f1 - np.rot90(f1)).max() <= 1

    def test_gf225_mirror_y_flips_image_without_mutating_inputs(self) -> None:
        """mirror_y=True flips image Y relative to mirror_y=False and keeps 3D inputs immutable."""
        sim = build_synthetic_indentation("gf225", center_xy=(0.0, 0.004))
        surface_copy = sim["surface_xyz_m"].copy()
        marker_copy = sim["marker_xyz_m"].copy()

        cam_mirrored = replace(_lowres_camera("gf225"), mirror_y=True)
        cam_unmirrored = replace(cam_mirrored, mirror_y=False)

        out_m, meta_m = render_tactile(
            sim["surface_rest_m"],
            sim["surface_xyz_m"],
            sim["surface_faces"],
            sim["marker_xyz_m"],
            cam_mirrored,
            marker_rest=sim["marker_rest_m"],
        )
        out_u, meta_u = render_tactile(
            sim["surface_rest_m"],
            sim["surface_xyz_m"],
            sim["surface_faces"],
            sim["marker_xyz_m"],
            cam_unmirrored,
            marker_rest=sim["marker_rest_m"],
        )

        # Input 3D arrays are untouched.
        assert np.array_equal(sim["surface_xyz_m"], surface_copy)
        assert np.array_equal(sim["marker_xyz_m"], marker_copy)

        # Image arrays flip strictly along Y; marker V coordinates map to height - v.
        assert meta_m["axes"]["down"] == "-Y"
        assert meta_u["axes"]["down"] == "+Y"
        assert np.array_equal(out_m["tactile_rgb"], out_u["tactile_rgb"][:, ::-1])
        assert np.array_equal(
            out_m["tactile_depth_m"], out_u["tactile_depth_m"][:, ::-1], equal_nan=True
        )
        assert np.array_equal(
            out_m["tactile_normal"], out_u["tactile_normal"][:, ::-1], equal_nan=True
        )
        assert np.allclose(
            out_m["tactile_marker_uv_px"][..., 0],
            out_u["tactile_marker_uv_px"][..., 0],
            atol=1e-12,
        )
        assert np.allclose(
            out_m["tactile_marker_uv_px"][..., 1],
            cam_mirrored.height_px - out_u["tactile_marker_uv_px"][..., 1],
            atol=1e-12,
        )
        # Off-center +Y indentation actually differs between mirrored and unmirrored images.
        assert not np.array_equal(out_m["tactile_rgb"][1], out_u["tactile_rgb"][1])

    def test_prepare_tactile_streaming_matches_batch_bit_for_bit(self) -> None:
        """Frame-by-frame prepare_tactile with first_frame matches batch render_tactile exactly."""
        sim = build_synthetic_indentation("gelsight_mini")
        cam = replace(
            _lowres_camera("gelsight_mini"),
            full_well_e=5000.0,
            read_noise_e=3.0,
            seed=99,
        )
        batch_out, _ = render_tactile(
            sim["surface_rest_m"],
            sim["surface_xyz_m"],
            sim["surface_faces"],
            sim["marker_xyz_m"],
            cam,
            marker_rest=sim["marker_rest_m"],
        )

        renderer = prepare_tactile(
            sim["surface_rest_m"],
            sim["surface_faces"],
            sim["marker_rest_m"],
            cam,
        )
        for idx in range(len(sim["surface_xyz_m"])):
            frame_out, _ = renderer(
                sim["surface_xyz_m"][idx : idx + 1],
                sim["marker_xyz_m"][idx : idx + 1],
                idx,
            )
            assert np.array_equal(
                frame_out["tactile_rgb"][0], batch_out["tactile_rgb"][idx]
            )
            assert np.array_equal(
                frame_out["tactile_depth_m"][0],
                batch_out["tactile_depth_m"][idx],
                equal_nan=True,
            )
            assert np.array_equal(
                frame_out["tactile_normal"][0],
                batch_out["tactile_normal"][idx],
                equal_nan=True,
            )
            assert np.array_equal(
                frame_out["tactile_shading_normal"][0],
                batch_out["tactile_shading_normal"][idx],
                equal_nan=True,
            )
            assert np.array_equal(
                frame_out["tactile_marker_uv_px"][0],
                batch_out["tactile_marker_uv_px"][idx],
            )

    def test_geometry_guards_camera_plane_and_led_layer(self) -> None:
        """Surface crossing camera plane or intersecting LED/plate bond layer raises ValueError."""
        # Plate-based sensor (gelsight_mini): bond plane at z=0, camera at z=-standoff_m.
        sim_mini = build_synthetic_indentation("gelsight_mini")
        cam_mini = _lowres_camera("gelsight_mini")
        renderer_mini = prepare_tactile(
            sim_mini["surface_rest_m"],
            sim_mini["surface_faces"],
            sim_mini["marker_rest_m"],
            cam_mini,
        )

        crossed_cam = sim_mini["surface_xyz_m"][:1].copy()
        crossed_cam[..., 2] = -cam_mini.standoff_m - 1e-4
        with pytest.raises(ValueError, match="camera plane"):
            renderer_mini(crossed_cam, sim_mini["marker_xyz_m"][:1], 0)

        hit_plate = sim_mini["surface_xyz_m"][:1].copy()
        hit_plate[..., 2] -= 0.005  # Drops below z = 0 bond plane.
        with pytest.raises(ValueError, match="LED layer"):
            renderer_mini(hit_plate, sim_mini["marker_xyz_m"][:1], 0)

        # Non-plate LED sensor (xense_n1): LEDs sit around z = -0.005 + led_radius_m.
        sim_n1 = build_synthetic_indentation("xense_n1")
        cam_n1 = _lowres_camera("xense_n1")
        renderer_n1 = prepare_tactile(
            sim_n1["surface_rest_m"],
            sim_n1["surface_faces"],
            sim_n1["marker_rest_m"],
            cam_n1,
        )
        hit_leds = sim_n1["surface_xyz_m"][:1].copy()
        led_top = max(led.position_m[2] for led in cam_n1.leds) + cam_n1.led_radius_m
        hit_leds[..., 2] = led_top - 1e-4
        with pytest.raises(ValueError, match="LED layer"):
            renderer_n1(hit_leds, sim_n1["marker_xyz_m"][:1], 0)


# ---------------------------------------------------------------------------
# U6.3: NumPy vs PyTorch tensor-level numerical parity on CPU
# ---------------------------------------------------------------------------


class TestNumPyTorchCPUParity:
    """Verify exact CPU numerical parity between NumPy and PyTorch optical kernels."""

    @pytest.mark.parametrize("sensor_name", ("gelsight_mini", "xense_n1"))
    def test_project_and_rays_parity(self, sensor_name: str) -> None:
        """refraction.project/rays match torch_raster._project/_rays with and without a plate."""
        cam = _lowres_camera(sensor_name)
        pts = np.array(
            [
                [0.0, 0.0, 0.0042],
                [0.005, -0.003, 0.0045],
                [-0.008, 0.007, 0.0035],
                [0.011, 0.009, 0.0020],
            ],
            dtype=np.float64,
        )

        np_slopes = project(pts, -cam.standoff_m, cam.interface_z_m, cam.ior, cam.plate)
        th_slopes = _project(torch.as_tensor(pts, dtype=torch.float64), cam).numpy()
        assert np.allclose(np_slopes, th_slopes, atol=1e-13, rtol=1e-13)

        np_o, np_d, np_p = rays(
            np_slopes, -cam.standoff_m, cam.interface_z_m, cam.ior, cam.plate
        )
        th_o, th_d, th_p = (
            t.numpy()
            for t in _rays(torch.as_tensor(np_slopes, dtype=torch.float64), cam)
        )
        assert np.allclose(np_o, th_o, atol=1e-13, rtol=1e-13)
        assert np.allclose(np_d, th_d, atol=1e-13, rtol=1e-13)
        assert np.allclose(np_p, th_p, atol=1e-13, rtol=1e-13)

    def test_rasterize_and_refracted_samples_parity(self) -> None:
        """raster.rasterize and _refracted_samples match torch_visibility.rasterize and _samples."""
        sim = build_synthetic_indentation("gelsight_mini")
        cam = _lowres_camera("gelsight_mini")
        rest, faces = sim["surface_rest_m"], sim["surface_faces"]
        verts_idx, tris = np.unique(
            faces[contact_face_mask(rest, faces)], return_inverse=True
        )
        tris = tris.reshape(-1, 3)
        # Normalize winding identically to prepare_tactile.
        mat_xy = rest[verts_idx, :2]
        rest_t = mat_xy[tris]
        ea, eb = rest_t[:, 1] - rest_t[:, 0], rest_t[:, 2] - rest_t[:, 0]
        rev = (ea[:, 0] * eb[:, 1] - ea[:, 1] * eb[:, 0]) < 0
        tris[rev] = tris[rev, ::-1]
        mat_uv = (mat_xy - mat_xy.min(axis=0)) / np.ptp(mat_xy, axis=0)

        frame = sim["surface_xyz_m"][1, verts_idx]
        z = frame[:, 2] + cam.standoff_m
        w, h = cam.width_px, cam.height_px
        principal = np.array([w / 2.0, h / 2.0])
        extent = np.abs(
            project(
                rest[verts_idx], -cam.standoff_m, cam.interface_z_m, cam.ior, cam.plate
            )
        ).max(axis=0)
        focal = float(0.94 * np.min(principal / extent))
        xy = (
            focal
            * project(frame, -cam.standoff_m, cam.interface_z_m, cam.ior, cam.plate)
            + principal
        )

        np_ids, _ = np_rasterize(xy, tris, 1.0 / z, w, h)
        th_ids, _ = th_rasterize(
            torch.as_tensor(xy, dtype=torch.float64),
            torch.as_tensor(tris, dtype=torch.long),
            torch.as_tensor(z, dtype=torch.float64),
            w,
            h,
        )
        assert np.array_equal(np_ids, th_ids.numpy())

        # Also compare refracted intersection sampling on valid pixels.
        px, py = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        slopes = (np.stack((px, py), axis=-1) - principal) / focal
        origins, refracted, _ = rays(
            slopes, -cam.standoff_m, cam.interface_z_m, cam.ior, cam.plate
        )
        valid = np_ids >= 0
        face_xyz = frame[tris]
        face_normals = np.cross(
            face_xyz[:, 2] - face_xyz[:, 0], face_xyz[:, 1] - face_xyz[:, 0]
        )
        surf_normals = np.zeros_like(frame)
        np.add.at(surf_normals, tris.ravel(), np.repeat(face_normals, 3, axis=0))

        np_xyz, np_dist, np_uv, _, np_smooth = _refracted_samples(
            frame,
            tris,
            np_ids[valid],
            face_normals,
            surf_normals,
            mat_uv,
            origins[valid],
            refracted[valid],
        )
        th_xyz, th_dist, th_uv, _, th_smooth = (
            t.numpy()
            for t in _samples(
                torch.as_tensor(frame, dtype=torch.float64),
                torch.as_tensor(tris, dtype=torch.long),
                torch.as_tensor(np_ids[valid], dtype=torch.long),
                torch.as_tensor(mat_uv, dtype=torch.float64),
                torch.as_tensor(origins[valid], dtype=torch.float64),
                torch.as_tensor(refracted[valid], dtype=torch.float64),
            )
        )
        assert np.allclose(np_xyz, th_xyz, atol=1e-12)
        assert np.allclose(np_dist, th_dist, atol=1e-12)
        assert np.allclose(np_uv, th_uv, atol=1e-12)
        assert np.allclose(np_smooth, th_smooth, atol=1e-12)

    def test_visibility_parity_with_occlusions(self) -> None:
        """shadow.visible_from_led matches torch_visibility.visibility across multiple LEDs."""
        sim = build_synthetic_indentation("xense_n1", depth_m=1.2e-3, radius_m=2.5e-3)
        cam = _lowres_camera("xense_n1")
        rest, faces = sim["surface_rest_m"], sim["surface_faces"]
        verts_idx, tris = np.unique(
            faces[contact_face_mask(rest, faces)], return_inverse=True
        )
        tris = tris.reshape(-1, 3)
        frame = sim["surface_xyz_m"][1, verts_idx]
        points = frame[tris].mean(axis=1)

        # Include both nominal N1 LEDs and grazing off-axis lights that create real shadows.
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
        assert np.any(~np_vis), (
            "Expected non-trivial occlusions in visibility parity test"
        )

        th_topo = tuple(torch.as_tensor(v) for v in topo)
        th_vis = th_visibility(
            torch.as_tensor(frame, dtype=torch.float64),
            torch.as_tensor(tris, dtype=torch.long),
            torch.as_tensor(points, dtype=torch.float64),
            torch.as_tensor(led_positions, dtype=torch.float64)[:, None, :],
            th_topo,
        ).numpy()
        th_vis_no_topo = th_visibility(
            torch.as_tensor(frame, dtype=torch.float64),
            torch.as_tensor(tris, dtype=torch.long),
            torch.as_tensor(points, dtype=torch.float64),
            torch.as_tensor(led_positions, dtype=torch.float64)[:, None, :],
            None,
        ).numpy()

        assert np.array_equal(np_vis, th_vis)
        assert np.array_equal(np_vis, th_vis_no_topo)

    def test_plate_light_and_gaussian_blur_parity(self) -> None:
        """edge_samples matches torch_light._plate_light, and scipy gaussian_filter1d matches _blur."""
        spec = get_sensor("gelsight_mini")
        cam = _lowres_camera("gelsight_mini", edge_samples_wh=(2, 2))
        span = np.asarray(spec.gel.size_m[:2], dtype=float)
        points = np.array(
            [
                [0.0, 0.0, 0.0045],
                [0.004, -0.003, 0.0042],
                [-0.006, 0.005, 0.0039],
            ],
            dtype=np.float64,
        )

        emitters = list(edge_emitters(cam, span))
        pos_arr = np.asarray([e[0] for e in emitters], dtype=np.float64)
        axis_arr = np.asarray([e[1] for e in emitters], dtype=np.float64)
        weights = np.asarray([e[3] for e in emitters], dtype=np.float64)

        np_samples = list(edge_samples(cam, span, points))
        np_light = np.stack([s[2] for s in np_samples], axis=0)
        np_intensity = np.stack([s[3] for s in np_samples], axis=0)

        th_light, th_flux = _plate_light(
            cam,
            torch.as_tensor(points, dtype=torch.float64),
            torch.as_tensor(pos_arr, dtype=torch.float64)[:, None, :],
            torch.as_tensor(axis_arr, dtype=torch.float64)[:, None, :],
        )
        assert np.allclose(np_light, th_light.numpy(), atol=1e-13)
        assert np.allclose(
            np_intensity, th_flux.numpy() * weights[:, None], atol=1e-13, rtol=1e-12
        )

        # Gaussian blur parity against scipy.ndimage.gaussian_filter1d(..., mode="reflect").
        rng = np.random.default_rng(123)
        img = rng.random((36, 48, 3)).astype(np.float32)
        sigma = 1.35
        sp_blur = gaussian_filter1d(
            gaussian_filter1d(img, sigma, axis=0, mode="reflect"),
            sigma,
            axis=1,
            mode="reflect",
        )
        radius = int(4 * sigma + 0.5)
        kx = torch.arange(-radius, radius + 1, dtype=torch.float64)
        kernel = torch.exp(-0.5 * (kx / sigma) ** 2)
        kernel = kernel / kernel.sum()
        th_blur = _blur(torch.as_tensor(img, dtype=torch.float32), kernel).numpy()
        assert np.allclose(sp_blur, th_blur, atol=1e-6)


# ---------------------------------------------------------------------------
# U6.4: Deterministic characterization / golden statistics check
# ---------------------------------------------------------------------------


class TestOpticalGoldenStatistics:
    """Lock down deterministic optical summary statistics for refactor regression detection."""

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
    def test_deterministic_golden_statistics(
        self, sensor_name: str, expected: dict[str, object]
    ) -> None:
        """Channel means, indentation delta, center depth, and marker projections match golden stats."""
        sim = build_synthetic_indentation(sensor_name)
        cam = _lowres_camera(sensor_name)
        out, _ = render_tactile(
            sim["surface_rest_m"],
            sim["surface_xyz_m"],
            sim["surface_faces"],
            sim["marker_xyz_m"],
            cam,
            marker_rest=sim["marker_rest_m"],
        )

        rgb = out["tactile_rgb"]
        depth = out["tactile_depth_m"]
        depth_delta = out["tactile_depth_delta_m"]
        marker_uv = out["tactile_marker_uv_px"]
        marker_disp = out["tactile_marker_disp_px"]
        h, w = depth.shape[1:]

        assert np.allclose(rgb[0].mean(axis=(0, 1)), expected["rgb_mean_f0"], atol=1e-2)
        assert np.allclose(rgb[1].mean(axis=(0, 1)), expected["rgb_mean_f1"], atol=1e-2)
        l2_delta = float(np.linalg.norm(rgb[1].astype(float) - rgb[0].astype(float)))
        assert np.isclose(l2_delta, expected["rgb_l2_delta_f1_f0"], atol=1e-2)

        assert np.isclose(
            float(depth[0, h // 2, w // 2]), expected["center_depth_f0"], atol=1e-5
        )
        assert np.isclose(
            float(depth[1, h // 2, w // 2]), expected["center_depth_f1"], atol=1e-5
        )
        assert np.isclose(
            float(depth_delta[1, h // 2, w // 2]),
            expected["center_depth_delta_f1"],
            atol=1e-5,
        )
        assert np.allclose(marker_uv[0, 0], expected["marker_uv_f0_0"], atol=1e-5)
        max_disp = float(np.linalg.norm(marker_disp[1], axis=-1).max())
        assert np.isclose(max_disp, expected["max_marker_disp_px_f1"], atol=1e-5)
