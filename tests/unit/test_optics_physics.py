"""Pure unit tests for optical physics primitives (refraction, plate optics, shadow, raster, imager, speckle)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from gentac.rendering.camera import EdgeLight
from gentac.rendering.imager import (
    distort,
    inverse_grid,
    readout,
    resample,
    speckle_texture,
)
from gentac.rendering.refraction import (
    edge_emitters,
    edge_samples,
    fresnel,
    project,
    rays,
)
from gentac.rendering.shadow import boundary_topology, rasterize, visible_from_led
from gentac.sensors.geometry import make_gel_mesh
from gentac.sensors.markers import contact_face_mask
from gentac.sensors.presets import camera_for, get_sensor
from gentac.sensors.spec import PlateSpec

# ---------------------------------------------------------------------------
# U5.1: refraction.py (fresnel, project, rays)
# ---------------------------------------------------------------------------


class TestRefraction:
    """Verify Fresnel power transmission and planar multi-interface ray refraction."""

    @pytest.mark.parametrize(
        ("n1", "n2"),
        [(1.0, 1.41), (1.0, 1.49), (1.49, 1.41), (1.41, 1.0), (1.41, 1.41)],
    )
    def test_fresnel_normal_incidence_exact_transmittance(
        self, n1: float, n2: float
    ) -> None:
        """At normal incidence (c1=c2=1), fresnel returns 1 - ((n1-n2)/(n1+n2))**2."""
        c1 = np.array([1.0])
        c2 = np.array([1.0])
        got = fresnel(n1, n2, c1, c2)
        expected = 1.0 - ((n1 - n2) / (n1 + n2)) ** 2
        assert np.allclose(got, expected, atol=1e-15)
        assert 0.0 <= float(got[0]) <= 1.0

    def test_fresnel_bounds_symmetry_and_brewster(self) -> None:
        """Fresnel transmittance stays in [0, 1], obeys reciprocity, and hits T_p=1 at Brewster angle."""
        n1, n2 = 1.0, 1.49
        theta1 = np.linspace(0.0, np.deg2rad(80.0), 64)
        s1 = np.sin(theta1)
        c1 = np.cos(theta1)
        s2 = (n1 / n2) * s1
        c2 = np.sqrt(1.0 - s2 * s2)

        t_fwd = fresnel(n1, n2, c1, c2)
        t_rev = fresnel(n2, n1, c2, c1)
        assert np.all((t_fwd >= 0.0) & (t_fwd <= 1.0))
        assert np.all(t_fwd < 1.0)
        assert np.allclose(t_fwd, t_rev, atol=1e-15)

        # Matched media give unit transmission at all angles.
        assert np.allclose(fresnel(1.41, 1.41, c1, c1), 1.0, atol=1e-15)

        # At Brewster's angle tan(theta_B) = n2 / n1, p-polarized transmittance T_p = 1.
        theta_b = np.arctan2(n2, n1)
        cb1 = np.array([np.cos(theta_b)])
        cb2 = np.array([np.cos(np.arcsin((n1 / n2) * np.sin(theta_b)))])
        t_s = 4.0 * n1 * n2 * cb1 * cb2 / (n1 * cb1 + n2 * cb2) ** 2
        expected_brewster = 0.5 * (t_s + 1.0)
        assert np.allclose(fresnel(n1, n2, cb1, cb2), expected_brewster, atol=1e-14)

    def test_project_and_rays_no_refraction_identity(self) -> None:
        """With ior=1 and no plate, project and rays reduce to ideal pinhole geometry."""
        camera_z = -0.020
        interface_z = -0.004
        pts = np.array(
            [
                [0.0, 0.0, 0.004],
                [0.006, -0.004, 0.005],
                [-0.009, 0.008, 0.002],
            ],
            dtype=float,
        )
        slopes = project(pts, camera_z, interface_z, ior=1.0, plate=None)
        expected_slopes = pts[:, :2] / (pts[:, 2:3] - camera_z)
        assert np.allclose(slopes, expected_slopes, atol=1e-15)

        origins, dirs, trans = rays(slopes, camera_z, interface_z, ior=1.0, plate=None)
        assert np.allclose(origins[:, 2], interface_z, atol=1e-15)
        assert np.allclose(np.linalg.norm(dirs, axis=-1), 1.0, atol=1e-15)
        assert np.allclose(trans, 1.0, atol=1e-15)
        t = (pts[:, 2] - origins[:, 2]) / dirs[:, 2]
        hit = origins + t[:, None] * dirs
        assert np.allclose(hit, pts, atol=1e-14)

    def test_project_rays_roundtrip_single_interface(self) -> None:
        """Single air-gel interface (N1-like) satisfies Snell's law and exact ray round-trip."""
        camera_z = -0.017
        interface_z = -0.007
        ior = 1.40
        pts = np.array(
            [
                [0.0, 0.0, 0.005],
                [0.004, 0.0, 0.0045],
                [-0.007, 0.009, 0.003],
                [0.008, -0.012, 0.0025],
            ],
            dtype=float,
        )
        slopes = project(pts, camera_z, interface_z, ior=ior, plate=None)
        origins, dirs, trans = rays(slopes, camera_z, interface_z, ior=ior, plate=None)

        assert np.allclose(origins[:, 2], interface_z, atol=1e-15)
        assert np.allclose(np.linalg.norm(dirs, axis=-1), 1.0, atol=1e-15)
        assert np.all(dirs[:, 2] > 0.0)
        assert np.all((trans > 0.0) & (trans < 1.0))

        # Snell's law: n_air * sin(theta_air) == n_gel * sin(theta_gel).
        radial_slope = np.hypot(slopes[:, 0], slopes[:, 1])
        sin_air = radial_slope / np.hypot(1.0, radial_slope)
        cos_air = 1.0 / np.hypot(1.0, radial_slope)
        sin_gel = np.hypot(dirs[:, 0], dirs[:, 1])
        cos_gel = dirs[:, 2]
        assert np.allclose(sin_air, ior * sin_gel, atol=1e-14)
        assert np.allclose(trans, fresnel(1.0, ior, cos_air, cos_gel), atol=1e-14)

        # Trace forward from the interface to the target Z planes.
        t = (pts[:, 2] - origins[:, 2]) / dirs[:, 2]
        hit = origins + t[:, None] * dirs
        assert np.allclose(hit, pts, atol=1e-12)

    def test_project_rays_roundtrip_dual_interface_with_plate_attenuation(self) -> None:
        """Dual-interface air -> PMMA plate -> gel round-trips accurately and applies Beer loss."""
        plate_lossy = PlateSpec(
            thickness_m=0.004,
            ior=1.49,
            absorption_m_inv=15.0,
            scattering_m_inv=5.0,
        )
        plate_lossless = replace(
            plate_lossy, absorption_m_inv=0.0, scattering_m_inv=0.0
        )
        camera_z = -0.020
        interface_z = -plate_lossy.thickness_m
        gel_ior = 1.41
        pts = np.array(
            [
                [0.0, 0.0, 0.0045],
                [0.006, 0.003, 0.0042],
                [-0.011, 0.009, 0.0038],
                [0.012, -0.009, 0.0015],
            ],
            dtype=float,
        )

        slopes = project(pts, camera_z, interface_z, ior=gel_ior, plate=plate_lossy)
        origins, dirs, trans_lossy = rays(
            slopes, camera_z, interface_z, ior=gel_ior, plate=plate_lossy
        )
        origins_0, dirs_0, trans_lossless = rays(
            slopes, camera_z, interface_z, ior=gel_ior, plate=plate_lossless
        )

        # Geometry is independent of plate extinction; origins sit on the z=0 bond plane.
        assert np.allclose(origins, origins_0, atol=1e-15)
        assert np.allclose(dirs, dirs_0, atol=1e-15)
        assert np.allclose(origins[:, 2], 0.0, atol=1e-15)
        assert np.allclose(np.linalg.norm(dirs, axis=-1), 1.0, atol=1e-15)

        # Forward trace hits original 3D points accurately.
        t = (pts[:, 2] - origins[:, 2]) / dirs[:, 2]
        hit = origins + t[:, None] * dirs
        assert np.allclose(hit, pts, atol=1e-12)

        # Verify exact Beer-Lambert plate attenuation factor.
        radial_slope = np.hypot(slopes[:, 0], slopes[:, 1])
        sin_air = radial_slope / np.hypot(1.0, radial_slope)
        cos_plate = np.sqrt(1.0 - (sin_air / plate_lossy.ior) ** 2)
        path_len = plate_lossy.thickness_m / cos_plate
        expected_atten = np.exp(
            -(plate_lossy.absorption_m_inv + plate_lossy.scattering_m_inv) * path_len
        )
        assert np.all(trans_lossy < trans_lossless)
        assert np.allclose(trans_lossy / trans_lossless, expected_atten, atol=1e-14)


# ---------------------------------------------------------------------------
# U5.2: plate_optics.py (edge_emitters, edge_samples, EdgeLight.frame)
# ---------------------------------------------------------------------------


class TestPlateOptics:
    """Verify rectangular edge emitter frames, aperture validation, and quadrature samples."""

    def test_edge_light_frame_all_four_edges(self) -> None:
        """Each signed edge produces the expected center, inward normal, and right-handed tangent."""
        span = np.array([0.024, 0.020], dtype=float)
        thickness = 0.004
        expected = {
            "+x": (
                np.array([0.012, 0.0, -0.002]),
                np.array([-1.0, 0.0, 0.0]),
                np.array([0.0, -1.0, 0.0]),
            ),
            "-x": (
                np.array([-0.012, 0.0, -0.002]),
                np.array([1.0, 0.0, 0.0]),
                np.array([0.0, 1.0, 0.0]),
            ),
            "+y": (
                np.array([0.0, 0.010, -0.002]),
                np.array([0.0, -1.0, 0.0]),
                np.array([1.0, 0.0, 0.0]),
            ),
            "-y": (
                np.array([0.0, -0.010, -0.002]),
                np.array([0.0, 1.0, 0.0]),
                np.array([-1.0, 0.0, 0.0]),
            ),
        }
        for edge, (exp_c, exp_n, exp_t) in expected.items():
            light = EdgeLight(
                edge=edge, width_m=0.016, height_m=0.003, rgb=(1.0, 1.0, 1.0)
            )
            center, normal, tangent = light.frame(span, thickness)
            assert np.allclose(center, exp_c, atol=1e-15)
            assert np.allclose(normal, exp_n, atol=1e-15)
            assert np.allclose(tangent, exp_t, atol=1e-15)
            assert np.isclose(np.dot(normal, tangent), 0.0, atol=1e-15)
            assert np.allclose(np.cross([0.0, 0.0, 1.0], normal), tangent, atol=1e-15)

    def test_edge_light_aperture_bounds_validation(self) -> None:
        """Invalid edge identifiers, nonpositive sizes, and oversized apertures raise ValueError."""
        span = np.array([0.024, 0.020], dtype=float)
        thickness = 0.004

        with pytest.raises(ValueError, match="plate edge"):
            EdgeLight(edge="+z", width_m=0.01, height_m=0.002, rgb=(1.0, 1.0, 1.0))
        with pytest.raises(ValueError, match="plate edge"):
            EdgeLight(edge="+x", width_m=0.0, height_m=0.002, rgb=(1.0, 1.0, 1.0))
        with pytest.raises(ValueError, match="plate edge"):
            EdgeLight(edge="-y", width_m=0.01, height_m=-0.001, rgb=(1.0, 1.0, 1.0))

        too_wide = EdgeLight(
            edge="+x", width_m=0.021, height_m=0.003, rgb=(1.0, 1.0, 1.0)
        )
        with pytest.raises(ValueError, match="fit its plate edge"):
            too_wide.frame(span, thickness)

        too_tall = EdgeLight(
            edge="-y", width_m=0.020, height_m=0.005, rgb=(1.0, 1.0, 1.0)
        )
        with pytest.raises(ValueError, match="fit its plate edge"):
            too_tall.frame(span, thickness)

    def test_edge_emitters_positions_and_weights(self) -> None:
        """Emitter midpoint samples stay strictly inside each aperture with fixed total weight."""
        spec = get_sensor("gelsight_mini")
        span = np.asarray(spec.gel.size_m[:2], dtype=float)
        thickness = spec.plate.thickness_m

        for wh in ((2, 2), (5, 3)):
            cam = replace(
                camera_for("gelsight_mini", renderer="raster"), edge_samples_wh=wh
            )
            samples = list(edge_emitters(cam, span))
            per_led = wh[0] * wh[1]
            assert len(samples) == len(cam.edge_lights) * per_led

            for led_idx, led in enumerate(cam.edge_lights):
                chunk = samples[led_idx * per_led : (led_idx + 1) * per_led]
                center, inward, tangent = led.frame(span, thickness)
                weight_sum = 0.0
                for pos, axis, rgb, weight in chunk:
                    assert np.allclose(axis, inward, atol=1e-15)
                    assert rgb == led.rgb
                    rel = pos - center
                    # Sample lies on the edge plane and strictly within (-w/2, w/2) x (-h/2, h/2).
                    assert np.isclose(np.dot(rel, inward), 0.0, atol=1e-15)
                    assert abs(np.dot(rel, tangent)) < led.width_m / 2.0
                    assert abs(rel[2]) < led.height_m / 2.0
                    weight_sum += weight
                # Integrated aperture weight is normalized to 1e-4 independent of grid density.
                assert np.isclose(weight_sum, 1e-4, rtol=1e-12, atol=1e-15)

    def test_edge_samples_refracted_rays_and_quadrature_stability(self) -> None:
        """edge_samples yields refracted unit light vectors and stable integrated irradiance."""
        spec = get_sensor("gelsight_mini")
        span = np.asarray(spec.gel.size_m[:2], dtype=float)
        points = np.array(
            [
                [0.0, 0.0, 0.0045],
                [0.004, -0.003, 0.0045],
                [-0.005, 0.004, 0.0040],
            ],
            dtype=float,
        )

        totals = []
        for wh in ((4, 4), (8, 8)):
            cam = replace(
                camera_for("gelsight_mini", renderer="raster"), edge_samples_wh=wh
            )
            emitter_list = list(edge_emitters(cam, span))
            sample_list = list(edge_samples(cam, span, points))
            assert len(sample_list) == len(emitter_list)

            irradiance = np.zeros(len(points), dtype=float)
            for (pos_e, _, rgb_e, _), (pos_s, rgb_s, light, intensity) in zip(
                emitter_list, sample_list, strict=True
            ):
                assert np.allclose(pos_s, pos_e, atol=1e-15)
                assert rgb_s == rgb_e
                assert light.shape == (len(points), 3)
                assert np.allclose(np.linalg.norm(light, axis=1), 1.0, atol=1e-12)
                assert np.all(light[:, 2] < 0.0)
                assert np.all(np.isfinite(intensity))
                assert np.all(intensity > 0.0)
                irradiance += intensity
            totals.append(irradiance)

        # Midpoint quadrature at (4, 4) and (8, 8) should agree closely.
        assert np.allclose(totals[0], totals[1], rtol=0.02)


# ---------------------------------------------------------------------------
# U5.3: shadow.py (boundary_topology, visible_from_led)
# ---------------------------------------------------------------------------


def _make_grid_surface(
    xs: np.ndarray, ys: np.ndarray, z_grid: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build a triangulated open surface mesh from 1D coordinates and a (ny, nx) height grid."""
    xx, yy = np.meshgrid(xs, ys)
    verts = np.column_stack((xx.ravel(), yy.ravel(), z_grid.ravel()))
    ny, nx = z_grid.shape
    idx = np.arange(ny * nx).reshape(ny, nx)
    a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
    c, d = idx[1:, :-1].ravel(), idx[1:, 1:].ravel()
    tris = np.concatenate((np.column_stack((a, b, d)), np.column_stack((a, d, c))))
    return verts, tris.astype(np.int32)


class TestShadow:
    """Verify boundary topology extraction and direct LED ray occlusion."""

    def test_boundary_topology_manifold_and_invalid_meshes(self) -> None:
        """Manifold single-loop surface returns valid topology; non-manifold mesh returns None."""
        spec = get_sensor("gelsight_mini")
        mesh = make_gel_mesh(spec.gel)
        verts = np.asarray(mesh.vertices, dtype=float)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        _, tris = np.unique(faces[contact_face_mask(verts, faces)], return_inverse=True)
        tris = tris.reshape(-1, 3)

        topo = boundary_topology(tris)
        assert topo is not None
        boundary, following, pairs = topo
        n = spec.gel.surface_grid
        assert len(boundary) == 4 * (n - 1)
        assert len(following) == len(boundary)
        assert pairs.shape[0] == 4

        # Add a third triangle sharing an interior edge -> non-manifold -> returns None.
        bad_tris = np.vstack((tris, [[0, 1, 2], [0, 1, 3], [0, 1, 4]]))
        assert boundary_topology(bad_tris) is None

    def test_flat_and_gentle_unoccluded_surfaces_fully_visible(self) -> None:
        """All points on flat or smoothly curved unoccluded meshes are visible from below."""
        xs = np.linspace(-0.01, 0.01, 15)
        ys = np.linspace(-0.01, 0.01, 15)
        z_flat = np.full((len(ys), len(xs)), 0.004)
        verts, tris = _make_grid_surface(xs, ys, z_flat)
        led = np.array([-0.008, 0.002, -0.004])

        vis_flat = visible_from_led(verts, tris, verts, led)
        assert vis_flat.dtype == np.bool_
        assert np.all(vis_flat)

        # Gentle dome (non-constant Z, no overhang fold) uses the simple-boundary fast path.
        xx, yy = np.meshgrid(xs, ys)
        z_dome = 0.004 - 0.0002 * ((xx / 0.01) ** 2 + (yy / 0.01) ** 2)
        verts_d, tris_d = _make_grid_surface(xs, ys, z_dome)
        topo = boundary_topology(tris_d)
        assert topo is not None
        assert np.all(visible_from_led(verts_d, tris_d, verts_d, led, topology=topo))

    def test_deep_indentation_step_occludes_far_side_from_off_axis_led(self) -> None:
        """A steep downward indentation ridge shadows points behind it while lit side stays visible."""
        xs = np.linspace(-0.010, 0.010, 41)
        ys = np.linspace(-0.008, 0.008, 9)
        xx, _ = np.meshgrid(xs, ys)
        # Sharp downward indentation hanging down to z=0.0005 around x=0.
        z_ridge = 0.004 - 0.0035 * np.exp(-((xx / 0.0012) ** 2))
        verts, tris = _make_grid_surface(xs, ys, z_ridge)
        led = np.array([-0.012, 0.0, -0.002])

        # Query face centroids along the y=0 midline.
        centroids = verts[tris].mean(axis=1)
        midline = np.abs(centroids[:, 1]) < 0.0015
        query = centroids[midline]

        topo = boundary_topology(tris)
        vis_cached = visible_from_led(verts, tris, query, led, topology=topo)
        vis_fresh = visible_from_led(verts, tris, query, led, topology=None)
        assert np.array_equal(vis_cached, vis_fresh)

        # Points on the LED-facing side (x < -0.004) are directly lit.
        lit_side = query[:, 0] < -0.004
        assert np.any(lit_side)
        assert np.all(vis_cached[lit_side])

        # Points immediately behind the deep indentation (0.001 < x < 0.004) are shadowed.
        shadow_zone = (query[:, 0] > 0.001) & (query[:, 0] < 0.004)
        assert np.any(shadow_zone)
        assert np.all(~vis_cached[shadow_zone])

    def test_led_above_surface_raises_value_error(self) -> None:
        """An LED at or above the lowest mesh vertex raises ValueError."""
        xs = np.linspace(-0.005, 0.005, 5)
        ys = np.linspace(-0.005, 0.005, 5)
        verts, tris = _make_grid_surface(xs, ys, np.full((5, 5), 0.002))
        with pytest.raises(ValueError, match="below the complete contact surface"):
            visible_from_led(verts, tris, verts[:3], np.array([0.0, 0.0, 0.002]))


# ---------------------------------------------------------------------------
# U5.4: raster.py, imager.py, speckle.py
# ---------------------------------------------------------------------------


class TestRasterImagerSpeckle:
    """Verify screen-space rasterization, lens distortion/readout, and speckle generation."""

    def test_rasterize_coverage_barycentrics_and_priority_occlusion(self) -> None:
        """rasterize recovers exact pixel-center barycentrics and resolves depth priority."""
        width, height = 16, 12
        # Triangle 0: covers a right triangle in the lower-left [1..11, 1..9].
        # Triangle 1: overlaps the central region with higher priority.
        # Triangle 2: degenerate collinear triangle (ignored).
        xy = np.array(
            [
                [1.0, 1.0],
                [11.0, 1.0],
                [1.0, 9.0],
                [3.0, 2.0],
                [9.0, 2.0],
                [6.0, 8.0],
                [0.0, 0.0],
                [2.0, 2.0],
                [4.0, 4.0],
            ],
            dtype=float,
        )
        tris = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=np.int32)
        priority = np.array([1.0, 1.0, 1.0, 5.0, 5.0, 5.0, 100.0, 100.0, 100.0])

        ids, weights = rasterize(xy, tris, priority, width, height)
        assert ids.shape == (height, width)
        assert weights.shape == (height, width, 3)

        # Degenerate triangle never wins.
        assert not np.any(ids == 2)
        # Pixel center (5.5, 3.5) is inside both tri 0 and tri 1; tri 1 has higher priority.
        assert ids[3, 5] == 1
        # Pixel center (2.5, 2.5) is inside tri 0 only.
        assert ids[2, 2] == 0
        # Pixel center (14.5, 10.5) is outside all triangles.
        assert ids[10, 14] == -1

        # Verify barycentric weights reconstruct exact pixel centers on every covered pixel.
        covered = ids >= 0
        ys, xs = np.nonzero(covered)
        pixel_centers = np.column_stack((xs + 0.5, ys + 0.5))
        tri_corners = xy[tris[ids[covered]]]
        reconstructed = np.einsum("ni,nij->nj", weights[covered], tri_corners)
        assert np.allclose(weights[covered].sum(axis=1), 1.0, atol=1e-12)
        assert np.all(weights[covered] >= -1e-10)
        assert np.allclose(reconstructed, pixel_centers, atol=1e-12)

        # Sloping priority: triangle 0 beats triangle 1 on the left, loses on the right.
        sloping_xy = np.array(
            [
                [1.0, 1.0],
                [15.0, 1.0],
                [8.0, 11.0],
                [1.0, 1.0],
                [15.0, 1.0],
                [8.0, 11.0],
            ],
            dtype=float,
        )
        sloping_tris = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
        sloping_prio = np.array([10.0, 0.0, 5.0, 0.0, 10.0, 5.0])
        s_ids, _ = rasterize(sloping_xy, sloping_tris, sloping_prio, width, height)
        assert s_ids[3, 4] == 0
        assert s_ids[3, 11] == 1

    def test_imager_distort_inverse_grid_and_resample(self) -> None:
        """Zero distortion is identity; nonzero radial distortion is inverted by inverse_grid."""
        h, w = 24, 32
        focal = 40.0
        px, py = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
        slopes = np.stack((px - w / 2.0, py - h / 2.0), axis=-1) / focal

        # Zero distortion is exact identity; inverse_grid matches pixel indices within bisection tolerance.
        assert np.array_equal(distort(slopes, 0.0, 0.0), slopes)
        grid_id = inverse_grid(slopes, focal, 0.0, 0.0)
        exact_grid = np.indices((h, w), dtype=np.float64)
        assert grid_id.shape == (2, h, w)
        assert np.allclose(grid_id, exact_grid, atol=1e-9)

        img2d = (px + 2.0 * py).astype(np.float64)
        img3d = np.stack((img2d, img2d * 0.5, img2d * 0.25), axis=-1)
        assert np.allclose(resample(img2d, exact_grid, linear=True), img2d, atol=1e-12)
        assert np.allclose(resample(img3d, exact_grid, linear=False), img3d, atol=1e-12)
        assert np.allclose(
            resample(img2d, grid_id, linear=True)[1:-1, 1:-1],
            img2d[1:-1, 1:-1],
            atol=1e-8,
        )
        assert np.allclose(
            resample(img3d, grid_id, linear=False)[1:-1, 1:-1],
            img3d[1:-1, 1:-1],
            atol=1e-12,
        )

        # Out-of-bounds coordinates map to 0.0 (linear) and NaN (nearest).
        oob = np.full((2, 4, 4), -1.0)
        assert np.all(resample(img2d, oob, linear=True) == 0.0)
        assert np.all(np.isnan(resample(img2d, oob, linear=False)))

        # Nonzero barrel and pincushion distortion round-trip through inverse_grid.
        for k1, k2 in ((-0.15, 0.04), (0.12, 0.02)):
            grid = inverse_grid(slopes, focal, k1, k2)
            # Recover undistorted slopes from grid (y, x) coordinates.
            valid = (grid[0] >= 0.0) & (grid[1] >= 0.0)
            assert np.any(valid)
            ux = (grid[1] - (w - 1) / 2.0) / focal
            uy = (grid[0] - (h - 1) / 2.0) / focal
            undistorted = np.stack((ux, uy), axis=-1)
            redistorted = distort(undistorted, k1, k2)
            assert np.allclose(redistorted[valid], slopes[valid], atol=1e-6)

        # Folding distortion raises ValueError.
        with pytest.raises(ValueError, match="folds"):
            inverse_grid(slopes, focal, k1=-5.0, k2=0.0)

    def test_imager_readout_deterministic_noise_and_guards(self) -> None:
        """readout is deterministic per (seed, index), zeroes invalid pixels, and guards NaNs."""
        base_cam = camera_for("gelsight_mini", renderer="raster")
        noisy_cam = replace(
            base_cam,
            full_well_e=8000.0,
            read_noise_e=4.0,
            seed=123,
            white_balance=(1.1, 1.0, 0.9),
            gamma=2.2,
        )
        clean_cam = replace(noisy_cam, full_well_e=0.0, read_noise_e=0.0)

        signal = np.full((12, 16, 3), 0.35, dtype=np.float32)
        signal[0, 0] = -0.2  # Clamped to 0.
        valid = np.ones((12, 16), dtype=bool)
        valid[:2, :2] = False

        # Noise-free analytic check.
        clean = readout(signal, valid, clean_cam, index=0)
        expected = np.maximum(
            np.maximum(signal, 0.0)
            * np.asarray(clean_cam.white_balance, dtype=np.float32),
            0.0,
        ) ** (1.0 / clean_cam.gamma)
        expected[~valid] = 0.0
        assert np.allclose(clean, expected, atol=1e-6)

        # Deterministic noisy readout for same (seed, index); differs across frame indices.
        n0_a = readout(signal, valid, noisy_cam, index=0)
        n0_b = readout(signal, valid, noisy_cam, index=0)
        n1 = readout(signal, valid, noisy_cam, index=1)
        assert np.array_equal(n0_a, n0_b)
        assert not np.array_equal(n0_a, n1)
        assert np.all(n0_a[~valid] == 0.0)

        # Non-finite input raises ValueError.
        bad = signal.copy()
        bad[3, 3, 1] = np.nan
        with pytest.raises(ValueError, match="Non-finite"):
            readout(bad, valid, clean_cam, index=0)

    def test_speckle_texture_determinism_contrast_and_validation(self) -> None:
        """speckle_texture is deterministic per seed with expected uint8 RGB shape and contrast."""
        img_a = speckle_texture(seed=7, size=64, sigma_px=4.0, contrast=1.0)
        img_b = speckle_texture(seed=7, size=64, sigma_px=4.0, contrast=1.0)
        img_c = speckle_texture(seed=8, size=64, sigma_px=4.0, contrast=1.0)
        assert isinstance(img_a, Image.Image)
        assert img_a.mode == "RGB"

        arr_a = np.asarray(img_a)
        arr_b = np.asarray(img_b)
        arr_c = np.asarray(img_c)
        assert arr_a.shape == (64, 64, 3)
        assert arr_a.dtype == np.uint8
        assert np.array_equal(arr_a, arr_b)
        assert not np.array_equal(arr_a, arr_c)

        # Contrast scaling: 0 -> flat mean color [141, 125, 120]; higher contrast -> higher std.
        flat = np.asarray(speckle_texture(seed=7, size=64, sigma_px=4.0, contrast=0.0))
        high = np.asarray(speckle_texture(seed=7, size=64, sigma_px=4.0, contrast=1.5))
        assert np.all(flat == np.array([141, 125, 120], dtype=np.uint8))
        assert high.std() > arr_a.std() > 0.0

        with pytest.raises(ValueError):
            speckle_texture(size=1)
        with pytest.raises(ValueError):
            speckle_texture(size=32, sigma_px=10.0)
        with pytest.raises(ValueError):
            speckle_texture(size=32, contrast=-0.1)
