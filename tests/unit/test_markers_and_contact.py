"""Pure unit tests for contact face extraction, marker binding, and contact loads."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gentac.sensors.geometry import make_gel_mesh
from gentac.sensors.markers import bind_markers, bind_surface_markers, contact_face_mask
from gentac.sensors.presets import get_sensor
from gentac.sensors.readings import (
    contact_metadata,
    contact_readings,
    contact_series,
    surface_force_map,
)
from gentac.sensors.spec import GelSpec


def _tetrahedralize_gel(
    gel: GelSpec,
    *,
    nx: int = 7,
    ny: int = 9,
    nz: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a conforming Freudenthal 6-tet-per-hex tetrahedral mesh for a GelSpec."""
    width, length, _ = gel.size_m
    xs = np.linspace(-width / 2, width / 2, nx)
    ys = np.linspace(-length / 2, length / 2, ny)
    zs = np.linspace(0.0, 1.0, nz)

    xx, yy, zz = np.meshgrid(xs, ys, zs, indexing="ij")
    top_z = gel.height_at(yy)
    vertices = np.column_stack((xx.ravel(), yy.ravel(), (zz * top_z).ravel()))

    def vid(i: int, j: int, k: int) -> int:
        return (i * ny + j) * nz + k

    # Six Freudenthal simplices per hexahedron share identical face diagonals across
    # adjacent cells, so every interior triangle is shared by exactly two tetrahedra.
    tets: list[tuple[int, int, int, int]] = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                c000 = vid(i, j, k)
                c100 = vid(i + 1, j, k)
                c010 = vid(i, j + 1, k)
                c110 = vid(i + 1, j + 1, k)
                c001 = vid(i, j, k + 1)
                c101 = vid(i + 1, j, k + 1)
                c011 = vid(i, j + 1, k + 1)
                c111 = vid(i + 1, j + 1, k + 1)
                tets.extend(
                    (
                        (c000, c100, c110, c111),
                        (c000, c100, c101, c111),
                        (c000, c010, c110, c111),
                        (c000, c010, c011, c111),
                        (c000, c001, c101, c111),
                        (c000, c001, c011, c111),
                    )
                )
    return vertices, np.asarray(tets, dtype=np.int64)


def _unit_face_normals(rest: np.ndarray, faces: np.ndarray) -> np.ndarray:
    tris = rest[faces]
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    return normals / np.linalg.norm(normals, axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# U2.1: contact_face_mask on flat and curved gels
# ---------------------------------------------------------------------------


def test_contact_face_mask_flat_gelsight_mini() -> None:
    """On a flat gel, contact_face_mask selects only top +Z faces."""
    gel = get_sensor("gelsight_mini").gel
    mesh = make_gel_mesh(gel)
    rest = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    mask = contact_face_mask(rest, faces)
    assert mask.dtype == bool
    assert mask.shape == (len(faces),)

    expected_top_count = 2 * (gel.surface_grid - 1) ** 2
    assert int(mask.sum()) == expected_top_count

    normals = _unit_face_normals(rest, faces)
    assert np.all(normals[mask, 2] > 0.999999)
    np.testing.assert_allclose(rest[faces[mask], 2], gel.size_m[2], atol=1e-12)

    # Bottom faces (z == 0) and vertical side walls must be excluded.
    excluded_z = rest[faces[~mask], 2]
    assert np.all(excluded_z.min(axis=1) == pytest.approx(0.0, abs=1e-12))
    assert np.all(normals[~mask, 2] <= 1e-6)


def test_contact_face_mask_curved_xense_n1_full_y_span() -> None:
    """On curved xense_n1, contact_face_mask selects the entire curved top surface."""
    gel = get_sensor("xense_n1").gel
    mesh = make_gel_mesh(gel)
    rest = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    mask = contact_face_mask(rest, faces)
    expected_top_count = 2 * (gel.surface_grid - 1) ** 2
    assert int(mask.sum()) == expected_top_count

    normals = _unit_face_normals(rest, faces)
    assert np.all(normals[mask, 2] > 0.0)

    top_verts = rest[np.unique(faces[mask])]
    half_y = gel.size_m[1] / 2
    peak = gel.size_m[2]
    # Covers full Y span and drops down to peak - crown_m (not truncated to apex).
    assert top_verts[:, 1].min() == pytest.approx(-half_y, abs=1e-12)
    assert top_verts[:, 1].max() == pytest.approx(half_y, abs=1e-12)
    assert top_verts[:, 2].max() == pytest.approx(peak, abs=1e-12)
    assert top_verts[:, 2].min() == pytest.approx(peak - gel.crown_m, abs=1e-12)
    np.testing.assert_allclose(
        top_verts[:, 2], gel.height_at(top_verts[:, 1]), atol=1e-12
    )

    # Bottom (z == 0) and vertical walls are excluded.
    excluded_z = rest[faces[~mask], 2]
    assert np.all(excluded_z.min(axis=1) == pytest.approx(0.0, abs=1e-12))
    assert np.all(normals[~mask, 2] <= 1e-6)


# ---------------------------------------------------------------------------
# U2.2: bind_markers and bind_surface_markers + rigid transform equivariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sensor_name", ("gelsight_mini", "xense_n1"))
def test_bind_surface_markers_weights_and_rigid_equivariance(sensor_name: str) -> None:
    """bind_surface_markers produces valid barycentric weights invariant under SE(3)."""
    spec = get_sensor(sensor_name)
    mesh = make_gel_mesh(spec.gel)
    rest = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    marker_xyz = spec.markers.positions(spec.gel)

    marker_faces, weights = bind_surface_markers(rest, faces, marker_xyz)
    assert marker_faces.shape == (len(marker_xyz), 3)
    assert weights.shape == (len(marker_xyz), 3)
    assert np.all(weights >= -1e-9)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-12)

    reconstructed_rest = np.einsum("kvi,kv->ki", rest[marker_faces], weights)
    np.testing.assert_allclose(reconstructed_rest, marker_xyz, atol=1e-12)

    # Apply an arbitrary 3D rigid rotation + translation; order/IDs stay invariant.
    rot = Rotation.from_euler("xyz", [27.0, -41.0, 63.0], degrees=True).as_matrix()
    translation = np.array([0.12, -0.05, 0.08], dtype=np.float64)
    deformed = rest @ rot.T + translation

    reconstructed_deformed = np.einsum("kvi,kv->ki", deformed[marker_faces], weights)
    expected_deformed = marker_xyz @ rot.T + translation
    np.testing.assert_allclose(reconstructed_deformed, expected_deformed, atol=1e-12)


@pytest.mark.parametrize("sensor_name", ("gelsight_mini", "xense_n1"))
def test_bind_markers_from_tetrahedra_and_rigid_equivariance(sensor_name: str) -> None:
    """bind_markers extracts outward boundary triangles and binds markers on tet meshes."""
    spec = get_sensor(sensor_name)
    # Match grid strips in Y so curved height_at(y) is represented exactly on top faces.
    rest, tets = _tetrahedralize_gel(spec.gel, nx=5, ny=spec.gel.surface_grid, nz=2)
    marker_xyz = spec.markers.positions(spec.gel)

    surface, marker_faces, weights = bind_markers(rest, tets, marker_xyz)
    assert surface.ndim == 2 and surface.shape[1] == 3
    assert len(surface) > 0

    # Verify extracted surface has outward winding (signed volume > 0).
    tris = rest[surface]
    signed_volume = float(
        np.einsum("ij,ij->", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])) / 6.0
    )
    assert signed_volume > 0.0

    assert marker_faces.shape == (len(marker_xyz), 3)
    assert weights.shape == (len(marker_xyz), 3)
    assert np.all(weights >= -1e-9)
    np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-12)

    reconstructed_rest = np.einsum("kvi,kv->ki", rest[marker_faces], weights)
    np.testing.assert_allclose(reconstructed_rest, marker_xyz, atol=1e-12)

    rot = Rotation.from_euler("zyx", [-115.0, 34.0, 19.0], degrees=True).as_matrix()
    translation = np.array([-0.04, 0.21, -0.07], dtype=np.float64)
    deformed = rest @ rot.T + translation

    reconstructed_deformed = np.einsum("kvi,kv->ki", deformed[marker_faces], weights)
    expected_deformed = marker_xyz @ rot.T + translation
    np.testing.assert_allclose(reconstructed_deformed, expected_deformed, atol=1e-12)


def test_bind_surface_markers_empty_and_invalid_inputs() -> None:
    """Empty marker arrays return empty bindings; off-surface/outside markers raise."""
    spec = get_sensor("gelsight_mini")
    mesh = make_gel_mesh(spec.gel)
    rest = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)

    empty_faces, empty_weights = bind_surface_markers(rest, faces, np.empty((0, 3)))
    assert empty_faces.shape == (0, 3)
    assert empty_weights.shape == (0, 3)

    outside = np.array([[spec.gel.size_m[0], 0.0, spec.gel.size_m[2]]])
    with pytest.raises(ValueError, match="outside"):
        bind_surface_markers(rest, faces, outside)

    off_surface = np.array([[0.0, 0.0, spec.gel.size_m[2] * 0.5]])
    with pytest.raises(ValueError, match="rest contact surface"):
        bind_surface_markers(rest, faces, off_surface)


# ---------------------------------------------------------------------------
# U2.3: contact_readings, contact_metadata, contact_series, surface_force_map
# ---------------------------------------------------------------------------


def test_contact_readings_force_conservation_wrench_and_binning() -> None:
    """contact_readings conserves total force, computes exact 6D wrench, and clamps edges."""
    size_m = (0.020, 0.016, 0.004)
    resolution = (4, 2)  # width=4 (+X), height=2 (+Y)
    reference_m = (0.002, -0.003, -0.004)

    # Points 0 & 1 fall in the same interior cell (row=0, col=1).
    # Point 2 lies in the upper-right interior cell (row=1, col=3).
    # Point 3 lies outside the XY footprint and must clamp to edge cell (row=0, col=0).
    points_m = np.array(
        [
            [-0.0025, -0.004, 0.004],
            [-0.0020, -0.003, 0.004],
            [0.0075, 0.004, 0.0038],
            [-0.0150, -0.012, 0.0035],
        ],
        dtype=np.float64,
    )
    forces_n = np.array(
        [
            [0.10, -0.05, -0.80],
            [0.05, 0.02, -0.40],
            [-0.20, 0.15, -1.20],
            [0.03, -0.01, -0.25],
        ],
        dtype=np.float64,
    )

    out = contact_readings(points_m, forces_n, size_m, resolution, reference_m)
    force_map = out["contact_force_map_n"]
    wrench = out["contact_wrench"]

    assert force_map.shape == (resolution[1], resolution[0], 3)
    assert wrench.shape == (6,)
    assert np.isfinite(force_map).all()
    assert np.isfinite(wrench).all()

    expected_force = forces_n.sum(axis=0)
    expected_moment = np.cross(points_m - np.asarray(reference_m), forces_n).sum(axis=0)

    np.testing.assert_allclose(force_map.sum(axis=(0, 1)), expected_force, atol=1e-12)
    np.testing.assert_allclose(wrench[:3], expected_force, atol=1e-12)
    np.testing.assert_allclose(wrench[3:], expected_moment, atol=1e-12)

    # Verify cell binning and edge clamping.
    np.testing.assert_allclose(force_map[0, 1], forces_n[0] + forces_n[1], atol=1e-12)
    np.testing.assert_allclose(force_map[1, 3], forces_n[2], atol=1e-12)
    np.testing.assert_allclose(force_map[0, 0], forces_n[3], atol=1e-12)


def test_contact_readings_empty_contacts() -> None:
    """Zero contact points yield exact zero force map and zero wrench without NaNs."""
    out = contact_readings(
        np.empty((0, 3)),
        np.empty((0, 3)),
        size_m=(0.025, 0.020, 0.004),
        resolution=(6, 5),
        reference_m=(0.0, 0.0, -0.004),
    )
    force_map = out["contact_force_map_n"]
    wrench = out["contact_wrench"]

    assert force_map.shape == (5, 6, 3)
    assert wrench.shape == (6,)
    assert np.isfinite(force_map).all()
    assert np.isfinite(wrench).all()
    np.testing.assert_array_equal(force_map, np.zeros((5, 6, 3)))
    np.testing.assert_array_equal(wrench, np.zeros(6))


def test_contact_series_and_metadata_match_per_frame_readings() -> None:
    """contact_series partitions packed loads across empty and multi-contact frames."""
    size_m = (0.024, 0.024, 0.004)
    resolution = (5, 4)
    reference_m = (0.001, 0.002, -0.003)

    points_m = np.array(
        [
            [0.000, 0.000, 0.004],
            [0.004, -0.003, 0.004],
            [-0.005, 0.006, 0.0039],
            [0.002, 0.002, 0.0038],
        ],
        dtype=np.float64,
    )
    forces_n = np.array(
        [
            [0.30, 0.40, -1.50],
            [-0.10, 0.20, -0.50],
            [0.05, -0.05, -0.25],
            [-0.60, 0.80, -0.90],
        ],
        dtype=np.float64,
    )
    # 4 frames: empty, 3 points, empty, 1 point.
    offsets = np.array([0, 0, 3, 3, 4], dtype=np.int64)

    series = contact_series(
        points_m, forces_n, offsets, size_m, resolution, reference_m
    )
    maps = series["contact_force_map_n"]
    wrenches = series["contact_wrench"]
    assert maps.shape == (4, resolution[1], resolution[0], 3)
    assert wrenches.shape == (4, 6)

    for idx in range(len(offsets) - 1):
        i, j = int(offsets[idx]), int(offsets[idx + 1])
        expected = contact_readings(
            points_m[i:j], forces_n[i:j], size_m, resolution, reference_m
        )
        np.testing.assert_allclose(
            maps[idx], expected["contact_force_map_n"], atol=1e-12
        )
        np.testing.assert_allclose(
            wrenches[idx], expected["contact_wrench"], atol=1e-12
        )

    meta = contact_metadata(wrenches, resolution, reference_m)
    assert meta["resolution_wh"] == resolution
    assert meta["reference_m"] == reference_m
    assert meta["peak_compression_n"] == pytest.approx(2.25)
    assert meta["peak_tangential_n"] == pytest.approx(1.0)

    with pytest.raises(ValueError, match="offsets"):
        contact_series(
            points_m, forces_n, np.array([0, 3, 2, 4]), size_m, resolution, reference_m
        )


def test_surface_force_map_orthonormal_basis_and_norm_preservation_on_n1() -> None:
    """surface_force_map on curved N1 uses orthonormal bases and preserves force norms."""
    gel = get_sensor("xense_n1").gel
    rng = np.random.default_rng(7)
    force_map = rng.normal(size=(3, 11, 7, 3))

    out = surface_force_map(force_map, length_m=gel.size_m[1], crown_m=gel.crown_m)
    basis = out["contact_surface_basis"]
    surf_force = out["contact_surface_force_map_n"]

    assert basis.shape == (force_map.shape[1], 3, 3)
    assert surf_force.shape == force_map.shape

    # Every row basis is right-handed orthonormal: unit rows, mutually orthogonal, det == +1.
    eye = np.broadcast_to(np.eye(3), basis.shape)
    np.testing.assert_allclose(basis @ np.swapaxes(basis, -1, -2), eye, atol=1e-12)
    np.testing.assert_allclose(np.swapaxes(basis, -1, -2) @ basis, eye, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(basis, axis=-1), 1.0, atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(basis), 1.0, atol=1e-12)

    # Tangent along +X is fixed; normal points outward (+Z) and tilts away from y=0.
    np.testing.assert_allclose(
        basis[:, 0, :], np.tile([1.0, 0.0, 0.0], (11, 1)), atol=1e-12
    )
    assert np.all(basis[:, 2, 2] > 0.0)
    # Center row (y == 0) has zero slope, so basis equals identity; outer rows tilt.
    np.testing.assert_allclose(basis[5], np.eye(3), atol=1e-12)
    assert basis[0, 2, 1] < 0.0  # y < 0 -> outward normal tilts toward -Y
    assert basis[-1, 2, 1] > 0.0  # y > 0 -> outward normal tilts toward +Y

    # Reconstructing XYZ from surface tangent/normal components recovers original map.
    reconstructed = np.einsum("frwk,rkc->frwc", surf_force, basis)
    np.testing.assert_allclose(reconstructed, force_map, atol=1e-12)

    # Energy / Euclidean norm is preserved cell-by-cell.
    np.testing.assert_allclose(
        np.linalg.norm(surf_force, axis=-1),
        np.linalg.norm(force_map, axis=-1),
        atol=1e-12,
    )
