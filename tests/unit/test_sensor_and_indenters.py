"""Pure unit tests for sensor presets, gel/housing geometry, markers, and indenters."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gentac.rendering.camera import CameraSpec
from gentac.sensors import (
    MINI_GEL,
    MINI_HOUSING,
    MINI_MARKERS,
    SENSORS,
    ContactPatch,
    GelSightMiniSensor,
    GelSpec,
    GF225Sensor,
    HousingSpec,
    LabWhiteSensor,
    MarkerGrid,
    PlateSpec,
    SensorRegistry,
    TactileSensor,
    XenseN1Sensor,
    XensePhotonSensor,
    camera_for,
    contact_face_mask,
    get_sensor,
    get_sensor_model,
    make_gel_mesh,
    make_tapered_housing,
    presets,
)
from gentac.stage.indenter import PRIMITIVES, TOOLS, UNIVTAC, lower_samples, tool_mesh

ALL_SENSORS = ("gelsight_mini", "gf225", "xense_n1", "xense_photon", "lab_white")
PLATE_SENSORS = ("gelsight_mini", "gf225", "xense_photon", "lab_white")
MESH_INDENTERS = tuple(shape for shape in TOOLS if shape not in PRIMITIVES)


# ---------------------------------------------------------------------------
# U1.1: Preset loading and CWD-independent raster optics loading
# ---------------------------------------------------------------------------


def test_sensor_catalog_contains_expected_presets() -> None:
    """All five supported sensors are registered and unknown names fail cleanly."""
    assert set(SENSORS) == set(ALL_SENSORS)
    with pytest.raises(ValueError, match="Unknown sensor"):
        get_sensor("nonexistent_sensor")


@pytest.mark.parametrize("sensor_name", ALL_SENSORS)
def test_sensor_and_raster_camera_load_from_arbitrary_cwd(
    sensor_name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """get_sensor, camera_for(..., 'raster'), and optics JSON load independent of CWD."""
    monkeypatch.chdir(tmp_path)

    spec = get_sensor(sensor_name)
    assert spec.name == sensor_name

    cam = camera_for(sensor_name, renderer="raster")
    assert isinstance(cam, CameraSpec)
    assert cam.profile == "raster"
    assert cam.width_px > 0 and cam.height_px > 0
    assert cam.plate == spec.plate

    # Reload the sensor's optics JSON from the package directory while CWD is tmp_path
    # to guard against CWD-relative asset resolution regressions (e.g. lab_white.png).
    optics_json = (
        Path(presets.__file__).resolve().parents[1] / "optics" / f"{sensor_name}.json"
    )
    assert get_sensor_model(sensor_name).optics_path == optics_json
    reloaded = CameraSpec.from_json(optics_json, plate=spec.plate)
    assert reloaded.profile == "raster"
    assert reloaded.plate == spec.plate
    if reloaded.texture_path is not None:
        assert reloaded.texture_path.is_absolute()
        assert reloaded.texture_path.is_file()


# ---------------------------------------------------------------------------
# U1.2: Dimensional and structural invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sensor_name", PLATE_SENSORS)
def test_plate_backed_sensor_invariants(sensor_name: str) -> None:
    """Plate-backed presets expose consistent PlateSpec, housing depth, and footprint."""
    spec = get_sensor(sensor_name)
    plate = spec.housing.plate

    assert isinstance(plate, PlateSpec)
    assert spec.plate is plate
    assert plate.thickness_m > 0
    assert plate.ior > 1.0
    assert spec.housing.plate_depth_m == pytest.approx(plate.thickness_m)
    assert spec.camera.plate == plate
    assert spec.camera.interface_z_m == pytest.approx(-plate.thickness_m)
    assert plate.size_m(spec.gel) == (*spec.gel.size_m[:2], plate.thickness_m)

    overhang_y = (
        spec.housing.overhang_m
        if spec.housing.overhang_y_m is None
        else spec.housing.overhang_y_m
    )
    housing_size = spec.housing.size_m(spec.gel)
    assert np.isfinite(housing_size).all()
    assert housing_size == pytest.approx(
        (
            spec.gel.size_m[0] + 2 * spec.housing.overhang_m,
            spec.gel.size_m[1] + 2 * overhang_y,
            spec.housing.thickness_m,
        )
    )
    assert housing_size[0] >= spec.gel.size_m[0]
    assert housing_size[1] >= spec.gel.size_m[1]
    assert housing_size[2] > 0


def test_xense_n1_has_no_plate_and_positive_crown() -> None:
    """Curved xense_n1 preset has no support plate and a positive crown below peak."""
    spec = get_sensor("xense_n1")
    assert spec.plate is None
    assert spec.housing.plate is None
    assert spec.housing.plate_depth_m == 0.0
    assert 0.0 < spec.gel.crown_m < spec.gel.size_m[2]

    housing_size = spec.housing.size_m(spec.gel)
    assert np.isfinite(housing_size).all()
    assert housing_size[0] >= spec.gel.size_m[0]
    assert housing_size[1] >= spec.gel.size_m[1]
    assert housing_size[2] > 0


@pytest.mark.parametrize("sensor_name", PLATE_SENSORS)
def test_flat_gel_height_is_constant(sensor_name: str) -> None:
    """Flat sensor presets return constant gel thickness across the Y span."""
    gel = get_sensor(sensor_name).gel
    assert gel.crown_m == 0.0
    half_y = gel.size_m[1] / 2
    ys = np.linspace(-half_y, half_y, 25)
    heights = gel.height_at(ys)
    assert np.allclose(heights, gel.size_m[2])


def test_xense_n1_gel_height_is_symmetric_parabolic_crown() -> None:
    """Curved xense_n1 height peaks at y=0, is even in y, and drops by crown_m at ends."""
    gel = get_sensor("xense_n1").gel
    half_y = gel.size_m[1] / 2
    peak = gel.size_m[2]

    ys_pos = np.linspace(0.0, half_y, 33)
    h_pos = gel.height_at(ys_pos)
    h_neg = gel.height_at(-ys_pos)

    assert gel.height_at(0.0) == pytest.approx(peak)
    assert np.allclose(h_pos, h_neg, atol=1e-12)
    assert gel.height_at(half_y) == pytest.approx(peak - gel.crown_m)
    assert gel.height_at(-half_y) == pytest.approx(peak - gel.crown_m)
    assert gel.height_at(half_y) < gel.height_at(0.0)
    # Strictly decreasing with |y| along the parabolic dome.
    assert np.all(np.diff(h_pos) < 0.0)


# ---------------------------------------------------------------------------
# U1.3: Gel mesh generation, ContactPatch refinement, and tapered housing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sensor_name", ("gelsight_mini", "xense_n1"))
def test_make_gel_mesh_geometry_and_volume(sensor_name: str) -> None:
    """make_gel_mesh produces a watertight solid matching footprint, height, and volume."""
    gel = get_sensor(sensor_name).gel
    mesh = make_gel_mesh(gel)

    assert mesh.is_watertight
    assert mesh.is_volume
    assert mesh.volume > 0.0
    assert np.isclose(mesh.volume, gel.volume_m3, rtol=1e-6)
    assert np.isfinite(mesh.bounds).all()

    width, length, peak = gel.size_m
    np.testing.assert_allclose(
        mesh.bounds[0], [-width / 2, -length / 2, 0.0], atol=1e-12
    )
    np.testing.assert_allclose(
        mesh.bounds[1], [width / 2, length / 2, peak], atol=1e-12
    )

    if gel.crown_m > 0:
        verts = np.asarray(mesh.vertices)
        top_mask = contact_face_mask(verts, np.asarray(mesh.faces))
        top_verts = verts[np.unique(np.asarray(mesh.faces)[top_mask])]
        assert top_verts[:, 2].min() == pytest.approx(peak - gel.crown_m, abs=1e-12)


@pytest.mark.parametrize("sensor_name", ("gelsight_mini", "xense_n1"))
def test_contact_patch_local_and_full_surface_refinement(sensor_name: str) -> None:
    """Local and full-surface ContactPatch refinement increases density while staying closed."""
    gel = get_sensor(sensor_name).gel
    base = make_gel_mesh(gel)

    local_l1 = make_gel_mesh(
        gel, ContactPatch((-0.004, -0.004), (0.004, 0.004), levels=1)
    )
    local_l2 = make_gel_mesh(
        gel, ContactPatch((-0.004, -0.004), (0.004, 0.004), levels=2)
    )

    assert len(base.vertices) < len(local_l1.vertices) < len(local_l2.vertices)
    assert len(base.faces) < len(local_l1.faces) < len(local_l2.faces)
    for refined in (local_l1, local_l2):
        assert refined.is_watertight
        assert refined.is_volume
        assert np.isclose(refined.volume, base.volume, rtol=1e-6)

    full_l1 = make_gel_mesh(gel, ContactPatch.full_surface(gel, levels=1))
    assert full_l1.is_watertight
    assert full_l1.is_volume
    assert np.isclose(full_l1.volume, base.volume, rtol=1e-6)
    assert len(full_l1.vertices) > len(local_l1.vertices)
    assert len(full_l1.faces) > len(local_l1.faces)

    base_top = contact_face_mask(
        np.asarray(base.vertices), np.asarray(base.faces)
    ).sum()
    full_top = contact_face_mask(
        np.asarray(full_l1.vertices), np.asarray(full_l1.faces)
    ).sum()
    assert full_top == 4 * base_top


def test_make_tapered_housing_photon_and_default_profile() -> None:
    """make_tapered_housing builds a watertight solid for Photon's 5-section profile."""
    photon = get_sensor("xense_photon")
    assert photon.housing.tapered
    assert len(photon.housing.sections) == 5

    photon_size = photon.housing.size_m(photon.gel)
    mesh = make_tapered_housing(photon_size, photon.housing.sections)
    assert mesh.is_watertight
    assert mesh.is_volume
    assert mesh.volume > 0.0
    assert np.isfinite(mesh.bounds).all()
    half = np.asarray(photon_size) / 2
    np.testing.assert_allclose(mesh.bounds[0], -half, atol=1e-12)
    np.testing.assert_allclose(mesh.bounds[1], half, atol=1e-12)

    # Also check default tapered profile used by xense_n1 (empty sections tuple).
    n1 = get_sensor("xense_n1")
    n1_size = n1.housing.size_m(n1.gel)
    n1_mesh = make_tapered_housing(n1_size, n1.housing.sections)
    assert n1_mesh.is_watertight
    assert n1_mesh.is_volume
    assert n1_mesh.volume > 0.0


# ---------------------------------------------------------------------------
# U1.4: MarkerGrid positions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sensor_name", ALL_SENSORS)
def test_marker_grid_positions_bounds_and_surface(sensor_name: str) -> None:
    """MarkerGrid.positions stays inside margin bounds and sits on gel.height_at(y)."""
    spec = get_sensor(sensor_name)
    grid = spec.markers
    gel = spec.gel
    positions = grid.positions(gel)

    assert positions.shape == (grid.rows * grid.columns, 3)
    assert np.isfinite(positions).all()

    width, length, _ = gel.size_m
    x_bound = width / 2 - grid.margin_m
    y_bound = length / 2 - grid.margin_m
    assert positions[:, 0].min() == pytest.approx(-x_bound, abs=1e-12)
    assert positions[:, 0].max() == pytest.approx(x_bound, abs=1e-12)
    assert positions[:, 1].min() == pytest.approx(-y_bound, abs=1e-12)
    assert positions[:, 1].max() == pytest.approx(y_bound, abs=1e-12)

    expected_z = gel.height_at(positions[:, 1])
    np.testing.assert_allclose(positions[:, 2], expected_z, atol=1e-12)

    # Row-major ordering: first row shares y and increases strictly in x.
    first_row = positions[: grid.columns]
    np.testing.assert_allclose(first_row[:, 1], first_row[0, 1], atol=1e-12)
    assert np.all(np.diff(first_row[:, 0]) > 0.0)


# ---------------------------------------------------------------------------
# U1.5: Indenter catalog, tool_mesh, and lower_samples
# ---------------------------------------------------------------------------


def test_indenter_catalog_consistency() -> None:
    """TOOLS covers all PRIMITIVES and all 14 UNIVTAC shapes with non-empty labels."""
    assert len(UNIVTAC) == 14
    assert set(PRIMITIVES) | set(UNIVTAC) == set(TOOLS)
    assert all(isinstance(label, str) and label for label in TOOLS.values())


@pytest.mark.parametrize("shape", MESH_INDENTERS)
def test_mesh_indenter_geometry_and_lower_samples(shape: str) -> None:
    """Every procedural mesh indenter is watertight, non-degenerate, and sampled at bottom."""
    radius = 0.004
    mesh = tool_mesh(shape, radius=radius)

    assert mesh.is_watertight
    assert mesh.is_volume
    assert mesh.volume > 0.0
    assert len(mesh.vertices) >= 4
    assert len(mesh.faces) >= 4
    assert np.isfinite(mesh.vertices).all()
    assert np.isfinite(mesh.bounds).all()
    assert np.all(mesh.area_faces > 0.0)
    assert mesh.bounds[0, 2] == pytest.approx(-radius, abs=1e-12)

    samples = lower_samples(shape, radius=radius)
    assert samples.ndim == 2 and samples.shape[1] == 3
    assert len(samples) > 0
    assert np.isfinite(samples).all()
    assert samples[:, 2].min() == pytest.approx(-radius, abs=1e-9)
    assert np.all(samples >= mesh.bounds[0] - 1e-9)
    assert np.all(samples <= mesh.bounds[1] + 1e-9)

    down_faces = mesh.triangles[mesh.face_normals[:, 2] < -1e-8]
    assert len(down_faces) > 0
    assert samples[:, 2].max() <= down_faces[:, :, 2].max() + 1e-9


@pytest.mark.parametrize("shape", PRIMITIVES)
def test_primitive_indenters_are_not_mesh_indenters(shape: str) -> None:
    """Native primitive shapes (sphere, box, cylinder) are rejected by tool_mesh."""
    with pytest.raises(ValueError, match="Unknown mesh indenter"):
        tool_mesh(shape, radius=0.004)


# ---------------------------------------------------------------------------
# U1.6: TactileSensor OOP hierarchy and SensorRegistry
# ---------------------------------------------------------------------------

EXPECTED_SENSOR_CLASSES: dict[str, type[TactileSensor]] = {
    "gelsight_mini": GelSightMiniSensor,
    "gf225": GF225Sensor,
    "xense_n1": XenseN1Sensor,
    "xense_photon": XensePhotonSensor,
    "lab_white": LabWhiteSensor,
}


@pytest.mark.parametrize(
    ("sensor_name", "expected_cls"), EXPECTED_SENSOR_CLASSES.items()
)
def test_tactile_sensor_models_and_registry(
    sensor_name: str,
    expected_cls: type[TactileSensor],
) -> None:
    """get_sensor_model returns the expected TactileSensor subclass matching get_sensor."""
    model = get_sensor_model(sensor_name)
    assert isinstance(model, TactileSensor)
    assert isinstance(model, expected_cls)
    assert model.name == sensor_name
    assert model.optics_path.is_file()

    spec = get_sensor(sensor_name)
    assert model.to_spec() == spec
    assert model.gel == spec.gel
    assert model.housing == spec.housing
    assert model.markers == spec.markers
    assert model.plate == spec.plate
    assert model.build_camera("raster") == camera_for(model, "raster")
    assert camera_for(model, "raster") == camera_for(sensor_name, "raster")


def test_sensor_registry_custom_subclass_and_validation() -> None:
    """SensorRegistry registers custom TactileSensor subclasses and rejects duplicates."""
    registry = SensorRegistry()

    class CustomTestSensor(TactileSensor):
        name = "custom_test"
        optics_file = "gelsight_mini.json"

        def build_gel(self) -> GelSpec:
            return MINI_GEL

        def build_housing(self) -> HousingSpec:
            return MINI_HOUSING

        def build_markers(self) -> MarkerGrid:
            return MINI_MARKERS

    registry.register(CustomTestSensor)
    assert "custom_test" in registry
    assert len(registry) == 1
    assert registry.names() == ("custom_test",)
    assert isinstance(registry.get_model("custom_test"), CustomTestSensor)
    assert registry.get_spec("custom_test").name == "custom_test"

    class DuplicateSensor(CustomTestSensor):
        pass

    with pytest.raises(ValueError, match="already registered"):
        registry.register(DuplicateSensor)

    with pytest.raises(ValueError, match="Unknown sensor"):
        get_sensor_model("nonexistent_sensor")
