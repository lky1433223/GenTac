"""Unit tests for offline optical export, physics views, media export, and benchmark logic."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gentac.benchmark import SUITES, get_suite
from gentac.benchmark.core import env as bench_env
from gentac.benchmark.core.transforms import (
    Pose,
    construct_grasp_pose,
    get_align_matrix,
    get_place_pose,
    get_product_vector,
)
from gentac.benchmark.openvitac import (
    OPENVITAC_EMBODIMENTS,
    OPENVITAC_TASKS,
    TASK_CATEGORIES,
    EpisodeExporter,
    OpenViTacHdf5Exporter,
    OpenViTacSuite,
)
from gentac.benchmark.univtac import UniVTACSuite
from gentac.benchmark.univtac import assets as univtac_assets
from gentac.benchmark.univtac import tasks as bench_tasks
from gentac.io.recording import Recording, read_json, write_json
from gentac.rendering import export as optical_export
from gentac.robot import PandaParallelGripper, Robotiq2F85Gripper
from gentac.sensors.presets import get_sensor
from gentac.viz import media
from gentac.viz.physics_views import HEIGHT, WIDTH, PhysicsViews
from tests.unit.test_experiment_and_recording import _make_v2_grasp, _make_v2_press


def _write_tiny_optics(path: Path) -> Path:
    """Write a fast low-resolution physical raster override JSON."""
    path.write_text(
        json.dumps(
            {
                "width_px": 48,
                "height_px": 36,
                "edge_samples_wh": [2, 2],
                "blur_sigma_px": 0.1,
            }
        ),
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# U7.1: Offline optical export (optical_export.render)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_optical_export_render_press_and_grasp(tmp_path: Path) -> None:
    """optical_export.render creates tactile.npz, preview.png, tactile.mp4, and config.json."""
    optics_json = _write_tiny_optics(tmp_path / "tiny_mini.json")

    # 1. Single-sensor press archive
    press_dir = _make_v2_press(tmp_path / "press_run", level="standard")
    dest = optical_export.render(
        press_dir,
        renderer="raster",
        optics=optics_json,
        name="tiny_raster",
        fps=5,
    )
    assert dest == press_dir / "renders" / "tiny_raster"
    assert (dest / "tactile.npz").is_file()
    assert (dest / "preview.png").is_file()
    assert (dest / "tactile.mp4").is_file()
    assert (dest / "tactile.mp4").stat().st_size > 0
    assert (dest / "config.json").is_file()

    cfg = read_json(dest / "config.json")
    assert cfg["sensor"] == "gelsight_mini"
    assert cfg["renderer"] == "raster"
    assert "press" in cfg["cameras"]

    with np.load(dest / "tactile.npz", allow_pickle=False) as out:
        rgb = out["tactile_rgb"]
        assert rgb.shape == (3, 36, 48, 3)
        assert rgb.dtype == np.uint8
        assert np.any(rgb[1] != rgb[0])
        assert out["tactile_depth_m"].shape == (3, 36, 48)
        rec = Recording.load(press_dir, backend=False)
        np.testing.assert_array_equal(out["step"], rec.arrays["step"])
        np.testing.assert_allclose(out["time_s"], rec.arrays["time_s"])

    with Image.open(dest / "preview.png") as preview:
        assert preview.size == (48 * 3, 36)

    # 2. Dual-finger grasp archive writes left/ and right/ streams
    grasp_dir = _make_v2_grasp(tmp_path / "grasp_run", level="standard")
    grasp_dest = optical_export.render(
        grasp_dir,
        renderer="raster",
        optics=optics_json,
        name="tiny_grasp",
        fps=5,
    )
    grasp_cfg = read_json(grasp_dest / "config.json")
    assert set(grasp_cfg["cameras"].keys()) == {"left", "right"}
    for side in ("left", "right"):
        assert (grasp_dest / side / "tactile.npz").is_file()
        assert (grasp_dest / side / "preview.png").is_file()
        assert (grasp_dest / side / "tactile.mp4").is_file()


def test_optical_export_guards(tmp_path: Path) -> None:
    """optical_export.render rejects plate mismatch, bad fps, bad names, and source clobber."""
    optics_json = _write_tiny_optics(tmp_path / "tiny_mini.json")
    press_dir = _make_v2_press(tmp_path / "press_plate", level="standard")

    with pytest.raises(ValueError, match="positive video frame rate"):
        optical_export.render(press_dir, optics=optics_json, fps=0)

    with pytest.raises(ValueError, match="single directory name"):
        optical_export.render(press_dir, optics=optics_json, name="../escape")

    with pytest.raises(ValueError, match="cannot replace the source"):
        optical_export.render(press_dir, optics=optics_json, output=press_dir)

    # Plate thickness mismatch between recorded run.json and sensor optics preset
    report = read_json(press_dir / "run.json")
    report["plate"]["thickness_m"] = 0.009
    write_json(press_dir / "run.json", report)
    with pytest.raises(ValueError, match="support plate differs"):
        optical_export.render(press_dir, renderer="raster", optics=optics_json)

    # Recorded plate removed altogether also triggers mismatch guard
    report["plate"] = None
    write_json(press_dir / "run.json", report)
    with pytest.raises(ValueError, match="support plate differs"):
        optical_export.render(press_dir, renderer="raster", optics=optics_json)


# ---------------------------------------------------------------------------
# U7.2: PhysicsViews & media.export_views
# ---------------------------------------------------------------------------


def test_physics_views_and_export_stills_press(tmp_path: Path) -> None:
    """PhysicsViews and media.export_views render RGB frames for synthetic v2 press runs."""
    press_dir = _make_v2_press(tmp_path / "press_views", level="standard")
    rec = Recording.load(press_dir, backend=False)

    views = PhysicsViews(rec.report, rec.arrays, rec.fingers, view="surface")
    available = views.available()
    assert {
        "scene",
        "physics",
        "force",
        "wrench",
        "marker",
        "contact",
        "bond",
        "trajectory",
    } <= set(available)

    for kind in ("scene", "physics", "force", "wrench", "marker"):
        img = views.frame(kind, 1)
        assert isinstance(img, Image.Image)
        assert img.mode == "RGB"
        assert img.size == (WIDTH, HEIGHT)
        arr = np.asarray(img)
        assert arr.std() > 1.0  # non-empty rendered content

    # Error handling for invalid view, unavailable kind, and out-of-range frame index
    with pytest.raises(ValueError, match="Unknown view"):
        PhysicsViews(rec.report, rec.arrays, rec.fingers, view="invalid")
    with pytest.raises(IndexError, match="outside the archive"):
        views.frame("force", 99)

    # Single-frame still export (no ffmpeg needed)
    exported = media.export_views(
        press_dir,
        kinds=["scene", "physics", "force", "wrench", "marker"],
        view="surface",
        index=0,
    )
    assert len(exported) == 5
    for path in exported:
        assert path.is_file()
        assert path.suffix == ".png"
        with Image.open(path) as img:
            assert img.mode == "RGB"
            assert img.size == (WIDTH, HEIGHT)

    with pytest.raises(ValueError, match="Frame must be in"):
        media.export_views(press_dir, kinds=["force"], index=99)


def test_physics_views_and_export_stills_grasp(tmp_path: Path) -> None:
    """PhysicsViews renders dual-finger panels for synthetic v2 grasp recordings."""
    grasp_dir = _make_v2_grasp(tmp_path / "grasp_views", level="standard")
    rec = Recording.load(grasp_dir, backend=False)

    views = PhysicsViews(rec.report, rec.arrays, rec.fingers, view="surface")
    available = views.available()
    assert {"physics", "force", "wrench", "marker", "contact", "bond"} <= set(available)

    for kind in ("physics", "force", "wrench", "marker"):
        img = views.frame(kind, 1)
        assert isinstance(img, Image.Image)
        assert img.mode == "RGB"
        assert img.size == (1200, HEIGHT)
        assert np.asarray(img).std() > 1.0

    exported = media.export_views(
        grasp_dir,
        kinds=["force", "wrench", "marker"],
        view="surface",
        index=0,
    )
    assert len(exported) == 3
    for path in exported:
        assert path.is_file()
        with Image.open(path) as img:
            assert img.mode == "RGB"
            assert img.size == (1200, HEIGHT)


# ---------------------------------------------------------------------------
# U7.3: Benchmark pure logic (tasks, transforms, environment constants)
# ---------------------------------------------------------------------------


def test_benchmark_tasks_registry_and_seeded_sampling() -> None:
    """All 8 UniVTAC tasks sample deterministically per seed and vary across seeds."""
    expected_tasks = (
        "lift_can",
        "lift_bottle",
        "put_bottle_in_shelf",
        "grasp_classify",
        "insert_hole",
        "insert_tube",
        "insert_HDMI",
        "pull_out_key",
    )
    assert bench_tasks.TASKS == expected_tasks

    with pytest.raises(ValueError, match="Unknown benchmark task"):
        bench_tasks.sample("unknown_task", seed=0)

    for name in expected_tasks:
        t0_a = bench_tasks.sample(name, seed=0)
        t0_b = bench_tasks.sample(name, seed=0)
        assert t0_a.name == name
        assert list(t0_a.actors.keys()) == list(t0_b.actors.keys())
        assert len(t0_a.active_actors) >= 1
        assert t0_a.primary in t0_a.active_actors

        # Exact determinism for identical seed
        for actor_name, mat_a in t0_a.actors.items():
            mat_b = t0_b.actors[actor_name]
            assert mat_a.shape == (4, 4)
            np.testing.assert_allclose(mat_a, mat_b)
        np.testing.assert_allclose(t0_a.grasp, t0_b.grasp)
        assert t0_a.metadata == t0_b.metadata

        # Variation across distinct seeds (test up to 10 seeds so binary choices also differ)
        varied = False
        for seed in range(1, 11):
            other = bench_tasks.sample(name, seed=seed)
            if list(other.actors.keys()) != list(t0_a.actors.keys()):
                varied = True
                break
            if any(
                not np.allclose(other.actors[k], t0_a.actors[k]) for k in t0_a.actors
            ):
                varied = True
                break
        assert varied, f"Task {name} showed no seed variation across seeds 0..10"


def test_benchmark_transforms_pose_and_geometry_invariants() -> None:
    """Pose, align matrix, place pose, and grasp pose satisfy SE(3) invariants."""
    # Normalization and zero-quaternion fallback
    p_zero = Pose([1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(p_zero.q, [1.0, 0.0, 0.0, 0.0])

    # Matrix & list round-trips + orthogonality
    q_raw = np.array([0.8, -0.3, 0.4, 0.2])
    pose = Pose([0.1, -0.2, 0.3], q_raw)
    assert np.isclose(np.linalg.norm(pose.q), 1.0)
    np.testing.assert_allclose(pose.R @ pose.R.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(pose.R), 1.0)

    mat = pose.to_transformation_matrix()
    rebuilt = Pose.from_matrix(mat)
    np.testing.assert_allclose(rebuilt.to_transformation_matrix(), mat, atol=1e-12)

    from_3 = Pose.from_list([0.4, 0.5, 0.6])
    np.testing.assert_allclose(from_3.p, [0.4, 0.5, 0.6])
    np.testing.assert_allclose(from_3.q, [1.0, 0.0, 0.0, 0.0])

    from_7 = Pose.from_list(pose.tolist())
    assert from_7 == pose

    with pytest.raises(ValueError, match="length 3 or 7"):
        Pose.from_list([1.0, 2.0, 3.0, 4.0])

    # Inverse & rebase round-trip
    inv = pose.inv()
    np.testing.assert_allclose(
        pose.to_transformation_matrix() @ inv.to_transformation_matrix(),
        np.eye(4),
        atol=1e-12,
    )
    frame = Pose([0.5, -0.1, 0.2], [0.7071, 0.0, 0.7071, 0.0])
    roundtrip = pose.rebase(to_coord=frame).rebase(from_coord=frame)
    np.testing.assert_allclose(roundtrip.to_transformation_matrix(), mat, atol=1e-12)

    # add_bias in world vs local coordinates and clone safety
    p_orig = Pose([0.0, 0.0, 0.0], [np.cos(np.pi / 4), 0.0, 0.0, np.sin(np.pi / 4)])
    p_world = p_orig.add_bias([1.0, 0.0, 0.0], coord="world")
    p_local = p_orig.add_bias([1.0, 0.0, 0.0], coord="local")
    np.testing.assert_allclose(p_orig.p, [0.0, 0.0, 0.0])
    np.testing.assert_allclose(p_world.p, [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(p_local.p, [0.0, 1.0, 0.0], atol=1e-12)

    # Seeded create_noise determinism
    n1 = Pose.create_noise(
        [0.01, 0.02, 0.0], [0.0, 0.0, 0.1], rng=np.random.default_rng(7)
    )
    n2 = Pose.create_noise(
        [0.01, 0.02, 0.0], [0.0, 0.0, 0.1], rng=np.random.default_rng(7)
    )
    assert n1 == n2

    # get_align_matrix & get_product_vector
    v1 = np.array([1.0, 0.0, 0.0])
    v2 = np.array([0.0, 1.0, 1.0])
    align = get_align_matrix(v1, v2)
    np.testing.assert_allclose(align @ align.T, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(align @ v1, v2 / np.linalg.norm(v2), atol=1e-12)
    np.testing.assert_allclose(get_align_matrix(v1, v1), np.eye(3))
    np.testing.assert_allclose(get_align_matrix(v1, -v1), np.eye(3))
    np.testing.assert_allclose(get_product_vector([1, 0, 0], [0, 1, 0]), [0, 0, 1])

    # get_place_pose aligns position, Z axis, and (in align mode) X axis
    actor_p = Pose([0.1, 0.2, 0.3]).add_rotation([0.3, -0.4, 0.5])
    target_p = Pose([0.6, -0.1, 0.05]).add_rotation([0.0, 0.0, np.pi / 3])
    placed_free = get_place_pose(actor_p, target_p, constrain="free")
    np.testing.assert_allclose(placed_free.p, target_p.p, atol=1e-12)
    np.testing.assert_allclose(placed_free.R[:, 2], target_p.R[:, 2], atol=1e-12)

    placed_align = get_place_pose(actor_p, target_p, constrain="align")
    np.testing.assert_allclose(placed_align.p, target_p.p, atol=1e-12)
    np.testing.assert_allclose(placed_align.R[:, 2], target_p.R[:, 2], atol=1e-12)
    np.testing.assert_allclose(placed_align.R[:, 0], target_p.R[:, 0], atol=1e-12)

    # construct_grasp_pose builds right-handed frame with +Z = -grasp_from, +X = camera_up
    gp = construct_grasp_pose(
        [0.4, 0.1, 0.2], grasp_from=[0, 0, 1], camera_up=[1, 0, 0]
    )
    np.testing.assert_allclose(gp.p, [0.4, 0.1, 0.2])
    np.testing.assert_allclose(gp.R[:, 0], [1, 0, 0], atol=1e-12)
    np.testing.assert_allclose(gp.R[:, 2], [0, 0, -1], atol=1e-12)
    assert np.isclose(np.linalg.det(gp.R), 1.0)


def test_benchmark_environment_constants_and_finger_offset() -> None:
    """Guard key UniVTAC benchmark constants and finger offset helper without Genesis."""
    assert bench_env.GRIPPER_OFFSETS == {
        "gelsight_mini": 0.131,
        "gf225": 0.131,
        "xense_photon": 0.125,
        "rigid": 0.131,
    }
    assert set(bench_env.DEPTH_PROFILES.keys()) == {
        "gelsight_mini",
        "gf225",
        "xense_photon",
    }
    for profile in bench_env.DEPTH_PROFILES.values():
        assert len(profile) == 4
        assert all(v > 0 for v in profile)

    assert univtac_assets.SOCKETS == {
        "TestTubeBase",
        "TestTubeHoleSlot",
        "TestTubeSlot",
        "HDMISlot",
        "KeySlot",
    }
    assert univtac_assets.BOTTLES == {"Bottle", "BottleLift"}
    assert bench_env.HOME.shape == (9,)
    assert bench_env.HOME[7] == pytest.approx(0.02)
    assert bench_env.HOME[8] == pytest.approx(0.02)

    for sensor_name in ("gelsight_mini", "gf225", "xense_photon"):
        spec = get_sensor(sensor_name)
        g_off = bench_env.GRIPPER_OFFSETS[sensor_name]
        offset = bench_env._benchmark_finger_offset(g_off, spec.gel, spec.housing)
        assert offset.shape == (3,)
        assert np.isfinite(offset).all()
        np.testing.assert_allclose(
            offset,
            [
                0.0,
                spec.housing.plate_depth_m + spec.gel.height_at(0.0),
                g_off - bench_env._HAND_TO_FINGER_Z - spec.gel.size_m[1] / 2,
            ],
        )


def test_benchmark_suites_univtac_and_openvitac(tmp_path: Path) -> None:
    """Verify SUITES registry, UniVTACSuite.sample, and reserved OpenViTacSuite skeleton."""
    assert set(SUITES) >= {"univtac", "openvitac"}

    univtac = get_suite("univtac")
    assert isinstance(univtac, UniVTACSuite)
    assert univtac.name == "univtac"
    assert univtac.tasks == bench_tasks.TASKS

    sampled = univtac.sample("lift_can", seed=3)
    direct = bench_tasks.sample("lift_can", seed=3)
    assert sampled.name == "lift_can"
    assert list(sampled.actors) == list(direct.actors)
    np.testing.assert_allclose(sampled.grasp, direct.grasp)

    with pytest.raises(ValueError, match="Unknown benchmark suite"):
        get_suite("nonexistent_suite")

    openvitac = get_suite("openvitac")
    assert isinstance(openvitac, OpenViTacSuite)
    assert openvitac.name == "openvitac"
    assert set(TASK_CATEGORIES.keys()) == {
        "property_perception",
        "fragility_aware",
        "contact_rich",
        "precision_manipulation",
    }
    assert len(OPENVITAC_TASKS) == 10
    assert len(set(OPENVITAC_TASKS)) == 10
    assert openvitac.tasks == OPENVITAC_TASKS

    assert set(OPENVITAC_EMBODIMENTS.keys()) == {
        "franka_panda_gsmini",
        "franka_panda_neote",
        "franka_panda_xense",
        "franka_robotiq_xense",
    }
    assert (
        OPENVITAC_EMBODIMENTS["franka_panda_gsmini"].gripper_cls is PandaParallelGripper
    )
    assert (
        OPENVITAC_EMBODIMENTS["franka_panda_neote"].gripper_cls is PandaParallelGripper
    )
    assert (
        OPENVITAC_EMBODIMENTS["franka_panda_xense"].gripper_cls is PandaParallelGripper
    )
    assert (
        OPENVITAC_EMBODIMENTS["franka_robotiq_xense"].gripper_cls is Robotiq2F85Gripper
    )

    with pytest.raises(ValueError, match="Unknown OpenViTac task"):
        openvitac.sample("not_a_task", seed=0)
    ov_sampled = openvitac.sample(OPENVITAC_TASKS[0], seed=0)
    assert ov_sampled.name == OPENVITAC_TASKS[0]
    assert ov_sampled.seed == 0

    exporter = OpenViTacHdf5Exporter()
    assert isinstance(exporter, EpisodeExporter)
    with pytest.raises(NotImplementedError, match="OpenViTacHdf5Exporter"):
        exporter.export(tmp_path / "ep0.hdf5", {}, {})
