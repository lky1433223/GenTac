"""Unit tests for staged atomic publishing and v2 recording round-trips."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import yaml

from gentac.io.recording import SIDES, Recording, package, read_json, staged, write_json
from gentac.sensors.presets import SensorSpec, get_sensor
from gentac.sensors.readings import contact_metadata, contact_series
from tests.conftest import build_synthetic_indentation


def _populate_raw_sensor(
    folder: Path,
    sensor_name: str = "gelsight_mini",
    *,
    scenario: str = "bench_press",
    force_scale: float = 1.0,
) -> dict:
    """Create raw run.json + state.npz compatible with gentac.recording.package()."""
    folder.mkdir(parents=True, exist_ok=True)
    sim = build_synthetic_indentation(sensor_name)
    spec: SensorSpec = sim["spec"]  # type: ignore[assignment]
    steps = np.array([0, 5, 10], dtype=np.int64)
    time_s = steps.astype(float) * 0.002

    contact_points = np.array(
        [
            [0.0, 0.0, spec.gel.height_at(0.0)],
            [0.001, -0.001, spec.gel.height_at(-0.001)],
            [0.0, 0.0, spec.gel.height_at(0.0)],
        ],
        dtype=float,
    )
    contact_forces = (
        np.array(
            [
                [0.05, -0.02, -0.60],
                [-0.03, 0.01, -0.40],
                [0.01, 0.00, -0.15],
            ],
            dtype=float,
        )
        * force_scale
    )
    offsets = np.array([0, 0, 2, 3], dtype=np.int64)
    force_res = (8, 8)
    reference_m = (0.0, 0.0, 0.0)
    loads = contact_series(
        contact_points, contact_forces, offsets, spec.gel.size_m, force_res, reference_m
    )

    radius = 0.003
    z0 = spec.gel.height_at(0.0) + radius
    centers = np.array(
        [[0.0, 0.0, z0 + 1e-4], [0.0, 0.0, z0 - 4e-4], [0.0, 0.0, z0 - 1e-4]],
        dtype=float,
    )
    housing_size = spec.housing.size_m(spec.gel)
    housing_center = (
        0.0,
        spec.housing.center_y_m,
        -spec.housing.plate_depth_m - housing_size[2] / 2,
    )

    report = {
        "scenario": scenario,
        "backend": "genesis-fem-sap",
        "sensor": sensor_name,
        "frame": "sensor",
        "indenter_shape": "sphere",
        "indenter_size_m": [2 * radius] * 3,
        "gel": asdict(spec.gel),
        "plate": spec.housing.plate.metadata(spec.gel) if spec.housing.plate else None,
        "housing": {
            "size_m": list(housing_size),
            "center_m": list(housing_center),
            "bonded_face": spec.gel.bonded_face,
            "shape": "tapered envelope" if spec.housing.tapered else "box",
        },
        "marker_layout": asdict(spec.markers),
        "steps": 10,
        "step_s": 0.002,
        "save_every": 5,
        "contact": contact_metadata(loads["contact_wrench"], force_res, reference_m),
    }
    arrays = {
        "step": steps,
        "time_s": time_s,
        "surface_rest_m": sim["surface_rest_m"],
        "surface_xyz_m": sim["surface_xyz_m"],
        "surface_faces": sim["surface_faces"],
        "marker_id": np.arange(len(sim["marker_rest_m"]), dtype=np.int64),
        "marker_rest_m": sim["marker_rest_m"],
        "marker_xyz_m": sim["marker_xyz_m"],
        "marker_disp_m": sim["marker_disp_m"],
        "indenter_center_m": centers,
        "indenter_velocity_m_s": np.zeros((3, 3), dtype=float),
        "indenter_shape": np.array("sphere"),
        "indenter_size_m": np.array([2 * radius] * 3, dtype=float),
        "indenter_radius_m": np.array(radius, dtype=float),
        "contact_offsets": offsets,
        "contact_points_m": contact_points,
        "contact_forces_n": contact_forces,
        "wrench_reference_m": np.asarray(reference_m, dtype=float),
        "backend_xyz_m": sim["surface_xyz_m"],
        **loads,
    }
    write_json(folder / "run.json", report)
    np.savez_compressed(folder / "state.npz", **arrays)
    return report


def _make_v2_press(
    target_dir: Path, sensor_name: str = "gelsight_mini", *, level: str = "standard"
) -> Path:
    raw = target_dir.parent / (target_dir.name + "_raw")
    _populate_raw_sensor(raw, sensor_name, scenario="bench_press")
    target_dir.mkdir(parents=True, exist_ok=True)
    package(
        raw,
        target_dir,
        {"task": "press", "sensor": sensor_name, "recording": {"level": level}},
    )
    return target_dir


def _make_v2_grasp(
    target_dir: Path, sensor_name: str = "gelsight_mini", *, level: str = "standard"
) -> Path:
    raw = target_dir.parent / (target_dir.name + "_raw")
    raw.mkdir(parents=True, exist_ok=True)
    steps = np.array([0, 5, 10], dtype=np.int64)
    time_s = steps.astype(float) * 0.002
    spec = get_sensor(sensor_name)

    for idx, side in enumerate(SIDES):
        _populate_raw_sensor(
            raw / side,
            sensor_name,
            scenario="franka_grasp",
            force_scale=1.0 + 0.1 * idx,
        )

    top_report = {
        "scenario": "franka_grasp",
        "backend": "genesis-fem-sap",
        "sensor": sensor_name,
        "robot_asset": "xml/franka_emika_panda/panda_no_tendon.xml",
        "object_size_m": [0.022, 0.031, 0.038],
        "gel": asdict(spec.gel),
        "plate": spec.housing.plate.metadata(spec.gel) if spec.housing.plate else None,
        "steps": 10,
        "step_s": 0.002,
        "save_every": 5,
    }
    top_arrays = {
        "step": steps,
        "time_s": time_s,
        "object_xyz_m": np.array(
            [[0.48, 0.0, 0.019], [0.48, 0.0, 0.019], [0.48, 0.0, 0.035]],
            dtype=float,
        ),
        "object_quat_wxyz": np.tile([1.0, 0.0, 0.0, 0.0], (3, 1)),
        "qpos": np.zeros((3, 9), dtype=float),
    }
    write_json(raw / "run.json", top_report)
    np.savez_compressed(raw / "state.npz", **top_arrays)

    target_dir.mkdir(parents=True, exist_ok=True)
    package(
        raw,
        target_dir,
        {"task": "grasp", "sensor": sensor_name, "recording": {"level": level}},
    )
    return target_dir


# ---------------------------------------------------------------------------
# U4.1: staged() overwrite & rollback safety
# ---------------------------------------------------------------------------


def test_staged_publishes_new_directory_and_blocks_overwrite_false(
    tmp_path: Path,
) -> None:
    """staged() publishes a new folder and raises FileExistsError when overwrite=False."""
    target = tmp_path / "run_out"
    with staged(target, overwrite=False, marker="run.json") as work:
        write_json(work / "run.json", {"sensor": "gelsight_mini", "backend": "fem"})
        (work / "payload.txt").write_text("v1", encoding="utf-8")

    assert (target / "payload.txt").read_text(encoding="utf-8") == "v1"

    with (
        pytest.raises(FileExistsError),
        staged(target, overwrite=False, marker="run.json"),
    ):
        pass  # pragma: no cover

    # Original contents remain untouched
    assert (target / "payload.txt").read_text(encoding="utf-8") == "v1"


def test_staged_refuses_to_overwrite_unrelated_directory(tmp_path: Path) -> None:
    """staged(..., overwrite=True) refuses directories lacking valid GenTac metadata."""
    # Directory without marker file
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "important.txt").write_text("keep me", encoding="utf-8")
    with (
        pytest.raises(ValueError, match="unrelated directory"),
        staged(unrelated, overwrite=True, marker="run.json"),
    ):
        pass  # pragma: no cover
    assert (unrelated / "important.txt").read_text(encoding="utf-8") == "keep me"

    # Directory with marker file missing required GenTac keys
    bad_meta = tmp_path / "bad_meta"
    bad_meta.mkdir()
    write_json(bad_meta / "run.json", {"sensor": "gelsight_mini"})  # missing "backend"
    with (
        pytest.raises(ValueError, match="Unrecognized GenTac directory"),
        staged(bad_meta, overwrite=True, marker="run.json"),
    ):
        pass  # pragma: no cover

    # Render marker ("config.json") requires "sensor" and "cameras"
    bad_render = tmp_path / "bad_render"
    bad_render.mkdir()
    write_json(bad_render / "config.json", {"sensor": "gelsight_mini"})
    with (
        pytest.raises(ValueError, match="Unrecognized GenTac directory"),
        staged(bad_render, overwrite=True, marker="config.json"),
    ):
        pass  # pragma: no cover

    # Symlink to a valid directory must also be refused
    real_run = tmp_path / "real_run"
    real_run.mkdir()
    write_json(real_run / "run.json", {"sensor": "gelsight_mini", "backend": "fem"})
    link = tmp_path / "link_run"
    link.symlink_to(real_run)
    with (
        pytest.raises(ValueError, match="unrelated directory"),
        staged(link, overwrite=True, marker="run.json"),
    ):
        pass  # pragma: no cover


def test_staged_overwrites_valid_gentac_directory(tmp_path: Path) -> None:
    """staged(..., overwrite=True) replaces valid GenTac run and render directories."""
    target = tmp_path / "valid_run"
    target.mkdir()
    write_json(target / "run.json", {"sensor": "gelsight_mini", "backend": "fem"})
    (target / "old_file.txt").write_text("stale", encoding="utf-8")

    with staged(target, overwrite=True, marker="run.json") as work:
        write_json(work / "run.json", {"sensor": "gf225", "backend": "mpm"})
        (work / "new_file.txt").write_text("fresh", encoding="utf-8")

    assert not (target / "old_file.txt").exists()
    assert (target / "new_file.txt").read_text(encoding="utf-8") == "fresh"
    assert read_json(target / "run.json")["sensor"] == "gf225"

    # Also verify config.json marker for optical renders
    render_dir = tmp_path / "valid_render"
    render_dir.mkdir()
    write_json(render_dir / "config.json", {"sensor": "gelsight_mini", "cameras": {}})
    with staged(render_dir, overwrite=True, marker="config.json") as work:
        write_json(
            work / "config.json",
            {"sensor": "gelsight_mini", "cameras": {"press": {"ok": True}}},
        )
    assert read_json(render_dir / "config.json")["cameras"] == {"press": {"ok": True}}


def test_staged_rolls_back_cleanly_on_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exceptions inside staged() or during replacement leave no corruption or leftovers."""
    # 1. Exception during creation of brand-new target
    fresh = tmp_path / "fresh_fail"
    with (
        pytest.raises(RuntimeError, match="boom"),
        staged(fresh, overwrite=False, marker="run.json") as work,
    ):
        (work / "partial.txt").write_text("incomplete", encoding="utf-8")
        raise RuntimeError("boom")
    assert not fresh.exists()
    assert list(tmp_path.iterdir()) == []

    # 2. Exception during overwrite of existing valid target preserves original
    existing = tmp_path / "existing_run"
    existing.mkdir()
    write_json(existing / "run.json", {"sensor": "gelsight_mini", "backend": "fem"})
    (existing / "keep.txt").write_text("original", encoding="utf-8")

    with (
        pytest.raises(RuntimeError, match="mid-build failure"),
        staged(existing, overwrite=True, marker="run.json") as work,
    ):
        (work / "keep.txt").write_text("corrupted", encoding="utf-8")
        raise RuntimeError("mid-build failure")

    assert (existing / "keep.txt").read_text(encoding="utf-8") == "original"
    assert [p.name for p in tmp_path.iterdir()] == ["existing_run"]

    # 3. Failure during atomic rename restores previous directory
    real_rename = Path.rename
    calls = {"count": 0}

    def flaky_rename(self: Path, dest: Path) -> Path:
        calls["count"] += 1
        # Call 1 moves existing -> old; call 2 attempts work -> existing and fails.
        if calls["count"] == 2:
            raise OSError("simulated rename failure")
        return real_rename(self, dest)

    monkeypatch.setattr(Path, "rename", flaky_rename)
    with (
        pytest.raises(OSError, match="simulated rename failure"),
        staged(existing, overwrite=True, marker="run.json") as work,
    ):
        write_json(work / "run.json", {"sensor": "gf225", "backend": "mpm"})
        (work / "keep.txt").write_text("replacement", encoding="utf-8")

    assert existing.is_dir()
    assert (existing / "keep.txt").read_text(encoding="utf-8") == "original"
    assert read_json(existing / "run.json")["sensor"] == "gelsight_mini"


# ---------------------------------------------------------------------------
# U4.2: v2 package() & Recording.load() round-trip
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("level", ["standard", "full"])
def test_v2_press_package_and_recording_round_trip(tmp_path: Path, level: str) -> None:
    """Single-sensor v2 press archive partitions files cleanly and round-trips arrays."""
    run_dir = _make_v2_press(tmp_path / f"press_{level}", level=level)
    physics = run_dir / "physics"

    # Expected v2 file layout
    assert (run_dir / "run.json").is_file()
    assert (run_dir / "config.yaml").is_file()
    assert (physics / "state.npz").is_file()
    assert (physics / "geometry.npz").is_file()
    assert (physics / "scene.json").is_file()
    assert (physics / "backend.npz").is_file() is (level == "full")

    report = read_json(run_dir / "run.json")
    assert report["format_version"] == 2
    assert report["recording_level"] == level

    scene_meta = read_json(physics / "scene.json")
    assert scene_meta["scenario"] == "bench_press"
    assert scene_meta["sensor"] == "gelsight_mini"
    assert "gel" in scene_meta

    saved_cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert saved_cfg["recording"]["level"] == level

    # Verify geometry/state/backend partition has no key duplication
    with np.load(physics / "state.npz", allow_pickle=False) as st:
        state_keys = set(st.files)
    with np.load(physics / "geometry.npz", allow_pickle=False) as geo:
        geo_keys = set(geo.files)
    assert {"surface_rest_m", "surface_faces", "marker_rest_m", "marker_id"} <= geo_keys
    assert {"step", "time_s", "surface_xyz_m", "contact_wrench"} <= state_keys
    assert state_keys.isdisjoint(geo_keys)
    assert not any(k.startswith("backend_") for k in state_keys | geo_keys)

    # Exact array round-trip against the raw archive created by helper
    raw_dir = tmp_path / f"press_{level}_raw"
    rec = Recording.load(run_dir, backend=True)
    assert rec.fingers == {}
    sensors = rec.sensors()
    assert list(sensors.keys()) == [""]
    assert sensors[""][0] == rec.report

    with np.load(raw_dir / "state.npz", allow_pickle=False) as raw_npz:
        for key in raw_npz.files:
            if key.startswith("backend_") and level == "standard":
                assert key not in rec.arrays
            else:
                assert key in rec.arrays
                np.testing.assert_array_equal(rec.arrays[key], raw_npz[key])

    # Loading with backend=False omits backend_* arrays even for full archives
    if level == "full":
        rec_no_backend = Recording.load(run_dir, backend=False)
        assert not any(k.startswith("backend_") for k in rec_no_backend.arrays)
        assert "backend_xyz_m" in rec.arrays


@pytest.mark.parametrize("level", ["standard", "full"])
def test_v2_grasp_package_and_recording_round_trip(tmp_path: Path, level: str) -> None:
    """Dual-finger franka_grasp v2 archive partitions left/right and validates timestamps."""
    run_dir = _make_v2_grasp(tmp_path / f"grasp_{level}", level=level)
    physics = run_dir / "physics"

    assert read_json(run_dir / "run.json")["format_version"] == 2
    assert (physics / "scene.json").is_file()
    for side in SIDES:
        side_dir = physics / side
        assert (side_dir / "run.json").is_file()
        assert (side_dir / "state.npz").is_file()
        assert (side_dir / "geometry.npz").is_file()
        assert (side_dir / "backend.npz").is_file() is (level == "full")
        assert read_json(side_dir / "run.json")["format_version"] == 2

    rec = Recording.load(run_dir, backend=True)
    assert set(rec.fingers.keys()) == {"left", "right"}
    assert list(rec.sensors().keys()) == ["left", "right"]

    # Confirm left and right finger arrays round-trip independently (different force scales)
    left_wrench = rec.fingers["left"][1]["contact_wrench"]
    right_wrench = rec.fingers["right"][1]["contact_wrench"]
    np.testing.assert_allclose(right_wrench, left_wrench * 1.1)

    for side in SIDES:
        raw_side = tmp_path / f"grasp_{level}_raw" / side
        with np.load(raw_side / "state.npz", allow_pickle=False) as raw_npz:
            loaded = rec.fingers[side][1]
            for key in raw_npz.files:
                if key.startswith("backend_") and level == "standard":
                    assert key not in loaded
                else:
                    np.testing.assert_array_equal(loaded[key], raw_npz[key])


def test_v2_grasp_load_rejects_mismatched_finger_timestamps(tmp_path: Path) -> None:
    """Recording.load raises ValueError if a finger's step or time_s disagrees with root."""
    run_dir = _make_v2_grasp(tmp_path / "grasp_bad_ts", level="standard")
    right_state = run_dir / "physics" / "right" / "state.npz"

    with np.load(right_state, allow_pickle=False) as orig:
        modified = {k: orig[k].copy() for k in orig.files}
    modified["time_s"] = modified["time_s"] + 0.001
    np.savez_compressed(right_state, **modified)

    with pytest.raises(ValueError, match="right timestamps do not match grasp"):
        Recording.load(run_dir)

    # Restore time_s and perturb step instead
    with np.load(run_dir / "physics" / "state.npz", allow_pickle=False) as root_npz:
        modified["time_s"] = root_npz["time_s"].copy()
        modified["step"] = root_npz["step"] + 1
    np.savez_compressed(right_state, **modified)

    with pytest.raises(ValueError, match="right timestamps do not match grasp"):
        Recording.load(run_dir)
