"""CPU smoke tests for Franka dual-finger grasp (FEM/MPM) and online BenchEnv."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gentac.io import config as experiment
from gentac.io.recording import SIDES, Recording
from gentac.sim.bench_env import BenchEnv, Observation
from gentac.sim.stage_rig import STEP_S

REPO_ROOT = Path(__file__).resolve().parents[2]


def _grasp_config(
    *,
    backend: str,
    sequence: list[dict[str, object]],
    sample_hz: int,
    surface_grid: int = 7,
) -> dict[str, object]:
    """Build a minimal coarse-mesh grasp experiment configuration for CPU smoke runs."""
    return {
        "sensor": "gelsight_mini",
        "backend": backend,
        "object": {
            "shape": "box",
            "size_mm": [22, 31, 38],
            "mass_kg": 0.0090706,
        },
        "sequence": sequence,
        "simulation": {
            "dt_s": STEP_S,
            "sample_hz": sample_hz,
            "force_resolution": [16, 12],
            "reference_mm": [0, 0, 0],
            "hydroelastic_modulus_pa": None,
            "surface_grid": surface_grid,
            "refine_levels": 0,
        },
        "recording": {"level": "standard"},
    }


def _assert_grasp_recording(
    rec: Recording, *, expected_backend: str, expected_steps: int
) -> None:
    """Validate v2 dual-finger grasp archive structure, finiteness, and sync."""
    assert rec.report["scenario"] == "franka_grasp"
    assert rec.report["backend"] == expected_backend
    assert rec.report["format_version"] == 2
    assert rec.report["steps"] == expected_steps

    assert set(rec.fingers.keys()) == set(SIDES)
    assert set(rec.sensors().keys()) == set(SIDES)

    top_step = rec.arrays["step"]
    top_time = rec.arrays["time_s"]
    n_frames = len(top_step)
    assert n_frames >= 2
    assert top_step[0] == 0
    assert top_step[-1] == expected_steps
    assert np.all(np.diff(top_step) > 0)
    assert np.allclose(top_time, top_step * STEP_S)

    for side in SIDES:
        finger_report, arrays = rec.fingers[side]
        assert finger_report["backend"] == expected_backend
        assert np.array_equal(arrays["step"], top_step)
        assert np.array_equal(arrays["time_s"], top_time)

        for key in (
            "surface_xyz_m",
            "marker_xyz_m",
            "marker_disp_m",
            "contact_wrench",
            "contact_force_map_n",
        ):
            assert key in arrays, f"Missing {key} for {side} finger"
            arr = arrays[key]
            assert arr.shape[0] == n_frames
            assert arr.size > 0
            assert np.isfinite(arr).all(), f"Non-finite values in {side}.{key}"

        assert arrays["contact_wrench"].shape == (n_frames, 6)
        assert arrays["contact_force_map_n"].ndim == 4
        assert arrays["contact_force_map_n"].shape[-1] == 3


@pytest.mark.smoke
def test_franka_grasp_fem_smoke(tmp_path: Path) -> None:
    """S2.1: Minimal Franka dual-finger FEM + SAP grasp produces a valid v2 archive."""
    config = _grasp_config(
        backend="fem",
        sequence=[
            {"action": "approach", "duration_s": 0.006},
            {"action": "close", "duration_s": 0.024, "compression_mm": 1.2},
            {"action": "hold", "duration_s": 0.018},
        ],
        sample_hz=125,
    )
    out = tmp_path / "grasp_fem"
    report = experiment.simulate("grasp", config, out)
    assert report["scenario"] == "franka_grasp"

    rec = Recording.load(out)
    _assert_grasp_recording(rec, expected_backend="genesis-fem-sap", expected_steps=24)
    # Fingers close onto the block and register measurable normal compression on both sides.
    for side in SIDES:
        peak_compression_n = float(
            np.max(-rec.fingers[side][1]["contact_wrench"][:, 2])
        )
        assert peak_compression_n > 0.0, f"Expected contact load on {side} finger"


@pytest.mark.smoke
def test_franka_grasp_mpm_smoke(tmp_path: Path) -> None:
    """S2.2: Minimal Franka dual-finger MPM + Legacy grasp produces a valid v2 archive."""
    config = _grasp_config(
        backend="mpm",
        sequence=[
            {"action": "approach", "duration_s": 0.004},
            {"action": "close", "duration_s": 0.008, "compression_mm": 0.6},
        ],
        sample_hz=250,
    )
    out = tmp_path / "grasp_mpm"
    report = experiment.simulate("grasp", config, out)
    assert report["scenario"] == "franka_grasp"

    rec = Recording.load(out)
    _assert_grasp_recording(
        rec, expected_backend="genesis-mpm-legacy", expected_steps=6
    )


@pytest.mark.smoke
def test_online_bench_env_smoke(tmp_path: Path) -> None:
    """S2.3: Online BenchEnv steps, renders low-res tactile output, and saves on demand."""
    # Default record=False must refuse save() and never write to disk.
    unrecorded = BenchEnv(
        "gelsight_mini",
        backend="fem",
        refine_levels=0,
        width_px=48,
        capture_camera=False,
    )
    assert unrecorded.record is False
    with pytest.raises(RuntimeError):
        unrecorded.save(tmp_path / "should_not_exist")
    unrecorded.close()

    output_dir = REPO_ROOT / "output"
    output_before = set(output_dir.iterdir()) if output_dir.exists() else None

    saved_path = tmp_path / "online_saved"
    with BenchEnv(
        "gelsight_mini",
        backend="fem",
        refine_levels=0,
        width_px=48,
        capture_camera=False,
        record=True,
    ) as env:
        obs0 = env.reset()
        observations = [obs0]
        for _ in range(3):
            observations.append(env.step(BenchEnv.move(dz=-0.00025), steps=3))

        for index, obs in enumerate(observations):
            assert isinstance(obs, Observation)
            assert obs.step == index * 3
            assert np.isclose(obs.time_s, obs.step * STEP_S)
            assert obs.camera_rgb is None
            for arr in (
                obs.center,
                obs.target,
                obs.surface,
                obs.markers,
                obs.marker_disp,
                obs.force_map,
                obs.wrench,
                obs.rgb,
            ):
                assert arr.size > 0
                assert np.isfinite(arr).all()
            assert obs.center.shape == (3,)
            assert obs.target.shape == (3,)
            assert obs.wrench.shape == (6,)
            assert (
                obs.rgb.ndim == 3 and obs.rgb.shape[1] == 48 and obs.rgb.shape[2] == 3
            )
            assert obs.depth.shape == obs.rgb.shape[:2]
            valid_depth = np.isfinite(obs.depth)
            assert valid_depth.mean() > 0.3
            assert (obs.depth[valid_depth] > 0.0).all()

        obs_last = observations[-1]
        assert obs_last.center[2] < obs0.center[2]
        assert -obs_last.wrench[2] > 0.0
        max_down_m = float(np.max(obs0.surface[:, 2] - obs_last.surface[:, 2]))
        assert max_down_m > 1e-4

        # Nothing written to disk before explicit save().
        assert list(tmp_path.iterdir()) == []
        if output_before is not None:
            assert set(output_dir.iterdir()) == output_before
        else:
            assert not output_dir.exists()

        env.save(saved_path)

    rec = Recording.load(saved_path)
    assert rec.report["scenario"] == "online_bench"
    assert rec.report["sensor"] == "gelsight_mini"
    assert rec.report["backend"] == "genesis-fem-sap"
    assert len(rec.arrays["step"]) == 4
    for key in (
        "surface_xyz_m",
        "marker_xyz_m",
        "marker_disp_m",
        "contact_wrench",
        "contact_force_map_n",
    ):
        assert np.isfinite(rec.arrays[key]).all()
