"""Genesis CPU smoke tests for the fixed-bench indentation solvers (FEM+SAP & MPM+Legacy)."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("XDG_CACHE_HOME", "/tmp/gentac-cache")
os.environ.setdefault("TI_CACHE_HOME", "/tmp/gentac-ti-cache")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/gentac-pytest-mpl")
os.environ.setdefault("GENTAC_DEVICE", "cpu")

import numpy as np
import pytest
import yaml

from gentac.experiment import resolve, simulate
from gentac.io.recording import Recording
from gentac.sensors.markers import contact_face_mask

pytestmark = pytest.mark.smoke

SHARED_V2_KEYS = {
    "step",
    "time_s",
    "surface_rest_m",
    "surface_xyz_m",
    "surface_faces",
    "marker_id",
    "marker_rest_m",
    "marker_xyz_m",
    "marker_disp_m",
    "indenter_center_m",
    "indenter_velocity_m_s",
    "surface_overlap_m",
    "contact_offsets",
    "contact_points_m",
    "contact_forces_n",
    "contact_force_map_n",
    "contact_wrench",
    "wrench_reference_m",
    "action_index",
    "action_name",
    "action_phase",
    "backend_xyz_m",
}

FINITE_ARRAY_KEYS = (
    "time_s",
    "surface_rest_m",
    "surface_xyz_m",
    "marker_rest_m",
    "marker_xyz_m",
    "marker_disp_m",
    "indenter_center_m",
    "indenter_velocity_m_s",
    "surface_overlap_m",
    "contact_points_m",
    "contact_forces_n",
    "contact_force_map_n",
    "contact_wrench",
    "backend_xyz_m",
)


def _run_press_experiment(
    tmp_path: Path, name: str, cfg_data: dict
) -> tuple[Path, dict, Recording]:
    """Write a YAML press config, resolve it, run simulate(), and load the v2 archive."""
    cfg_path = tmp_path / f"{name}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
    cfg = resolve("press", config=cfg_path)
    out_dir = tmp_path / f"{name}_out"
    report = simulate("press", cfg, out_dir)
    recording = Recording.load(out_dir)
    return out_dir, report, recording


def _assert_v2_archive_and_core_arrays(out_dir: Path, rec: Recording) -> None:
    """Assert v2 packaging layout, unified core keys, finite values, and consistent shapes."""
    assert (out_dir / "run.json").is_file()
    assert (out_dir / "config.yaml").is_file()
    assert (out_dir / "physics" / "state.npz").is_file()
    assert (out_dir / "physics" / "geometry.npz").is_file()
    assert (out_dir / "physics" / "scene.json").is_file()
    assert rec.report["format_version"] == 2

    missing = SHARED_V2_KEYS - set(rec.arrays)
    assert not missing, f"Missing unified v2 keys: {sorted(missing)}"

    for key in FINITE_ARRAY_KEYS:
        arr = rec.arrays[key]
        assert np.isfinite(arr).all(), f"Non-finite values in {key}"

    n_frames = len(rec.arrays["step"])
    assert n_frames >= 3
    assert rec.arrays["time_s"].shape == (n_frames,)
    assert rec.arrays["surface_xyz_m"].shape[0] == n_frames
    assert rec.arrays["marker_xyz_m"].shape[0] == n_frames
    assert rec.arrays["marker_disp_m"].shape == rec.arrays["marker_xyz_m"].shape
    assert rec.arrays["contact_wrench"].shape == (n_frames, 6)
    assert rec.arrays["contact_force_map_n"].shape[0] == n_frames
    assert rec.arrays["contact_force_map_n"].shape[-1] == 3


def test_fem_sap_flat_plate_press_slide_release(tmp_path: Path) -> None:
    """S1.1: FEM + SAP flat plate-backed GelSight Mini press-slide-release."""
    cfg_data = {
        "sensor": "gelsight_mini",
        "backend": "fem",
        "object": {"shape": "sphere", "radius_mm": 3.0, "offset_mm": [0.0, 0.0]},
        "control": "position",
        "initial": {"clearance_mm": 0.2},
        "sequence": [
            {"action": "press", "depth_mm": 0.35, "duration_s": 0.010},
            {"action": "slide", "dx_mm": 0.15, "dy_mm": 0.10, "duration_s": 0.006},
            {"action": "release", "duration_s": 0.008},
            {"action": "hold", "duration_s": 0.004},
        ],
        "simulation": {
            "dt_s": 0.002,
            "sample_hz": 125,
            "refine_levels": 0,
            "force_resolution": [16, 12],
            "reference_mm": [0, 0, 0],
        },
        "recording": {"level": "full"},
    }
    out_dir, report, rec = _run_press_experiment(tmp_path, "mini_fem_psr", cfg_data)

    _assert_v2_archive_and_core_arrays(out_dir, rec)
    assert rec.report["sensor"] == "gelsight_mini"
    assert rec.report["backend"] == "genesis-fem-sap"
    assert rec.report["bond_target"] == "plate"
    assert (out_dir / "physics" / "backend.npz").is_file()
    assert "backend_tets" in rec.arrays

    wrench = rec.arrays["contact_wrench"]
    peak_compression_n = float(np.max(-wrench[:, 2]))
    assert peak_compression_n > 0.0
    assert np.isclose(peak_compression_n, report["contact"]["peak_compression_n"])

    # Contact surface deforms downward and markers displace downward during press.
    surface_rest = rec.arrays["surface_rest_m"]
    surface_xyz = rec.arrays["surface_xyz_m"]
    surface_faces = rec.arrays["surface_faces"]
    top_verts = np.unique(surface_faces[contact_face_mask(surface_rest, surface_faces)])
    max_down_m = float(
        np.max(surface_rest[None, top_verts, 2] - surface_xyz[:, top_verts, 2])
    )
    assert max_down_m > 0.0
    assert report["max_surface_down_m"] > 0.0
    assert float(np.min(rec.arrays["marker_disp_m"][:, :, 2])) < 0.0
    assert report["max_marker_in_plane_m"] > 0.0

    # Bottom-face vertices stay bonded near z = 0.
    bottom = np.isclose(surface_rest[:, 2], 0.0, atol=1e-8)
    assert bottom.any()
    assert float(np.max(np.abs(surface_xyz[:, bottom, 2]))) < 5e-4

    # Final frame load after release drops significantly below peak load.
    final_compression_n = float(-wrench[-1, 2])
    assert final_compression_n < 0.25 * peak_compression_n


def test_fem_sap_curved_xense_n1_press_release(tmp_path: Path) -> None:
    """S1.2: FEM + SAP curved Xense N1 press-release with curved surface force map."""
    cfg_data = {
        "sensor": "xense_n1",
        "backend": "fem",
        "object": {"shape": "sphere", "radius_mm": 3.0, "offset_mm": [0.0, 0.0]},
        "control": "position",
        "initial": {"clearance_mm": 0.2},
        "sequence": [
            {"action": "press", "depth_mm": 0.35, "duration_s": 0.012},
            {"action": "hold", "duration_s": 0.004},
            {"action": "release", "duration_s": 0.008},
            {"action": "hold", "duration_s": 0.004},
        ],
        "simulation": {
            "dt_s": 0.002,
            "sample_hz": 125,
            "refine_levels": 0,
            "force_resolution": [16, 12],
            "reference_mm": [0, 0, 0],
        },
        "recording": {"level": "full"},
    }
    out_dir, report, rec = _run_press_experiment(tmp_path, "n1_fem_pr", cfg_data)

    _assert_v2_archive_and_core_arrays(out_dir, rec)
    assert rec.report["sensor"] == "xense_n1"
    assert rec.report["backend"] == "genesis-fem-sap"
    assert rec.report["gel"]["crown_m"] > 0.0

    wrench = rec.arrays["contact_wrench"]
    peak_compression_n = float(np.max(-wrench[:, 2]))
    assert peak_compression_n > 0.0
    assert report["max_surface_down_m"] > 0.0

    # Curved N1 surface force map and per-row tangential/normal basis.
    assert "contact_surface_force_map_n" in rec.arrays
    assert "contact_surface_basis" in rec.arrays
    surf_map = rec.arrays["contact_surface_force_map_n"]
    surf_basis = rec.arrays["contact_surface_basis"]
    assert np.isfinite(surf_map).all()
    assert np.isfinite(surf_basis).all()
    assert surf_map.shape == rec.arrays["contact_force_map_n"].shape
    assert surf_basis.shape == (12, 3, 3)
    assert np.allclose(
        surf_basis @ np.swapaxes(surf_basis, -1, -2),
        np.broadcast_to(np.eye(3), surf_basis.shape),
        atol=1e-12,
    )
    assert float(np.max(-surf_map[..., 2])) > 0.0
    assert rec.report["contact"]["surface_channels"] == [
        "Tx_N",
        "Ty_N",
        "N_outward_N",
    ]


def test_mpm_legacy_flat_press_release(tmp_path: Path) -> None:
    """S1.3: MPM + Legacy GelSight Mini coarse press-release with unified v2 schema."""
    cfg_data = {
        "sensor": "gelsight_mini",
        "backend": "mpm",
        "object": {"shape": "sphere", "radius_mm": 3.0, "offset_mm": [0.0, 0.0]},
        "control": "position",
        "initial": {"clearance_mm": 0.2},
        "sequence": [
            {"action": "press", "depth_mm": 0.40, "duration_s": 0.012},
            {"action": "hold", "duration_s": 0.004},
            {"action": "release", "duration_s": 0.008},
        ],
        "simulation": {
            "dt_s": 0.002,
            "sample_hz": 125,
            "refine_levels": 0,
            "particle_mm": 1.35,
            "grid_mm": 1.5,
            "force_resolution": [16, 12],
            "reference_mm": [0, 0, 0],
        },
        "recording": {"level": "full"},
    }
    out_dir, report, rec = _run_press_experiment(tmp_path, "mini_mpm_pr", cfg_data)

    _assert_v2_archive_and_core_arrays(out_dir, rec)
    assert rec.report["sensor"] == "gelsight_mini"
    assert rec.report["backend"] == "genesis-mpm-legacy"
    assert (out_dir / "physics" / "backend.npz").is_file()
    assert rec.arrays["backend_xyz_m"].ndim == 3
    assert rec.arrays["backend_xyz_m"].shape[2] == 3

    wrench = rec.arrays["contact_wrench"]
    peak_compression_n = float(np.max(-wrench[:, 2]))
    assert peak_compression_n > 0.0
    assert report["max_surface_down_m"] > 0.0


def test_fem_sap_force_control_bench(tmp_path: Path) -> None:
    """S1.4: FEM + SAP 6-DoF free-indenter force-control bench on GelSight Mini."""
    cfg_data = {
        "sensor": "gelsight_mini",
        "backend": "fem",
        "object": {"shape": "sphere", "radius_mm": 3.0, "offset_mm": [0.0, 0.0]},
        "control": "force",
        "initial": {"clearance_mm": 0.05},
        "sequence": [
            {"action": "wrench", "force_n": [0.0, 0.0, -0.10], "duration_s": 0.010},
            {"action": "hold", "duration_s": 0.010},
            {"action": "unload", "duration_s": 0.004},
        ],
        "simulation": {
            "dt_s": 0.002,
            "sample_hz": 125,
            "refine_levels": 0,
            "force_resolution": [16, 12],
            "reference_mm": [0, 0, 0],
        },
        "recording": {"level": "full"},
    }
    out_dir, report, rec = _run_press_experiment(tmp_path, "mini_fem_force", cfg_data)

    _assert_v2_archive_and_core_arrays(out_dir, rec)
    assert rec.report["sensor"] == "gelsight_mini"
    assert rec.report["backend"] == "genesis-fem-sap"
    assert rec.report["stage"]["control"] == "force"

    for key in ("command_wrench", "applied_wrench", "quasistatic_mask"):
        assert key in rec.arrays, f"Missing force-control array {key}"
        assert np.isfinite(rec.arrays[key]).all()

    wrench = rec.arrays["contact_wrench"]
    peak_compression_n = float(np.max(-wrench[:, 2]))
    assert peak_compression_n > 0.0
    assert report["max_surface_down_m"] > 0.0
