"""End-to-end 4-stage formal CLI pipeline smoke test on Genesis CPU."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.smoke


def _subprocess_env() -> dict[str, str]:
    """Return environment with writable cache directories and explicit CPU device."""
    env = os.environ.copy()
    env.setdefault("XDG_CACHE_HOME", "/tmp/gentac-cache")
    env.setdefault("TI_CACHE_HOME", "/tmp/gentac-ti-cache")
    env.setdefault("MPLCONFIGDIR", "/tmp/gentac-pytest-mpl")
    env["GENTAC_DEVICE"] = "cpu"
    return env


def _run_cli(
    script: Path, args: list[str], *, cwd: Path, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    """Run a formal scripts/*.py CLI via sys.executable and assert clean exit."""
    result = subprocess.run(
        [sys.executable, str(script), *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, (
        f"{script.name} failed (rc={result.returncode}):\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )
    return result


def test_cli_four_stage_press_pipeline(tmp_path: Path, repo_root: Path) -> None:
    """S3.1: Run sim_press -> render_tactile -> render_physics -> review end-to-end."""
    cfg_path = tmp_path / "press_smoke.yaml"
    cfg_data = {
        "sensor": "gelsight_mini",
        "backend": "fem",
        "object": {"shape": "sphere", "radius_mm": 3.0, "offset_mm": [0.0, 0.0]},
        "control": "position",
        "initial": {"clearance_mm": 0.2},
        "sequence": [
            {"action": "press", "depth_mm": 0.30, "duration_s": 0.010},
            {"action": "hold", "duration_s": 0.004},
            {"action": "release", "duration_s": 0.006},
        ],
        "simulation": {
            "dt_s": 0.002,
            "sample_hz": 100,
            "refine_levels": 0,
            "force_resolution": [16, 12],
            "reference_mm": [0, 0, 0],
        },
        "recording": {"level": "full"},
    }
    cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")

    optics_path = tmp_path / "lowres_optics.json"
    optics_path.write_text(
        json.dumps(
            {
                "profile": "raster",
                "width_px": 48,
                "height_px": 36,
                "edge_samples_wh": [2, 2],
                "blur_sigma_px": 0.0,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    run_dir = tmp_path / "run_cli_smoke"
    review_mp4 = tmp_path / "review_smoke.mp4"
    scripts = repo_root / "scripts"
    env = _subprocess_env()

    # Stage 1: Offline physics simulation.
    _run_cli(
        scripts / "sim_press.py",
        ["--config", str(cfg_path), "--out", str(run_dir)],
        cwd=repo_root,
        env=env,
    )
    assert (run_dir / "run.json").is_file()
    assert (run_dir / "config.yaml").is_file()
    assert (run_dir / "physics" / "state.npz").is_file()
    assert (run_dir / "physics" / "geometry.npz").is_file()
    assert (run_dir / "physics" / "scene.json").is_file()

    # Stage 2: Fast low-resolution tactile optical rendering.
    _run_cli(
        scripts / "render_tactile.py",
        [
            str(run_dir),
            "--renderer",
            "raster",
            "--optics",
            str(optics_path),
            "--name",
            "quick_raster",
        ],
        cwd=repo_root,
        env=env,
    )
    render_dir = run_dir / "renders" / "quick_raster"
    assert (render_dir / "config.json").is_file()
    assert (render_dir / "tactile.npz").is_file()
    assert (render_dir / "preview.png").is_file()
    tactile_mp4 = render_dir / "tactile.mp4"
    assert tactile_mp4.is_file() and tactile_mp4.stat().st_size > 0

    # Stage 3: Offline physics view rendering (still scene PNG).
    _run_cli(
        scripts / "render_physics.py",
        [str(run_dir), "--type", "scene", "--frame", "0"],
        cwd=repo_root,
        env=env,
    )
    scene_png = run_dir / "figures" / "scene-0000.png"
    assert scene_png.is_file() and scene_png.stat().st_size > 0

    # Stage 4: Synchronized multi-panel review video.
    _run_cli(
        scripts / "review.py",
        [str(run_dir), "--renders", "quick_raster", "--out", str(review_mp4)],
        cwd=repo_root,
        env=env,
    )
    assert review_mp4.is_file() and review_mp4.stat().st_size > 0
