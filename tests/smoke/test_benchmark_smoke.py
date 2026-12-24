"""CPU smoke tests for UniVTAC benchmark Environment in rigid and visuotactile modes."""

from __future__ import annotations

import genesis as gs
import numpy as np
import pytest

from gentac.benchmark import Environment, sample
from gentac.io.recording import SIDES


def _ensure_genesis_cpu() -> None:
    """Initialize Genesis once on CPU with float64 precision for benchmark scenes."""
    if not gs._initialized:
        gs.init(backend=gs.cpu, precision="64", logging_level="error")


@pytest.mark.smoke
def test_benchmark_lift_can_rigid_smoke() -> None:
    """S4.1: Rigid-mode lift_can environment resets, steps, observes, and evaluates."""
    _ensure_genesis_cpu()
    task = sample("lift_can", 0)
    with Environment(
        task,
        sensor="rigid",
        planner="genesis",
        save_every=4,
        cameras=False,
        viewer=False,
        record=False,
    ) as env:
        env.reset()
        tcp0 = env.tcp
        obj0 = env.obj
        qpos0 = env.qpos
        assert tcp0.shape == (4, 4) and np.isfinite(tcp0).all()
        assert obj0.shape == (4, 4) and np.isfinite(obj0).all()
        assert qpos0.shape == (9,) and np.isfinite(qpos0).all()

        cmd = qpos0[:8].copy()
        cmd[7] = 0.018
        for _ in range(4):
            env.step(cmd)
        env.advance("policy")
        assert env.steps == 5
        assert np.isfinite(env.tcp).all()
        assert np.isfinite(env.obj).all()
        assert np.isfinite(env.qpos).all()

        obs = env.observe()
        assert obs["step"] == 5
        assert np.isfinite(obs["robot_qpos"]).all()
        assert np.isfinite(obs["tcp_world"]).all()
        assert obs["grip_loads_n"].shape == (2,)
        assert np.isfinite(obs["grip_loads_n"]).all()

        # Prepare the task so evaluation has initial in-hand references, then evaluate.
        env.task.reset()
        success, early_stop = env.evaluate()
        assert isinstance(success, bool)
        assert isinstance(early_stop, bool)


@pytest.mark.smoke
def test_benchmark_lift_can_visuotactile_smoke() -> None:
    """S4.2: Visuotactile lift_can environment builds FEM pads, steps, and reads depth/obs."""
    _ensure_genesis_cpu()
    task = sample("lift_can", 0)
    with Environment(
        task,
        sensor="gelsight_mini",
        planner="genesis",
        save_every=4,
        cameras=False,
        viewer=False,
        record=False,
    ) as env:
        env.reset()
        assert env.tcp.shape == (4, 4) and np.isfinite(env.tcp).all()
        assert env.obj.shape == (4, 4) and np.isfinite(env.obj).all()
        assert env.qpos.shape == (9,) and np.isfinite(env.qpos).all()

        cmd = env.qpos[:8].copy()
        cmd[7] = 0.018
        for _ in range(3):
            env.step(cmd)
        assert env.steps == 3

        depths = env.depth_mm()
        assert depths.shape == (2,)
        assert np.isfinite(depths).all()
        assert np.all(depths > 0.0)
        assert np.isfinite(env.feedback.min_depth_mm())

        obs = env.observe(tactile_rgb=False)
        assert obs["step"] == 3
        assert np.isfinite(obs["robot_qpos"]).all()
        assert np.isfinite(obs["tcp_world"]).all()
        for side in SIDES:
            assert side in obs
            finger = obs[side]
            for key in (
                "surface_xyz_m",
                "marker_xyz_m",
                "marker_disp_m",
                "contact_force_map_n",
                "contact_wrench",
            ):
                assert key in finger
                assert finger[key].size > 0
                assert np.isfinite(finger[key]).all()
            assert finger["contact_wrench"].shape == (6,)
