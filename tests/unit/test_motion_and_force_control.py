"""Unit tests for motion compilation, force control, and experiment YAML resolution."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gentac.io.config import mapping, read_yaml, resolve
from gentac.sim.stage_rig import STEP_S
from gentac.stage.force_control import HOLD, ForceControl, HoldCriteria, summarize_loads
from gentac.stage.motion import compile_motion

# ---------------------------------------------------------------------------
# U3.1: compile_motion
# ---------------------------------------------------------------------------


def test_compile_motion_position_multistage() -> None:
    """Position-mode press -> hold -> slide -> rotate -> release sequence."""
    dt = 0.002
    gap_m = 0.001
    max_depth_m = 0.004

    # Non-constant contact surface to verify contact_z(y, yaw) is queried dynamically.
    def contact_z(y: float, yaw: float) -> float:
        return 0.010 + 0.1 * y + 0.0005 * yaw

    actions = [
        {"action": "press", "depth_mm": 0.5, "duration_s": 0.010},
        {"action": "hold", "duration_s": 0.006},
        {"action": "slide", "dx_mm": 1.2, "dy_mm": -0.4, "duration_s": 0.008},
        {"action": "rotate", "axis": "z", "angle_deg": 30.0, "duration_s": 0.010},
        {
            "action": "move",
            "dx_mm": -0.2,
            "dy_mm": 0.4,
            "dz_mm": 0.1,
            "duration_s": 0.004,
        },
        {"action": "release", "duration_s": 0.006},
    ]
    motion = compile_motion(
        actions,
        "position",
        dt,
        contact_z=contact_z,
        gap_m=gap_m,
        max_depth_m=max_depth_m,
    )

    counts = [5, 3, 4, 5, 2, 3]
    expected_boundaries = np.cumsum(counts)
    assert motion.mode == "position"
    assert motion.steps == sum(counts)
    assert motion.targets.shape == (motion.steps + 1, 4)
    np.testing.assert_array_equal(motion.boundaries, expected_boundaries)

    # Initial sample at index 0
    np.testing.assert_allclose(motion.targets[0], [0.0, 0.0, 0.0, 0.0])
    assert motion.action_index[0] == -1
    assert motion.action_phase[0] == 0.0
    assert motion.action_name[0] == "initial"

    # Stage 0: press (monotonic Z descent to contact_z(0, 0) - gap - depth)
    b0, b1, b2, b3, b4, b5 = expected_boundaries.tolist()
    press_z = motion.targets[0 : b0 + 1, 2]
    assert np.all(np.diff(press_z) >= 0) or np.all(np.diff(press_z) <= 0)
    expected_z_press = contact_z(0.0, 0.0) - gap_m - 0.0005
    np.testing.assert_allclose(motion.targets[b0], [0.0, 0.0, expected_z_press, 0.0])
    assert np.all(motion.action_name[1 : b0 + 1] == "press")
    assert np.all(motion.action_index[1 : b0 + 1] == 0)
    np.testing.assert_allclose(motion.action_phase[1 : b0 + 1], np.arange(1, 6) / 5)

    # Stage 1: hold (constant across all steps)
    hold_slice = motion.targets[b0 : b1 + 1]
    np.testing.assert_allclose(
        hold_slice, np.broadcast_to(motion.targets[b0], hold_slice.shape)
    )
    assert np.all(motion.action_name[b0 + 1 : b1 + 1] == "hold")

    # Stage 2: slide (monotonic X increase and Y decrease, Z and yaw unchanged)
    slide_x = motion.targets[b1 : b2 + 1, 0]
    slide_y = motion.targets[b1 : b2 + 1, 1]
    assert np.all(np.diff(slide_x) > 0)
    assert np.all(np.diff(slide_y) < 0)
    np.testing.assert_allclose(
        motion.targets[b2], [0.0012, -0.0004, expected_z_press, 0.0]
    )

    # Stage 3: rotate about Z (monotonic yaw to 30 deg)
    rot_yaw = motion.targets[b2 : b3 + 1, 3]
    assert np.all(np.diff(rot_yaw) > 0)
    expected_yaw = np.deg2rad(30.0)
    np.testing.assert_allclose(
        motion.targets[b3], [0.0012, -0.0004, expected_z_press, expected_yaw]
    )

    # Stage 4: move (XYZ delta)
    np.testing.assert_allclose(
        motion.targets[b4],
        [0.0010, 0.0, expected_z_press + 0.0001, expected_yaw],
    )

    # Stage 5: release (returns Z to contact_z(current_y, current_yaw))
    expected_z_release = contact_z(0.0, expected_yaw)
    np.testing.assert_allclose(
        motion.targets[b5], [0.0010, 0.0, expected_z_release, expected_yaw]
    )
    assert np.all(np.diff(motion.targets[b4 : b5 + 1, 2]) > 0)


def test_compile_motion_force_mode() -> None:
    """Force-mode wrench -> hold -> wrench (with torque) -> unload sequence."""
    dt = 0.002
    actions = [
        {"action": "wrench", "force_n": [0.0, 0.0, -0.05], "duration_s": 0.010},
        {"action": "hold", "duration_s": 0.004},
        {
            "action": "wrench",
            "force_n": [0.01, -0.02, -0.05],
            "torque_nm": [0.0, 0.0, 2e-6],
            "duration_s": 0.006,
        },
        {"action": "unload", "duration_s": 0.008},
    ]
    motion = compile_motion(
        actions,
        "force",
        dt,
        contact_z=lambda _y, _yaw: 0.0,
        gap_m=0.0001,
        max_depth_m=0.004,
    )

    assert motion.mode == "force"
    assert motion.steps == 5 + 2 + 3 + 4
    assert motion.targets.shape == (motion.steps + 1, 6)
    np.testing.assert_array_equal(motion.boundaries, [5, 7, 10, 14])
    np.testing.assert_allclose(motion.targets[0], np.zeros(6))

    # End of first wrench: pure -Fz
    np.testing.assert_allclose(motion.targets[5], [0.0, 0.0, -0.05, 0.0, 0.0, 0.0])
    assert np.all(np.diff(motion.targets[:6, 2]) < 0)

    # Hold preserves exact wrench
    np.testing.assert_allclose(motion.targets[6], motion.targets[5])
    np.testing.assert_allclose(motion.targets[7], motion.targets[5])

    # Second wrench adds shear & torque
    np.testing.assert_allclose(motion.targets[10], [0.01, -0.02, -0.05, 0.0, 0.0, 2e-6])

    # Unload returns smoothly to zero wrench
    np.testing.assert_allclose(motion.targets[14], np.zeros(6))
    assert np.all(np.diff(motion.targets[10:15, 2]) > 0)


@pytest.mark.parametrize(
    ("actions", "mode", "exc_type"),
    [
        ([], "position", ValueError),
        ("not-a-list", "position", ValueError),
        (
            [{"action": "press", "depth_mm": 0.5, "duration_s": 0.01}],
            "velocity",
            ValueError,
        ),
        (["not-a-dict"], "position", TypeError),
        # Mode mismatches
        (
            [{"action": "wrench", "force_n": [0, 0, -1], "duration_s": 0.01}],
            "position",
            ValueError,
        ),
        (
            [{"action": "press", "depth_mm": 0.5, "duration_s": 0.01}],
            "force",
            ValueError,
        ),
        # Unknown action & unexpected fields
        ([{"action": "jump", "duration_s": 0.01}], "position", ValueError),
        ([{"action": "hold", "duration_s": 0.01, "bogus": 1}], "position", ValueError),
        # Bad durations
        ([{"action": "hold", "duration_s": 0.0}], "position", ValueError),
        ([{"action": "hold", "duration_s": -0.01}], "position", ValueError),
        ([{"action": "hold", "duration_s": 0.003}], "position", ValueError),
        ([{"action": "hold", "duration_s": True}], "position", ValueError),
        # Depth bounds (max_depth_m = 0.004 -> 4.0 mm)
        (
            [{"action": "press", "depth_mm": 0.0, "duration_s": 0.01}],
            "position",
            ValueError,
        ),
        (
            [{"action": "press", "depth_mm": -0.5, "duration_s": 0.01}],
            "position",
            ValueError,
        ),
        (
            [{"action": "press", "depth_mm": 4.0, "duration_s": 0.01}],
            "position",
            ValueError,
        ),
        (
            [{"action": "press", "depth_mm": 5.0, "duration_s": 0.01}],
            "position",
            ValueError,
        ),
        # Non-Z rotation
        (
            [{"action": "rotate", "axis": "x", "angle_deg": 10.0, "duration_s": 0.01}],
            "position",
            ValueError,
        ),
        # Bad force vector
        (
            [{"action": "wrench", "force_n": [0.0, -1.0], "duration_s": 0.01}],
            "force",
            ValueError,
        ),
        (
            [{"action": "wrench", "force_n": [0.0, np.nan, -1.0], "duration_s": 0.01}],
            "force",
            ValueError,
        ),
    ],
)
def test_compile_motion_rejects_invalid_inputs(
    actions: object, mode: str, exc_type: type[Exception]
) -> None:
    """Invalid actions, durations, depth limits, or mode mismatches raise errors."""
    with pytest.raises(exc_type):
        compile_motion(
            actions,  # type: ignore[arg-type]
            mode,
            0.002,
            contact_z=lambda _y, _yaw: 0.0,
            gap_m=0.001,
            max_depth_m=0.004,
        )


# ---------------------------------------------------------------------------
# U3.2: HoldCriteria, ForceControl, and summarize_loads
# ---------------------------------------------------------------------------


def test_hold_criteria_quiet_thresholds_and_consecutive_reset() -> None:
    """Quiet check enforces all 4 thresholds and velocity spikes reset streak."""
    criteria = HoldCriteria(
        speed_m_s=1e-4,
        angular_speed_rad_s=0.1,
        acceleration_m_s2=0.05,
        angular_acceleration_rad_s2=50.0,
        consecutive_steps=3,
    )
    dt = 0.002
    still = np.zeros(6)

    assert criteria.quiet(still, still, dt) is True
    # Linear speed exceeded
    assert (
        criteria.quiet(
            np.array([2e-4, 0, 0, 0, 0, 0]), np.array([2e-4, 0, 0, 0, 0, 0]), dt
        )
        is False
    )
    # Angular speed exceeded
    assert (
        criteria.quiet(
            np.array([0, 0, 0, 0, 0, 0.2]), np.array([0, 0, 0, 0, 0, 0.2]), dt
        )
        is False
    )
    # Linear acceleration exceeded (delta_v / dt = 5e-5 / 0.002 = 0.025 < 0.05; 1.2e-4/0.002 = 0.06 > 0.05)
    assert criteria.quiet(np.array([5e-5, 0, 0, 0, 0, 0]), still, dt) is True
    assert (
        criteria.quiet(
            np.array([9e-5, 0, 0, 0, 0, 0]), np.array([-3e-5, 0, 0, 0, 0, 0]), dt
        )
        is False
    )
    # Angular acceleration exceeded (0.09 / 0.002 = 45 < 50; 0.12 / 0.002 = 60 > 50)
    assert (
        criteria.quiet(
            np.array([0, 0, 0, 0, 0, 0.06]), np.array([0, 0, 0, 0, 0, -0.06]), dt
        )
        is False
    )

    # Simulate consecutive quiet counter with a mid-stream velocity spike
    twists = [
        np.zeros(6),
        np.zeros(6),  # quiet 1
        np.zeros(6),  # quiet 2
        np.array([5e-4, 0, 0, 0, 0, 0]),  # spike -> resets counter to 0
        np.zeros(6),  # high decel from spike -> still not quiet
        np.zeros(6),  # quiet 1
        np.zeros(6),  # quiet 2
        np.zeros(6),  # quiet 3 -> reaches consecutive_steps!
    ]
    streak = 0
    quiet_hold = []
    for i in range(1, len(twists)):
        if criteria.quiet(twists[i], twists[i - 1], dt):
            streak += 1
        else:
            streak = 0
        quiet_hold.append(streak >= criteria.consecutive_steps)

    assert quiet_hold == [False, False, False, False, False, False, True]


def test_force_control_validation_and_command_profile() -> None:
    """ForceControl validates inputs and sequences Z preload before shear/torque."""
    with pytest.raises(ValueError, match="negative Fz"):
        ForceControl(force_n=(0.0, 0.0, 0.0), gravity_m_s2=0.0)
    with pytest.raises(ValueError, match="nonnegative"):
        ForceControl(force_n=(0.0, 0.0, -1.0), gravity_m_s2=-9.81)
    with pytest.raises(ValueError, match="nonnegative integer"):
        ForceControl(force_n=(0.0, 0.0, -1.0), cycles=-1)
    with pytest.raises(ValueError, match="three finite"):
        ForceControl(force_n=(0.0, -1.0))  # type: ignore[arg-type]

    # Zero Fz is allowed when gravity provides downward load
    grav_ctrl = ForceControl(force_n=(0.0, 0.0, 0.0), gravity_m_s2=9.81)
    np.testing.assert_allclose(grav_ctrl.command(1.0, release=False), np.zeros(6))

    ctrl = ForceControl(
        force_n=(0.2, -0.1, -1.0),
        torque_nm=(0.0, 0.0, 0.005),
    )
    # Start: zero
    np.testing.assert_allclose(ctrl.command(0.0, release=False), np.zeros(6))
    # Preload phase (fraction=0.35): Fz is full (-1.0), shear/torque still zero
    preload = ctrl.command(0.35, release=False)
    np.testing.assert_allclose(preload, [0.0, 0.0, -1.0, 0.0, 0.0, 0.0])
    # Full hold phase (fraction=0.8): full target wrench
    full = ctrl.command(0.8, release=False)
    np.testing.assert_allclose(full, [0.2, -0.1, -1.0, 0.0, 0.0, 0.005])

    # Release profile: full load before 0.7, smoothly unloaded by 0.95
    np.testing.assert_allclose(
        ctrl.command(0.5, release=True), [0.2, -0.1, -1.0, 0.0, 0.0, 0.005]
    )
    mid_release = ctrl.command(0.8, release=True)
    assert -1.0 < mid_release[2] < 0.0
    np.testing.assert_allclose(ctrl.command(0.95, release=True), np.zeros(6))

    # Cyclic unloading dips to zero at t=0.8 and recovers at t=1.0
    cyclic = ForceControl(force_n=(0.0, 0.0, -1.0), cycles=1)
    np.testing.assert_allclose(
        cyclic.command(0.8, release=False), np.zeros(6), atol=1e-12
    )
    np.testing.assert_allclose(
        cyclic.command(1.0, release=False), [0.0, 0.0, -1.0, 0.0, 0.0, 0.0]
    )


def test_summarize_loads_without_and_with_gravity() -> None:
    """summarize_loads transfers moments, applies gravity, and scores quiet holds."""
    n = 4
    reference_m = (0.0, 0.0, 0.0)
    center = np.tile([0.002, -0.001, 0.005], (n, 1))
    commands = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.1, 0.0, -0.5, 0.0, 0.0, 0.001],
            [0.1, 0.0, -0.5, 0.0, 0.0, 0.001],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=float,
    )
    state = {
        "command_wrench": commands,
        "tool_mass_kg": 0.05,
        "indenter_center": center,
        "indenter_quat_wxyz": np.tile([1.0, 0.0, 0.0, 0.0], (n, 1)),
        "indenter_angular_velocity_rad_s": np.zeros((n, 3)),
        "quiet_hold": np.array([False, True, True, True]),
        # Sample 1 has 2 contacts, sample 2 has 0 contacts (missing!), sample 3 has 1
        "contact_offsets": np.array([0, 0, 2, 2, 3]),
    }

    # Case 1: Zero gravity
    ctrl_nograv = ForceControl(force_n=(0.1, 0.0, -0.5), torque_nm=(0.0, 0.0, 0.001))
    expected_applied = commands.copy()
    expected_applied[:, 3:] += np.cross(center - reference_m, expected_applied[:, :3])
    # Introduce a known residual on sample 1 and sample 2
    error = np.array([0.02, -0.01, 0.04, 0.0, 0.0, -0.0002])
    measured = expected_applied.copy()
    measured[1] += error
    measured[2] -= error

    arrays, report = summarize_loads(ctrl_nograv, state, reference_m, measured)
    np.testing.assert_allclose(arrays["applied_wrench"], expected_applied)
    # Sample 3 has applied_z == 0 so it is excluded from quasistatic_mask
    np.testing.assert_array_equal(
        arrays["quasistatic_mask"], [False, True, True, False]
    )
    assert report["hold_samples"] == 2
    assert report["missing_contact_samples"] == 1
    assert report["criteria"]["consecutive_steps"] == HOLD.consecutive_steps
    np.testing.assert_allclose(report["mean_error"], np.zeros(6), atol=1e-12)
    np.testing.assert_allclose(report["rmse"], np.abs(error), atol=1e-12)

    # Case 2: With gravity (applies to samples 1..n-1, so sample 3 also becomes loaded!)
    ctrl_grav = ForceControl(
        force_n=(0.1, 0.0, -0.5), torque_nm=(0.0, 0.0, 0.001), gravity_m_s2=9.81
    )
    expected_grav = commands.copy()
    expected_grav[1:, 2] -= 0.05 * 9.81
    expected_grav[:, 3:] += np.cross(center - reference_m, expected_grav[:, :3])
    arrays_g, report_g = summarize_loads(ctrl_grav, state, reference_m, expected_grav)
    np.testing.assert_allclose(arrays_g["applied_wrench"], expected_grav)
    # Frame 0 must NOT include gravity
    np.testing.assert_allclose(arrays_g["applied_wrench"][0, 2], 0.0)
    # Frames 1, 2, 3 are all quiet and have negative applied Fz
    np.testing.assert_array_equal(
        arrays_g["quasistatic_mask"], [False, True, True, True]
    )
    assert report_g["hold_samples"] == 3
    np.testing.assert_allclose(report_g["rmse"], np.zeros(6), atol=1e-12)

    # Case 3: No quiet hold samples -> mean_error and rmse are None
    state_no_quiet = {**state, "quiet_hold": np.zeros(n, dtype=bool)}
    _, report_none = summarize_loads(ctrl_nograv, state_no_quiet, reference_m, measured)
    assert report_none["hold_samples"] == 0
    assert report_none["mean_error"] is None
    assert report_none["rmse"] is None


# ---------------------------------------------------------------------------
# U3.3: experiment.py (read_yaml, mapping, resolve)
# ---------------------------------------------------------------------------


def test_mapping_and_read_yaml_validation(tmp_path: Path) -> None:
    """mapping and read_yaml reject non-mappings, unknown keys, and malformed YAML."""
    assert mapping({"a": 1}, {"a", "b"}, "section") == {"a": 1}
    with pytest.raises(TypeError, match="must be a mapping"):
        mapping([1, 2], {"a"}, "section")
    with pytest.raises(ValueError, match="Unknown section keys"):
        mapping({"a": 1, "typo": 2}, {"a"}, "section")

    good = tmp_path / "good.yaml"
    good.write_text("sensor: gelsight_mini\nbackend: fem\n", encoding="utf-8")
    assert read_yaml(good) == {"sensor": "gelsight_mini", "backend": "fem"}

    bad_type = tmp_path / "list.yaml"
    bad_type.write_text("- item1\n- item2\n", encoding="utf-8")
    with pytest.raises(TypeError, match="must contain a mapping"):
        read_yaml(bad_type)

    bad_syntax = tmp_path / "broken.yaml"
    bad_syntax.write_text("key: [unterminated\n", encoding="utf-8")
    with pytest.raises(ValueError, match="broken.yaml"):
        read_yaml(bad_syntax)


def test_resolve_press_and_grasp_with_chdir_and_overrides(
    repo_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """resolve() loads repo configs independent of CWD and applies CLI overrides."""
    # Run from an unrelated directory to verify relative motion paths resolve via config.parent
    monkeypatch.chdir(tmp_path)

    press_cfg = resolve("press", config=repo_root / "configs" / "press.yaml")
    assert press_cfg["sensor"] == "gelsight_mini"
    assert press_cfg["backend"] == "fem"
    assert press_cfg["control"] == "position"
    assert press_cfg["object"]["shape"] == "sphere"
    assert press_cfg["recording"]["level"] == "full"
    assert any(a["action"] == "slide" for a in press_cfg["sequence"])

    # CLI overrides take precedence over YAML values
    overridden = resolve(
        "press",
        config=repo_root / "configs" / "press.yaml",
        sensor="xense_photon",
        backend="mpm",
        shape="box",
        motion="combined",
    )
    assert overridden["sensor"] == "xense_photon"
    assert overridden["backend"] == "mpm"
    assert overridden["object"]["shape"] == "box"
    assert [a["action"] for a in overridden["sequence"]] == [
        "press",
        "hold",
        "slide",
        "hold",
        "rotate",
        "hold",
        "release",
        "hold",
    ]

    # Force-mode motion preset defaults clearance_mm to 0.1
    force_cfg = resolve("press", motion="force")
    assert force_cfg["control"] == "force"
    assert force_cfg["initial"]["clearance_mm"] == pytest.approx(0.1)
    assert force_cfg["sequence"][0]["action"] == "wrench"

    # Grasp preset from configs/grasps/lift.yaml
    grasp_cfg = resolve("grasp", config=repo_root / "configs" / "grasps" / "lift.yaml")
    assert grasp_cfg["object"]["shape"] == "box"
    assert grasp_cfg["simulation"]["dt_s"] == STEP_S
    assert grasp_cfg["sequence"][0]["action"] == "approach"

    # Grasp without leading approach automatically prepends approach
    custom_grasp = tmp_path / "grasp_no_approach.yaml"
    custom_grasp.write_text(
        "sequence:\n  - {action: close, duration_s: 0.02}\n", encoding="utf-8"
    )
    resolved_grasp = resolve("grasp", config=custom_grasp)
    assert resolved_grasp["sequence"][0]["action"] == "approach"
    assert resolved_grasp["sequence"][1]["action"] == "close"


def test_resolve_rejects_invalid_configs(tmp_path: Path) -> None:
    """resolve() rejects bad tasks, unknown keys, conflicting motion/sequence, and bad shapes."""
    with pytest.raises(ValueError, match="press or grasp"):
        resolve("invalid_task")

    with pytest.raises(ValueError, match="Unknown sensor or backend"):
        resolve("press", sensor="nonexistent_sensor")

    with pytest.raises(ValueError, match="Unsupported grasp object"):
        resolve("grasp", shape="sphere")

    # Unknown top-level YAML key
    unknown_key = tmp_path / "unknown.yaml"
    unknown_key.write_text(
        "sensor: gelsight_mini\nunknown_field: 123\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Unknown experiment keys"):
        resolve("press", config=unknown_key)

    # Both inline sequence and motion file
    conflict = tmp_path / "conflict.yaml"
    conflict.write_text(
        "motion: press\nsequence:\n  - {action: hold, duration_s: 0.02}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="inline sequence or a motion file"):
        resolve("press", config=conflict)

    # Grasp with non-default dt_s
    bad_dt = tmp_path / "bad_grasp_dt.yaml"
    bad_dt.write_text(
        "simulation: {dt_s: 0.004, sample_hz: 50}\n"
        "sequence:\n  - {action: close, duration_s: 0.02}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Franka requires dt_s"):
        resolve("grasp", config=bad_dt)
