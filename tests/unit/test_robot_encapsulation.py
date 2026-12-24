"""Pure unit tests for gentac.robot, MJCF patching, gripper controllers, and planning."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gentac.backends.base import Pose3D
from gentac.robot import (
    FINGER_FORCE_LIMIT_N,
    FINGER_KP,
    FINGER_KV,
    FINGER_OFFSET,
    FINGER_ROTATION,
    FINGERS,
    HAND_TO_FINGER_Z,
    RIGID_PAD_SIZE_M,
    DepthAdaptiveGripper,
    ForceAdaptiveGripper,
    FrankaManipulator,
    FrankaMjcfBuilder,
    GripperCommand,
    PandaParallelGripper,
    Planner,
    PositionGripperController,
    Robotiq2F85Gripper,
    pose,
    quat,
)
from gentac.sensors import get_sensor


class _MockLink:
    def __init__(
        self,
        name: str,
        idx: int,
        idx_local: int,
        pos: np.ndarray,
        quat_wxyz: np.ndarray,
    ) -> None:
        self.name = name
        self.idx = idx
        self.idx_local = idx_local
        self._pos = np.asarray(pos, dtype=np.float64)
        self._quat = np.asarray(quat_wxyz, dtype=np.float64)

    def get_pos(self) -> np.ndarray:
        return self._pos.copy()

    def get_quat(self) -> np.ndarray:
        return self._quat.copy()


class _MockJoint:
    def __init__(self, dof: int) -> None:
        self.dofs_idx_local = [dof]


class _MockRobotEntity:
    def __init__(self) -> None:
        self.idx = 0
        self.qpos_val = np.zeros(9, dtype=np.float64)
        self.kp_calls: list[tuple[list[float], list[int]]] = []
        self.kv_calls: list[tuple[list[float], list[int]]] = []
        self.force_range_calls: list[tuple[list[float], list[float], list[int]]] = []
        self.pos_calls: list[tuple[object, list[int]]] = []
        self.pos_vel_calls: list[tuple[object, object, list[int]]] = []
        self.force_calls: list[tuple[np.ndarray, list[int]]] = []
        self.wrench_calls: list[tuple[np.ndarray, np.ndarray, list[int]]] = []
        self._joints = {f"joint{i}": _MockJoint(i - 1) for i in range(1, 8)}
        self._joints["finger_joint1"] = _MockJoint(7)
        self._joints["finger_joint2"] = _MockJoint(8)
        self._links = {
            "hand": _MockLink(
                "hand", 10, 7, np.array([0.4, 0.0, 0.2]), np.array([1.0, 0.0, 0.0, 0.0])
            ),
            "left_finger": _MockLink(
                "left_finger",
                11,
                8,
                np.array([0.4, 0.02, 0.14]),
                np.array([1.0, 0.0, 0.0, 0.0]),
            ),
            "right_finger": _MockLink(
                "right_finger",
                12,
                9,
                np.array([0.4, -0.02, 0.14]),
                np.array([0.0, 0.0, 0.0, 1.0]),  # 180 deg around Z
            ),
        }

    def set_qpos(self, qpos: np.ndarray) -> None:
        self.qpos_val = np.asarray(qpos, dtype=np.float64).copy()

    def get_qpos(self) -> np.ndarray:
        return self.qpos_val.copy()

    def get_joint(self, name: str) -> _MockJoint:
        return self._joints[name]

    def get_link(self, name: str) -> _MockLink:
        return self._links[name]

    def set_dofs_kp(self, kp: list[float], dofs: list[int]) -> None:
        self.kp_calls.append((list(kp), list(dofs)))

    def set_dofs_kv(self, kv: list[float], dofs: list[int]) -> None:
        self.kv_calls.append((list(kv), list(dofs)))

    def set_dofs_force_range(
        self, low: list[float], high: list[float], dofs: list[int]
    ) -> None:
        self.force_range_calls.append((list(low), list(high), list(dofs)))

    def control_dofs_position(self, targets: object, dofs: list[int]) -> None:
        self.pos_calls.append((targets, list(dofs)))

    def control_dofs_position_velocity(
        self, targets: object, vels: object, dofs: list[int]
    ) -> None:
        self.pos_vel_calls.append((targets, vels, list(dofs)))

    def control_dofs_force(self, forces: np.ndarray, dofs: list[int]) -> None:
        self.force_calls.append((np.asarray(forces, dtype=np.float64), list(dofs)))

    def apply_links_external_wrench(
        self, force: np.ndarray, torque: np.ndarray, links_idx_local: list[int]
    ) -> None:
        self.wrench_calls.append(
            (
                np.asarray(force, dtype=np.float64),
                np.asarray(torque, dtype=np.float64),
                list(links_idx_local),
            )
        )


def test_build_tactile_mjcf_plate_backed_welds_inertia(tmp_path: Path) -> None:
    mini = get_sensor("gelsight_mini")
    assert mini.housing.plate is not None

    base_tree = ElementTree.parse(FrankaMjcfBuilder.asset_path())
    orig_mass = float(
        base_tree.getroot().find(".//body[@name='left_finger']/inertial").attrib["mass"]
    )

    xml_path, carrier_thickness = FrankaMjcfBuilder.build_tactile_mjcf(
        tmp_path, mini.gel, mini.housing
    )
    assert xml_path.exists()
    assert carrier_thickness == pytest.approx(0.006)

    root = ElementTree.parse(xml_path).getroot()
    compiler = root.find("compiler")
    assert compiler is not None
    assert Path(compiler.attrib["meshdir"]).is_dir()

    plate_size = mini.housing.plate.size_m(mini.gel)
    expected_plate_mass = float(np.prod(plate_size) * mini.housing.plate.density_kg_m3)
    for finger_name in FINGERS:
        finger = root.find(f".//body[@name='{finger_name}']")
        assert finger is not None
        inertial = finger.find("inertial")
        assert inertial is not None
        assert "diaginertia" not in inertial.attrib
        assert "fullinertia" in inertial.attrib
        assert len(inertial.attrib["fullinertia"].split()) == 6
        assert float(inertial.attrib["mass"]) == pytest.approx(
            orig_mass + expected_plate_mass
        )
        plate_geom = finger.find(f"geom[@name='{finger_name}_acrylic_plate']")
        assert plate_geom is not None
        assert plate_geom.attrib["type"] == "box"
        assert float(plate_geom.attrib["density"]) == pytest.approx(
            mini.housing.plate.density_kg_m3
        )
        carrier_geoms = [
            g for g in finger.findall("geom") if g.attrib.get("mass") == "0"
        ]
        assert len(carrier_geoms) == 1


def test_build_tactile_mjcf_plate_free_preserves_diaginertia(tmp_path: Path) -> None:
    n1 = get_sensor("xense_n1")
    assert n1.housing.plate is None

    xml_path, carrier_thickness = FrankaMjcfBuilder.build_tactile_mjcf(
        tmp_path, n1.gel, n1.housing
    )
    assert xml_path.exists()
    assert carrier_thickness == pytest.approx(min(n1.housing.thickness_m, 0.006))

    root = ElementTree.parse(xml_path).getroot()
    for finger_name in FINGERS:
        finger = root.find(f".//body[@name='{finger_name}']")
        assert finger is not None
        inertial = finger.find("inertial")
        assert inertial is not None
        assert "diaginertia" in inertial.attrib
        assert "fullinertia" not in inertial.attrib
        assert finger.find(f"geom[@name='{finger_name}_acrylic_plate']") is None
        carrier_geoms = [
            g for g in finger.findall("geom") if g.attrib.get("mass") == "0"
        ]
        assert len(carrier_geoms) == 1


def test_build_rigid_pad_mjcf_replaces_collision_geoms(tmp_path: Path) -> None:
    gripper_offset = 0.131
    xml_path = FrankaMjcfBuilder.build_rigid_pad_mjcf(tmp_path, gripper_offset)
    assert xml_path.exists()

    root = ElementTree.parse(xml_path).getroot()
    width, length, thickness = RIGID_PAD_SIZE_M
    expected_z = gripper_offset - HAND_TO_FINGER_Z - length / 2
    for finger_name in FINGERS:
        finger = root.find(f".//body[@name='{finger_name}']")
        assert finger is not None
        for geom in finger.findall("geom"):
            cls_name = geom.attrib.get("class", "")
            assert cls_name != "collision"
            assert not cls_name.startswith("fingertip_pad_collision_")
        pad = finger.find(f"geom[@name='{finger_name}_pad']")
        assert pad is not None
        size = np.fromstring(pad.attrib["size"], sep=" ")
        pos = np.fromstring(pad.attrib["pos"], sep=" ")
        assert np.allclose(size, [width / 2, thickness / 2, length / 2])
        assert np.allclose(pos, [0.0, thickness / 2, expected_z])


def test_panda_parallel_and_robotiq_embodiments(tmp_path: Path) -> None:
    panda = PandaParallelGripper()
    mini = get_sensor("gelsight_mini")
    n1 = get_sensor("xense_n1")

    assert panda.name == "panda_parallel"
    assert panda.finger_link_names == FINGERS
    assert np.allclose(panda.finger_rotation, FINGER_ROTATION)

    mini_bond = panda.bond_offset(mini.housing)
    assert np.allclose(
        mini_bond, FINGER_OFFSET + FINGER_ROTATION[:, 2] * mini.housing.plate_depth_m
    )
    assert mini_bond[1] == pytest.approx(FINGER_OFFSET[1] - mini.housing.plate_depth_m)

    n1_bond = panda.bond_offset(n1.housing)
    assert np.allclose(n1_bond, FINGER_OFFSET)

    bench_offset = PandaParallelGripper.benchmark_finger_offset(
        0.131, mini.gel, mini.housing
    )
    assert np.allclose(
        bench_offset,
        [
            0.0,
            mini.housing.plate_depth_m + mini.gel.height_at(0.0),
            0.131 - HAND_TO_FINGER_Z - mini.gel.size_m[1] / 2,
        ],
    )

    entity = _MockRobotEntity()
    finger_dofs = panda.configure_dofs(entity)
    assert finger_dofs == [7, 8]
    assert entity.kp_calls[-1] == (list(FINGER_KP), [7, 8])
    assert entity.kv_calls[-1] == (list(FINGER_KV), [7, 8])
    assert entity.force_range_calls[-1] == (
        [-FINGER_FORCE_LIMIT_N, -FINGER_FORCE_LIMIT_N],
        [FINGER_FORCE_LIMIT_N, FINGER_FORCE_LIMIT_N],
        [7, 8],
    )

    left_pose = panda.finger_pose(entity, "left_finger", mini_bond)
    assert isinstance(left_pose, Pose3D)
    assert np.allclose(left_pose.position, np.array([0.4, 0.02, 0.14]) + mini_bond)
    assert np.allclose(left_pose.rotation, FINGER_ROTATION)

    robotiq = Robotiq2F85Gripper()
    assert robotiq.name == "robotiq_2f85"
    assert len(robotiq.finger_link_names) == 2
    with pytest.raises(NotImplementedError, match="Robotiq2F85Gripper"):
        robotiq.prepare_mjcf(tmp_path, mini.gel, mini.housing)
    with pytest.raises(NotImplementedError, match="Robotiq2F85Gripper"):
        robotiq.configure_dofs(entity)


def test_franka_manipulator_commands_and_tcp_pose() -> None:
    entity = _MockRobotEntity()
    hand_to_tcp = pose([0.0, 0.0, 0.1014])
    manip = FrankaManipulator(entity, hand_to_tcp=hand_to_tcp)

    start = np.array([0.1, 0.2, 0.3, -1.5, 0.0, 1.8, 0.7, 0.02, 0.02])
    arm_dofs, finger_dofs = manip.configure(start)
    assert arm_dofs == [0, 1, 2, 3, 4, 5, 6]
    assert finger_dofs == [7, 8]
    assert np.allclose(manip.qpos(), start)

    tcp = manip.tcp_pose()
    assert np.allclose(tcp.position, [0.4, 0.0, 0.3014])
    assert np.allclose(tcp.rotation, np.eye(3))

    manip.command_arm(start[:7])
    assert len(entity.pos_calls) == 1
    manip.command_arm(start[:7], np.zeros(7))
    assert len(entity.pos_vel_calls) == 1

    manip.command_fingers_position(0.015)
    assert entity.pos_calls[-1] == ([0.015, 0.015], [7, 8])
    manip.command_fingers_force(3.5)
    assert np.allclose(entity.force_calls[-1][0], [-3.5, -3.5])
    assert entity.force_calls[-1][1] == [7, 8]

    manip.apply_finger_wrench("left_finger", np.array([1.0, 2.0, 3.0]), np.zeros(3))
    force_arg, torque_arg, links_arg = entity.wrench_calls[-1]
    assert np.allclose(force_arg, [[1.0, 2.0, 3.0]])
    assert np.allclose(torque_arg, [[0.0, 0.0, 0.0]])
    assert links_arg == [8]

    cmd = GripperCommand(opening_m=0.02, inward_force_n=3.0)
    assert cmd.opening_m == 0.02
    assert cmd.velocity_m_s == 0.0
    assert cmd.inward_force_n == 3.0


def test_force_adaptive_gripper_ipc_streak_and_limits() -> None:
    robot = _MockRobotEntity()
    # left_finger rotation = I -> local +Y is world +Y
    # right_finger rotation = Rz(pi) -> local +Y is world -Y
    coupler = SimpleNamespace(primary_pad_forces=np.zeros((2, 3), dtype=np.float64))
    env = SimpleNamespace(
        task=SimpleNamespace(name="pick_cube"),
        ipc_enabled=True,
        robot=robot,
        scene=SimpleNamespace(sim=SimpleNamespace(coupler=coupler)),
    )

    ctrl = ForceAdaptiveGripper(env)
    assert ctrl.grip_n == ForceAdaptiveGripper.DEFAULT_GRIP_N
    assert np.isinf(ctrl.min_depth_mm())

    # Unloaded: full approach step.
    assert ctrl.close_step_m() == pytest.approx(0.0005)
    assert ctrl.rotation_limits() == (False, True)

    # Single-finger contact below target: fine step, streak stays 0.
    coupler.primary_pad_forces = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    assert np.allclose(ctrl.loads_n(), [1.0, 0.0])
    assert ctrl.close_step_m() == pytest.approx(0.00005)

    # Both fingers meet grip_n (3.0 N): 3 consecutive ticks required to finish.
    coupler.primary_pad_forces = np.array([[0.0, 3.2, 0.0], [0.0, -3.1, 0.0]])
    assert np.allclose(ctrl.loads_n(), [3.2, 3.1])
    assert ctrl.close_step_m() == pytest.approx(0.00002)
    assert ctrl.close_step_m() == pytest.approx(0.00002)
    assert ctrl.rotation_limits() == (True, True)  # 2.5 < 3.2 < 3.5

    # Load drop interrupts streak.
    coupler.primary_pad_forces = np.array([[0.0, 2.0, 0.0], [0.0, -3.1, 0.0]])
    assert ctrl.close_step_m() == pytest.approx(0.00005)

    # Three consecutive loaded ticks now terminate closing.
    coupler.primary_pad_forces = np.array([[0.0, 4.0, 0.0], [0.0, -3.6, 0.0]])
    assert ctrl.rotation_limits() == (True, False)  # 4.0 > 3.5
    assert ctrl.close_step_m() == pytest.approx(0.00002)
    assert ctrl.close_step_m() == pytest.approx(0.00002)
    assert ctrl.close_step_m() is None

    # lift_bottle uses higher grip_n.
    bottle_env = SimpleNamespace(
        task=SimpleNamespace(name="lift_bottle"),
        ipc_enabled=True,
        robot=robot,
        scene=SimpleNamespace(sim=SimpleNamespace(coupler=coupler)),
    )
    bottle_ctrl = ForceAdaptiveGripper(bottle_env)
    assert bottle_ctrl.grip_n == ForceAdaptiveGripper.BOTTLE_PIVOT_N


def test_force_adaptive_gripper_native_sensors_and_drive_adjustment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    readings = [np.zeros(3), np.zeros(3)]

    class _FakeContactSensor:
        def __init__(self, idx: int) -> None:
            self._idx = idx

        def read(self) -> np.ndarray:
            return readings[self._idx]

    import genesis as gs

    monkeypatch.setattr(
        gs.sensors, "ContactForce", lambda **kwargs: kwargs, raising=False
    )

    added: list[dict] = []

    def _add_sensor(spec: dict) -> _FakeContactSensor:
        added.append(spec)
        return _FakeContactSensor(len(added) - 1)

    robot = _MockRobotEntity()
    obj_link = SimpleNamespace(idx=50)
    ignored_link = SimpleNamespace(idx=99)
    env = SimpleNamespace(
        task=SimpleNamespace(name="open_box"),
        ipc_enabled=False,
        robot=robot,
        actors=[SimpleNamespace(links=[obj_link])],
        scene=SimpleNamespace(
            rigid_solver=SimpleNamespace(links=[obj_link, ignored_link]),
            add_sensor=_add_sensor,
        ),
    )

    ctrl = ForceAdaptiveGripper(env)
    assert len(added) == 2
    assert all(item["filter_link_idx"] == (99,) for item in added)

    # No contact yet: approach step and drive remains None.
    assert ctrl.close_step_m() == pytest.approx(0.0005)
    assert ctrl.drive_n is None
    assert ctrl.rotation_limits() == (False, True)

    # Contact detected on one finger: latch drive_n and stop position closing.
    readings[0] = np.array([0.0, 2.0, 0.0])
    assert ctrl.close_step_m() is None
    assert ctrl.drive_n == pytest.approx(ForceAdaptiveGripper.DEFAULT_GRIP_N)
    assert ctrl.rotation_limits() == (True, True)  # 1.5 < 2.0 < 2.5

    # Gravity rotation loosens when delta_m > 0, tightens when delta_m < 0.
    ctrl.adjust_drive("gravity_rotate", +0.001)
    assert ctrl.drive_n == pytest.approx(2.8)
    ctrl.adjust_drive("gravity_rotate", -0.001)
    assert ctrl.drive_n == pytest.approx(3.0)
    ctrl.adjust_drive("open", 0.0)
    assert ctrl.drive_n is None


def test_depth_adaptive_and_position_gripper_controllers() -> None:
    state = {"depth": np.array([34.0, 34.0])}
    env = SimpleNamespace(
        sensor="gelsight_mini",
        grasp_depth=27.5,
        depth_profile=(28.3, 27.5, 27.5, 28.0),
        depth_mm=lambda: state["depth"],
    )
    ctrl = DepthAdaptiveGripper(env)

    # Far plane -> coarse approach.
    assert ctrl.close_step_m() == pytest.approx(0.0005)
    assert ctrl.min_depth_mm() == pytest.approx(34.0)
    assert ctrl.rotation_limits() == (False, True)

    # Intermediate contact -> fine step capped at 0.00005 m.
    state["depth"] = np.array([27.8, 28.2])
    assert ctrl.close_step_m() == pytest.approx(0.00005)
    assert ctrl.rotation_limits() == (True, True)

    # Very close to target -> proportional step below cap.
    state["depth"] = np.array([27.52, 27.60])
    assert ctrl.close_step_m() == pytest.approx(0.00002)

    # Both below grasp_depth -> stop closing.
    state["depth"] = np.array([27.3, 27.4])
    assert ctrl.close_step_m() is None
    assert ctrl.rotation_limits() == (True, False)

    # PositionGripperController schedule sanity.
    pos_ctrl = PositionGripperController(0.024, 0.015, 0.0005, steps=100)
    assert pos_ctrl.default_opening(0) == pytest.approx(0.024)
    assert pos_ctrl.default_opening(40) == pytest.approx(0.0145)
    assert pos_ctrl.default_opening(100) == pytest.approx(0.024)
    assert pos_ctrl.command_for_step(0).opening_m == pytest.approx(0.024)


def test_planning_pose_quat_roundtrip_and_invalid_backend() -> None:
    xyz = np.array([0.48, -0.12, 0.25])
    rpy = np.array([0.3, -0.7, 1.1])
    mat = pose(xyz, rpy)
    assert mat.shape == (4, 4)
    assert np.allclose(mat[:3, 3], xyz)
    assert np.allclose(mat[3], [0.0, 0.0, 0.0, 1.0])

    q_wxyz = quat(mat)
    assert q_wxyz.shape == (4,)
    assert np.linalg.norm(q_wxyz) == pytest.approx(1.0)
    recovered_rot = Rotation.from_quat(np.roll(q_wxyz, -1)).as_matrix()
    assert np.allclose(recovered_rot, mat[:3, :3], atol=1e-12)

    # Identity round-trip.
    eye = pose([0.0, 0.0, 0.0])
    assert np.allclose(eye, np.eye(4))
    assert np.allclose(quat(eye), [1.0, 0.0, 0.0, 0.0])

    with pytest.raises(ValueError, match="Choose genesis or curobo"):
        Planner(_MockRobotEntity(), "invalid", hand_to_tcp=np.eye(4))
