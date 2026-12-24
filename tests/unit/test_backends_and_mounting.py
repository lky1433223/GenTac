"""Pure unit tests for ContactBackend hierarchy, Pose3D, and sensor mounting."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import genesis as gs
import numpy as np
import pytest
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from gentac.backends import (
    BACKENDS,
    BackendRegistry,
    BoundDiscretization,
    ContactBackend,
    FemIpcBackend,
    FemIpcConfig,
    FemSapBackend,
    FemSapConfig,
    GelEntityHandle,
    MpmLegacyBackend,
    MpmLegacyConfig,
    Pose3D,
    RigidRole,
    WorkspaceBounds,
    create_backend,
    require_ipc,
)
from gentac.sensors import (
    FixedBenchMount,
    MarkerBinding,
    MountedSensor,
    MountTarget,
    RobotLinkMount,
    SensorInstaller,
    TactileReading,
    get_sensor,
    make_gel_mesh,
)
from gentac.sim import build_scene


def test_backend_registry_canonical_and_aliases() -> None:
    assert BACKENDS == ("fem", "mpm", "ipc")

    assert isinstance(create_backend("fem"), FemSapBackend)
    assert isinstance(create_backend("fem_sap"), FemSapBackend)
    assert isinstance(create_backend("mpm"), MpmLegacyBackend)
    assert isinstance(create_backend("mpm_legacy"), MpmLegacyBackend)
    assert isinstance(create_backend("ipc"), FemIpcBackend)
    assert isinstance(create_backend("fem_ipc"), FemIpcBackend)

    custom_sap = create_backend(
        "fem_sap", hydroelastic_modulus_pa=35_000.0, rigid_floor_contact_type="vert"
    )
    assert isinstance(custom_sap, FemSapBackend)
    assert custom_sap.config.hydroelastic_modulus_pa == 35_000.0
    assert custom_sap.config.rigid_floor_contact_type == "vert"

    with pytest.raises(ValueError, match="Unknown backend"):
        create_backend("nonexistent_solver")


def test_custom_backend_registry_validation() -> None:
    registry = BackendRegistry()
    registry.register(FemSapBackend, aliases=("sap",))
    assert "fem" in registry
    assert "sap" in registry
    assert "mpm" not in registry
    assert registry.resolve("SAP") == "fem"
    assert registry.names() == ("fem",)
    assert len(registry) == 1

    with pytest.raises(ValueError, match="already registered"):
        registry.register(MpmLegacyBackend, aliases=("sap",))


def test_fem_sap_backend_options_and_materials() -> None:
    spec = get_sensor("gelsight_mini").gel
    backend = FemSapBackend(
        FemSapConfig(rigid_floor_contact_type="vert", sap_iterations=16)
    )
    assert backend.name == "fem"
    assert backend.backend_id == "genesis-fem-sap"
    assert backend.requires_cuda is False
    assert backend.manual_reaction_wrench is True

    assert backend.substeps(spec, 0.002) == 2
    assert backend.substeps(spec, 0.004) == 4

    opts = backend.solver_options(
        spec,
        0.002,
        rigid_pairs=True,
        rigid_integrator=gs.integrator.Euler,
    )
    assert set(opts) == {"fem_options", "coupler_options", "rigid_options"}
    assert opts["fem_options"].use_implicit_solver is True
    assert opts["fem_options"].enable_vertex_constraints is True
    assert opts["coupler_options"].enable_rigid_fem_contact is True
    assert opts["coupler_options"].rigid_floor_contact_type == "vert"
    assert opts["coupler_options"].rigid_rigid_contact_type == "tet"
    assert opts["coupler_options"].n_sap_iterations == 16
    assert opts["coupler_options"].sap_convergence_atol == 1e-14
    assert opts["rigid_options"].integrator == gs.integrator.Euler

    tool_mat = backend.rigid_material(RigidRole.TOOL, friction=0.6)
    assert tool_mat.needs_coup is True
    assert tool_mat.coup_friction == pytest.approx(0.6)
    assert tool_mat.coup_type is None

    work_mat = backend.rigid_material(
        RigidRole.WORKPIECE, friction=0.4, coup_friction=0.7, rho=500.0
    )
    assert work_mat.needs_coup is True
    assert work_mat.friction == pytest.approx(0.4)
    assert work_mat.coup_friction == pytest.approx(0.7)
    assert work_mat.rho == pytest.approx(500.0)
    assert work_mat.coup_type is None

    arm_mat = backend.rigid_material(RigidRole.ROBOT_ARM, gravity_compensation=1.0)
    assert arm_mat.needs_coup is False
    assert arm_mat.gravity_compensation == pytest.approx(1.0)

    backing_mat = backend.rigid_material(RigidRole.BACKING, rho=1180.0)
    assert backing_mat.needs_coup is False
    assert backing_mat.rho == pytest.approx(1180.0)

    plane_mat = backend.rigid_material(RigidRole.SUPPORT_PLANE)
    assert plane_mat.needs_coup is False
    assert plane_mat.coup_type is None


def test_mpm_legacy_backend_options_and_materials() -> None:
    spec = get_sensor("gelsight_mini").gel
    backend = MpmLegacyBackend(
        MpmLegacyConfig(particle_spacing_m=0.0005, grid_spacing_m=0.0005)
    )
    assert backend.name == "mpm"
    assert backend.backend_id == "genesis-mpm-legacy"
    assert backend.requires_cuda is False

    n_substeps = backend.substeps(spec, 0.002)
    assert n_substeps > 2

    bounds = WorkspaceBounds(lower=(-0.05, -0.05, -0.01), upper=(0.05, 0.05, 0.06))
    opts = backend.solver_options(spec, 0.002, workspace=bounds)
    assert set(opts) == {"mpm_options", "coupler_options"}
    assert opts["mpm_options"].particle_size == pytest.approx(0.0005)
    assert opts["mpm_options"].grid_density == pytest.approx(2000.0)
    assert tuple(opts["mpm_options"].lower_bound) == bounds.lower
    assert tuple(opts["mpm_options"].upper_bound) == bounds.upper
    assert opts["coupler_options"].rigid_mpm is True

    tool_mat = backend.rigid_material(RigidRole.TOOL, friction=0.6)
    assert tool_mat.needs_coup is True
    assert tool_mat.coup_friction == pytest.approx(0.6)
    assert tool_mat.coup_softness == pytest.approx(0.15 * 0.0005)
    assert tool_mat.coup_type is None

    work_mat = backend.rigid_material(RigidRole.WORKPIECE, friction=0.5, rho=350.0)
    assert work_mat.needs_coup is True
    assert work_mat.coup_softness == pytest.approx(0.0003)
    assert work_mat.coup_type is None

    arm_mat = backend.rigid_material(RigidRole.ROBOT_ARM, gravity_compensation=1.0)
    assert arm_mat.needs_coup is False


def test_fem_ipc_backend_options_materials_and_guard() -> None:
    spec = get_sensor("gelsight_mini").gel
    backend = FemIpcBackend(FemIpcConfig())
    assert backend.name == "ipc"
    assert backend.backend_id == "genesis-fem-ipc"
    assert backend.requires_cuda is True
    assert backend.manual_reaction_wrench is True
    assert backend.substeps(spec, 0.002) == 2

    opts = backend.solver_options(spec, 0.002)
    assert set(opts) == {"rigid_options", "coupler_options"}
    assert opts["rigid_options"].enable_collision is False
    coupler = opts["coupler_options"]
    assert coupler.contact_d_hat == pytest.approx(0.0002)
    assert coupler.contact_constitution == "ipc"
    assert coupler.contact_friction_enable is True
    assert coupler.contact_eps_velocity == pytest.approx(0.01)
    assert coupler.constraint_strength_translation == pytest.approx(0.6)
    assert coupler.constraint_strength_rotation == pytest.approx(10.0)
    assert coupler.linear_system_solver == "linear_pcg"
    assert coupler.two_way_coupling is False

    work_mat = backend.rigid_material(
        RigidRole.WORKPIECE, friction=0.5, coup_friction=0.8, rho=600.0
    )
    assert work_mat.needs_coup is True
    assert work_mat.coup_type == "ipc_only"
    assert work_mat.coup_friction == pytest.approx(0.8)

    plane_mat = backend.rigid_material(RigidRole.SUPPORT_PLANE)
    assert plane_mat.needs_coup is True
    assert plane_mat.coup_type == "ipc_only"

    rigid_ipc_arm = backend.rigid_material(
        RigidRole.ROBOT_ARM,
        friction=1.0,
        coup_friction=1.0,
        gravity_compensation=1.0,
        coup_links=["left_finger", "right_finger"],
    )
    assert rigid_ipc_arm.needs_coup is True
    assert rigid_ipc_arm.coup_type == "two_way_soft_constraint"
    assert tuple(rigid_ipc_arm.coup_links) == ("left_finger", "right_finger")

    fem_ipc_arm = backend.rigid_material(RigidRole.ROBOT_ARM, gravity_compensation=1.0)
    assert fem_ipc_arm.needs_coup is False
    assert fem_ipc_arm.coup_type is None

    with pytest.raises(ValueError, match="cuda"):
        require_ipc("cpu")


def test_pose3d_round_trip_and_quaternion() -> None:
    rot = Rotation.from_euler("xyz", [0.4, -0.7, 1.1]).as_matrix()
    pos = np.array([0.45, -0.02, 0.13])
    pose = Pose3D(position=pos, rotation=rot)

    q = pose.quaternion_wxyz
    assert q.shape == (4,)
    assert q[0] >= 0.0
    assert np.linalg.norm(q) == pytest.approx(1.0)

    reconstructed = Pose3D.from_quat_wxyz(pos, q)
    assert np.allclose(reconstructed.position, pos)
    assert np.allclose(reconstructed.rotation, rot, atol=1e-12)

    local_pts = np.array([[0.01, -0.005, 0.004], [-0.008, 0.006, 0.0]])
    world_pts = pose.to_world(local_pts)
    assert np.allclose(pose.to_local(world_pts), local_pts, atol=1e-12)

    single_pt = np.array([0.003, 0.002, 0.001])
    assert np.allclose(pose.to_local(pose.to_world(single_pt)), single_pt, atol=1e-12)

    local_vecs = np.array([[1.0, -2.0, -3.5], [0.2, 0.3, -0.4]])
    world_vecs = pose.to_world_vectors(local_vecs)
    assert np.allclose(pose.to_local_vectors(world_vecs), local_vecs, atol=1e-12)
    # Free vectors ignore translation.
    shifted_pose = Pose3D(position=pos + np.array([10.0, -5.0, 3.0]), rotation=rot)
    assert np.allclose(
        shifted_pose.to_local_vectors(world_vecs), local_vecs, atol=1e-12
    )


class _StaticPoseMount(MountTarget):
    is_mobile = False

    def __init__(self, pose: Pose3D) -> None:
        self._pose = pose

    def prepare(self, scene: Any, spec: Any, scratch_dir: Path) -> None:
        del scene, spec, scratch_dir

    def host_link(self) -> Any:
        return SimpleNamespace(idx=0, idx_local=0)

    def world_pose(self) -> Pose3D:
        return self._pose


def _synthetic_bound(
    sensor_name: str,
    pose: Pose3D,
    local_shift: NDArray[np.float64],
) -> tuple[Any, BoundDiscretization]:
    spec = get_sensor(sensor_name)
    mesh = make_gel_mesh(spec.gel)
    rest = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.intp)
    markers = spec.markers.positions(spec.gel)
    binding = MarkerBinding.from_surface(rest, faces, markers)
    deformed_local = rest.copy()
    top_mask = rest[:, 2] > 0
    deformed_local[top_mask] += local_shift
    deformed_world = pose.to_world(deformed_local)
    nodes_world = pose.to_world(rest)
    bound = BoundDiscretization(
        rest_surface_m=rest,
        surface_faces=faces,
        marker_binding=binding,
        sample_world_surface=lambda: deformed_world.copy(),
        sample_backend_nodes=lambda: nodes_world.copy(),
    )
    return spec, bound


def test_mounted_sensor_read_flat_and_curved_n1() -> None:
    rot = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    pose = Pose3D(position=np.array([0.48, -0.015, 0.08]), rotation=rot)
    shift = np.array([0.0002, -0.0001, -0.0004])

    # Flat GelSight Mini
    mini_spec, mini_bound = _synthetic_bound("gelsight_mini", pose, shift)
    handle = GelEntityHandle(gel_entity=object(), spec=mini_spec.gel, mount_pose=pose)
    mounted = MountedSensor(
        spec=mini_spec,
        mount=_StaticPoseMount(pose),
        handle=handle,
        bound=mini_bound,
        force_resolution=(8, 6),
        reference_m=np.array([0.0, 0.0, 0.001]),
        name="mini",
    )
    local_pts = np.array([[0.002, -0.001, 0.0045], [-0.003, 0.002, 0.0045]])
    local_forces = np.array([[0.1, -0.2, -1.5], [0.05, 0.1, -0.5]])
    mounted.set_world_contacts(
        pose.to_world(local_pts), pose.to_world_vectors(local_forces)
    )

    reading = mounted.read(include_backend_nodes=True)
    assert isinstance(reading, TactileReading)
    assert reading.surface_xyz_m.shape == mini_bound.rest_surface_m.shape
    assert reading.marker_xyz_m.shape == (mini_bound.marker_binding.count, 3)
    assert np.allclose(reading.marker_disp_m, shift, atol=1e-12)
    assert reading.force_map_n.shape == (6, 8, 3)
    assert np.allclose(reading.force_map_n.sum(axis=(0, 1)), local_forces.sum(axis=0))
    assert np.allclose(reading.wrench[:3], local_forces.sum(axis=0))
    expected_torque = np.cross(
        local_pts - np.array([0.0, 0.0, 0.001]), local_forces
    ).sum(axis=0)
    assert np.allclose(reading.wrench[3:], expected_torque, atol=1e-12)
    assert np.allclose(reading.contact_points_local_m, local_pts, atol=1e-12)
    assert np.allclose(reading.contact_forces_local_n, local_forces, atol=1e-12)
    assert reading.surface_force_map_n is None
    assert reading.backend_nodes_m is not None
    assert np.allclose(reading.backend_nodes_m, mini_bound.rest_surface_m, atol=1e-12)

    reading_no_nodes = mounted.read(include_backend_nodes=False)
    assert reading_no_nodes.backend_nodes_m is None

    # Curved Xense N1 should also compute surface_force_map_n
    n1_spec, n1_bound = _synthetic_bound("xense_n1", pose, shift)
    n1_handle = GelEntityHandle(gel_entity=object(), spec=n1_spec.gel, mount_pose=pose)
    n1_mounted = MountedSensor(
        spec=n1_spec,
        mount=_StaticPoseMount(pose),
        handle=n1_handle,
        bound=n1_bound,
        force_resolution=(6, 10),
        name="n1",
    )
    n1_mounted.set_world_contacts(
        pose.to_world(np.array([[0.0, 0.008, 0.004]])),
        pose.to_world_vectors(np.array([[0.0, 0.0, -2.0]])),
    )
    n1_reading = n1_mounted.read()
    assert n1_reading.surface_force_map_n is not None
    assert n1_reading.surface_force_map_n.shape == (10, 6, 3)
    # Row force magnitude is preserved under the orthonormal surface frame rotation.
    assert np.allclose(
        np.linalg.norm(n1_reading.surface_force_map_n, axis=-1),
        np.linalg.norm(n1_reading.force_map_n, axis=-1),
        atol=1e-12,
    )


class _MockLink:
    def __init__(
        self, idx: int, pos: NDArray[np.float64], quat_wxyz: NDArray[np.float64]
    ) -> None:
        self.idx = idx
        self.idx_local = idx
        self._pos = pos
        self._quat = quat_wxyz

    def get_pos(self) -> NDArray[np.float64]:
        return self._pos

    def get_quat(self) -> NDArray[np.float64]:
        return self._quat


class _MockRobot:
    def __init__(self, links: dict[str, _MockLink]) -> None:
        self._links = links
        self.applied: list[
            tuple[NDArray[np.float64], NDArray[np.float64], list[int]]
        ] = []

    def get_link(self, name: str) -> _MockLink:
        return self._links[name]

    def apply_links_external_wrench(
        self,
        *,
        force: NDArray[np.float64],
        torque: NDArray[np.float64],
        links_idx_local: list[int],
    ) -> None:
        self.applied.append((force.copy(), torque.copy(), list(links_idx_local)))


class _MockBackend(ContactBackend):
    name = "mock"
    backend_id = "mock-backend"

    def __init__(self) -> None:
        self.handles: list[GelEntityHandle] = []
        self.prepared_bonds: list[tuple[GelEntityHandle, Any, Pose3D]] = []
        self.next_contacts: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []

    def substeps(self, spec: Any, dt_s: float) -> int:
        del spec, dt_s
        return 1

    def solver_options(
        self,
        spec: Any,
        dt_s: float,
        *,
        workspace: WorkspaceBounds | None = None,
        rigid_pairs: bool = False,
        rigid_integrator: Any = None,
    ) -> dict[str, Any]:
        del spec, dt_s, workspace, rigid_pairs, rigid_integrator
        return {}

    def rigid_material(self, role: RigidRole, **kwargs: Any) -> Any:
        return (role, kwargs)

    def spawn_gel(
        self,
        scene: Any,
        spec: Any,
        pose: Pose3D,
        *,
        patch: Any = None,
        scratch_dir: Path,
        visible: bool = True,
    ) -> GelEntityHandle:
        del scene, patch, scratch_dir, visible
        handle = GelEntityHandle(gel_entity=object(), spec=spec, mount_pose=pose)
        self.handles.append(handle)
        return handle

    def prepare_bond(
        self,
        handle: GelEntityHandle,
        pose_fn: Any,
        initial_pose: Pose3D,
    ) -> None:
        super().prepare_bond(handle, pose_fn, initial_pose)
        self.prepared_bonds.append((handle, pose_fn, initial_pose))

    def bind_gel(
        self,
        handle: GelEntityHandle,
        host_link: Any,
        mount_pose: Pose3D,
        markers_local: NDArray[np.floating],
        *,
        fixed: bool,
        patch: Any = None,
    ) -> BoundDiscretization:
        del host_link, fixed, patch
        mesh = make_gel_mesh(handle.spec)
        rest = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.intp)
        binding = MarkerBinding.from_surface(rest, faces, markers_local)
        pose_fn = handle.extra.get("pose_fn", lambda: mount_pose)
        return BoundDiscretization(
            rest_surface_m=rest,
            surface_faces=faces,
            marker_binding=binding,
            sample_world_surface=lambda: pose_fn().to_world(rest),
        )

    def sample_contacts(
        self, target_links: Any = None
    ) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
        del target_links
        return list(self.next_contacts)


def test_sensor_installer_dispatch_and_robot_feedback(tmp_path: Path) -> None:
    spec = get_sensor("gelsight_mini")
    finger_rot = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    offset = np.array([0.0, -0.001, 0.043])

    left_link = _MockLink(
        1, np.array([0.48, 0.02, 0.10]), np.array([1.0, 0.0, 0.0, 0.0])
    )
    right_link = _MockLink(
        2, np.array([0.48, -0.02, 0.10]), np.array([0.0, 0.0, 0.0, 1.0])
    )
    robot = _MockRobot({"left_finger": left_link, "right_finger": right_link})

    backend = _MockBackend()
    installer = SensorInstaller(scene=object(), backend=backend, scratch_dir=tmp_path)
    installer.add(
        spec,
        RobotLinkMount(robot, "left_finger", offset, finger_rot, side="left"),
    )
    installer.add(
        spec,
        RobotLinkMount(robot, "right_finger", offset, finger_rot, side="right"),
    )
    assert len(backend.prepared_bonds) == 2
    assert all(callable(item[1]) for item in backend.prepared_bonds)

    mounted = installer.finalize()
    assert list(mounted) == ["left", "right"]

    left_pt = np.array([[0.48, 0.015, 0.143]])
    left_frc = np.array([[0.0, 1.5, 0.0]])
    right_pt = np.array([[0.48, -0.015, 0.143]])
    right_frc = np.array([[0.0, -1.5, 0.0]])
    backend.next_contacts = [(left_pt, left_frc), (right_pt, right_frc)]

    installer.update_contacts()
    left_reading = mounted["left"].read()
    right_reading = mounted["right"].read()
    assert np.allclose(left_reading.wrench[:3], [0.0, 0.0, -1.5], atol=1e-12)
    assert np.allclose(right_reading.wrench[:3], [0.0, 0.0, -1.5], atol=1e-12)

    wrenches = installer.step_feedback()
    assert len(robot.applied) == 2
    assert np.allclose(wrenches["left"][:3], [0.0, 1.5, 0.0])
    assert np.allclose(
        wrenches["left"][3:],
        np.cross(left_pt[0] - left_link.get_pos(), left_frc[0]),
    )
    assert robot.applied[0][2] == [1]
    assert robot.applied[1][2] == [2]


def test_mpm_multi_handle_contact_partitioning() -> None:
    spec = get_sensor("gelsight_mini").gel
    backend = MpmLegacyBackend()
    left_pose = Pose3D(position=np.array([0.48, 0.02, 0.05]), rotation=np.eye(3))
    right_pose = Pose3D(position=np.array([0.48, -0.02, 0.05]), rotation=np.eye(3))
    backend._handles = [
        GelEntityHandle(gel_entity=object(), spec=spec, mount_pose=left_pose),
        GelEntityHandle(gel_entity=object(), spec=spec, mount_pose=right_pose),
    ]
    backend._pose_fns = [lambda: left_pose, lambda: right_pose]
    points = np.array(
        [
            [0.48, 0.012, 0.05],
            [0.48, -0.014, 0.05],
            [0.48, 0.005, 0.05],
        ]
    )
    forces = np.array([[0.0, 1.0, 0.0], [0.0, -2.0, 0.0], [0.1, 0.5, 0.0]])
    backend._recorder = SimpleNamespace(  # type: ignore[assignment]
        sample_contacts=lambda: (points.copy(), forces.copy())
    )

    (pts_l, frc_l), (pts_r, frc_r) = backend.sample_contacts()
    assert len(pts_l) == 2
    assert len(pts_r) == 1
    assert np.allclose(frc_l.sum(axis=0), [0.1, 1.5, 0.0])
    assert np.allclose(frc_r.sum(axis=0), [0.0, -2.0, 0.0])


def test_fixed_bench_mount_and_build_scene_helper() -> None:
    spec = get_sensor("gelsight_mini")
    mount = FixedBenchMount(spec.housing)
    assert mount.is_mobile is False
    assert np.allclose(mount.world_pose().position, np.zeros(3))
    assert np.allclose(mount.world_pose().rotation, np.eye(3))
    with pytest.raises(RuntimeError, match="prepare"):
        mount.host_link()

    rasterizer = SimpleNamespace(_context="gl_context")
    built = []
    scene = SimpleNamespace(
        _visualizer=SimpleNamespace(_rasterizer=rasterizer),
        build=lambda: built.append(rasterizer._context),
    )
    build_scene(scene, capture_camera=False)
    assert built == [None]

    rasterizer._context = "gl_context"
    build_scene(scene, capture_camera=True)
    assert built == [None, "gl_context"]
