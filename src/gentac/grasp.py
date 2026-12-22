"""Grasp, lift, hold and release a free block with two Franka tactile pads."""

import json
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import genesis as gs
import numpy as np

from .bench import STEP_S, _smooth_ramp, build_scene
from .contact import contact_metadata, contact_series
from .indentation import _save_run
from .markers import bind_markers, bind_surface_markers
from .presets import get_sensor
from .progress import progress
from .sap import SAP_ITERATIONS, SUBSTEPS
from .sensor import ContactPatch, make_gel_mesh
from .tactile_camera import CameraSpec

_ROBOT_ASSET = "xml/franka_emika_panda/panda_no_tendon.xml"
_FINGERS = ("left_finger", "right_finger")
_SIDES = ("left", "right")
_FINGER_OFFSET = np.array([0.0, -0.001, 0.043])
# Pad axes in the authored finger frames, with +Z into the grip gap.
_FINGER_ROTATION = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
_OPEN_M = 0.024
_APPROACH_M = 0.012
_PHASE_END = {
    "approach": 0.10,
    "close": 0.30,
    "lift": 0.56,
    "hold": 0.70,
    "release": 0.84,
}
_BLOCK_SIZE_M = (0.022, 0.031, 0.038)
_BLOCK_CENTER_M = (0.48, 0.0, _BLOCK_SIZE_M[2] / 2)
_BLOCK_DENSITY = 350.0
_OBJECT_COUP_SOFTNESS_M = 0.0003
_GRASP_HYDROELASTIC_MODULUS_PA = 35_000.0
_JOINT_START = np.array([0.0, 0.3, 0.0, -2.1, 0.0, 2.4, 0.7854, _OPEN_M, _OPEN_M])
_HAND_QUAT = (0.0, 1.0, 0.0, 0.0)


def _numpy(tensor):
    return tensor.detach().cpu().numpy().copy()


def _pose(link):
    return _numpy(link.get_pos()), gs.utils.geom.quat_to_R(_numpy(link.get_quat()))


def _bond_offset(housing, finger_offset=_FINGER_OFFSET):
    return np.asarray(finger_offset, dtype=float) + (
        _FINGER_ROTATION[:, 2] * housing.plate_depth_m
    )


def _sensor_pose(link, offset):
    position, rotation = _pose(link)
    return position + rotation @ offset, rotation @ _FINGER_ROTATION


def _weld_plate_inertia(finger, center, size, density):
    # The Panda MJCF has explicit, axis-aligned inertials: geometry density alone
    # would not change the rigid link. Combine both bodies about the new COM.
    inertial = finger.find("inertial")
    m0 = float(inertial.attrib["mass"])
    m1 = float(np.prod(size) * density)
    origin = np.fromstring(inertial.attrib["pos"], sep=" ")
    tensor = np.diag(np.fromstring(inertial.attrib.pop("diaginertia"), sep=" "))
    squared = np.square(size)
    tensor += np.diag((squared.sum() - squared) * (m1 / 12))
    delta = center - origin
    tensor += (
        m0 * m1 / (m0 + m1) * ((delta @ delta) * np.eye(3) - np.outer(delta, delta))
    )
    inertial.set("mass", str(m0 + m1))
    inertial.set("pos", " ".join(map(str, origin + delta * m1 / (m0 + m1))))
    inertial.set(
        "fullinertia",
        " ".join(map(str, tensor[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]])),
    )


def _robot_asset(directory, gel, housing, finger_offset=_FINGER_OFFSET):
    asset = Path(gs.__file__).parent / "assets" / _ROBOT_ASSET
    model = ElementTree.parse(asset)
    model.getroot().find("compiler").set("meshdir", str(asset.parent / "assets"))
    base_offset = np.asarray(finger_offset, dtype=float)
    width, length, _ = housing.size_m(gel)
    thickness = min(housing.thickness_m, 0.006)
    for name in _FINGERS:
        finger = model.getroot().find(f".//body[@name='{name}']")
        # The compact carrier is fixed in the authored finger link frame.
        center = base_offset.copy()
        center[1] += thickness / 2
        center[2] += housing.center_y_m
        ElementTree.SubElement(
            finger,
            "geom",
            type="box",
            size=f"{width / 2} {thickness / 2} {length / 2}",
            pos=" ".join(map(str, center)),
            rgba="0.24 0.29 0.38 1",
            contype="0",
            conaffinity="0",
            group="2",
            mass="0",
        )
        if housing.plate:
            # Welded geometries share the existing finger's rigid body and pose.
            x, y, t = housing.plate.size_m(gel)
            plate_center = base_offset + _FINGER_ROTATION[:, 2] * (t / 2)
            _weld_plate_inertia(
                finger, plate_center, (x, t, y), housing.plate.density_kg_m3
            )
            ElementTree.SubElement(
                finger,
                "geom",
                name=f"{name}_acrylic_plate",
                type="box",
                size=f"{x / 2} {t / 2} {y / 2}",
                pos=" ".join(map(str, plate_center)),
                rgba="0.58 0.76 0.86 1",
                contype="0",
                conaffinity="0",
                group="2",
                density=str(housing.plate.density_kg_m3),
            )
    path = directory / "franka_tactile.xml"
    model.write(path, encoding="unicode")
    return path, thickness


def _add_robot(scene, path):
    return scene.add_entity(
        gs.morphs.MJCF(file=str(path), collision=False),
        material=gs.materials.Rigid(needs_coup=False, gravity_compensation=1.0),
        name="franka",
    )


def _plan(path, elevations, object_center, offset, opening):
    scene = gs.Scene(show_viewer=False, renderer=None)
    try:
        robot = _add_robot(scene, path)
        build_scene(scene, capture_camera=False)
        hand = robot.get_link("hand")
        hand_z = object_center[2] + 0.0584 + _FINGER_OFFSET[2]
        waypoints = {}
        seed = _JOINT_START
        for elevation in elevations:
            seed, error = robot.inverse_kinematics(
                hand,
                pos=[*object_center[:2], hand_z + elevation],
                quat=_HAND_QUAT,
                init_qpos=seed,
                max_samples=4,
                max_solver_iters=100,
                return_error=True,
            )
            if np.linalg.norm(_numpy(error)) > 1e-3:
                raise RuntimeError("Franka could not reach the grasp waypoint")
            waypoint = _numpy(seed)
            waypoint[-2:] = opening
            waypoints[elevation] = waypoint
        robot.set_qpos(waypoints[_APPROACH_M])
        poses = [_sensor_pose(robot.get_link(name), offset) for name in _FINGERS]
        return waypoints, poses
    finally:
        scene.destroy()


def _sample_fem(scene, gels, object_link):
    """Read last-substep SAP contact points and separate them by FEM element."""
    handler = scene.sim.coupler.rigid_fem_contact
    count = int(handler.n_contact_pairs[None])
    if count > handler.max_contact_pairs:
        raise RuntimeError("SAP contact buffer overflow")
    if not count:
        return [(np.empty((0, 3)), np.empty((0, 3))) for _ in gels]
    pairs = handler.contact_pairs
    basis = np.stack(
        [
            axis.to_numpy()[:count]
            for axis in (pairs.tangent0, pairs.tangent1, pairs.normal)
        ],
        axis=2,
    )
    impulses = np.einsum("nij,nj->ni", basis, pairs.sap_info.gamma.to_numpy()[:count])
    forces = impulses / (STEP_S / SUBSTEPS)
    positions = pairs.contact_pos.to_numpy()[:count]
    elements = pairs.geom_idx0.to_numpy()[:count]
    target = (
        True
        if object_link is None
        else pairs.link_idx.to_numpy()[:count] == object_link.idx
    )
    result = []
    for gel in gels:
        mask = (
            target
            & (elements >= gel.el_start)
            & (elements < gel.el_start + gel.n_elements)
        )
        result.append((positions[mask], forces[mask]))
    return result


def _add_fem(scene, spec, mesh_path, position, rotation, quaternion, modulus):
    gel = scene.add_entity(
        gs.morphs.Mesh(
            file=str(mesh_path),
            pos=tuple(position),
            quat=tuple(quaternion),
            nobisect=False,
            maxvolume=spec.volume_m3 / ((spec.surface_grid - 1) ** 2 * 12),
            decimate=False,
            convexify=False,
        ),
        material=gs.materials.FEM.Elastic(
            E=spec.young_pa,
            nu=spec.poisson,
            rho=spec.density,
            friction_mu=spec.friction,
            model=spec.model,
            hydroelastic_modulus=modulus,
        ),
        surface=gs.surfaces.Default(color=spec.exterior_rgba, smooth=True),
    )

    # Genesis rotates an FEM morph around its vertex centroid. Move the
    # centroid as well so the pad instead rotates around its bonded origin.
    centroid = _numpy(gel.init_positions).mean(axis=0) - position
    correction = rotation @ centroid - centroid
    gel.init_positions += gel.init_positions.new_tensor(correction)
    return gel


def _grasp_scene(
    backend,
    spec,
    lift_m,
    capture_camera,
    object_size,
    *,
    rigid_pairs=False,
    sap_iterations=SAP_ITERATIONS,
    pcg_iterations=100,
    rigid_integrator=None,
    vis_options=None,
    viewer_options=None,
):
    if backend == "fem":
        substeps = SUBSTEPS
        solver_options = {
            "fem_options": gs.options.FEMOptions(
                use_implicit_solver=True,
                enable_vertex_constraints=True,
                damping_alpha=2.0,
                damping_beta=0.005,
            ),
            "coupler_options": gs.options.SAPCouplerOptions(
                enable_rigid_fem_contact=True,
                enable_fem_self_tet_contact=False,
                rigid_floor_contact_type="vert",
                fem_floor_contact_type="none",
                rigid_rigid_contact_type="tet" if rigid_pairs else "none",
                sap_taud=0.001,
                n_sap_iterations=sap_iterations,
                n_pcg_iterations=pcg_iterations,
                sap_convergence_atol=1e-14,
                pcg_threshold=1e-14,
            ),
        }
    else:
        from .mpm import mpm_options, mpm_substeps

        substeps = mpm_substeps(spec)
        extra_y = max(0.0, (object_size[1] - _BLOCK_SIZE_M[1]) / 2)
        extra_z = (object_size[2] - _BLOCK_SIZE_M[2]) / 2
        solver_options = {
            "mpm_options": mpm_options(
                spec,
                lower_bound=(0.459, -0.033 - extra_y, -0.007 + min(0, extra_z)),
                upper_bound=(
                    0.501,
                    0.033 + extra_y,
                    0.041 + max(0, extra_z) + max(lift_m, _APPROACH_M),
                ),
            ),
            "coupler_options": gs.options.LegacyCouplerOptions(rigid_mpm=True),
        }
    if rigid_integrator is not None:
        solver_options["rigid_options"] = gs.options.RigidOptions(
            integrator=rigid_integrator
        )
    scene = gs.Scene(
        show_viewer=viewer_options is not None,
        viewer_options=viewer_options,
        renderer=gs.renderers.Rasterizer() if capture_camera else None,
        vis_options=vis_options
        or gs.options.VisOptions(shadow=False, ambient_light=(0.35, 0.35, 0.35)),
        sim_options=gs.options.SimOptions(dt=STEP_S, substeps=substeps),
        **solver_options,
    )
    return scene, substeps


def _configure_robot(robot, start):
    robot.set_qpos(start)
    arm = [robot.get_joint(f"joint{index}").dofs_idx_local[0] for index in range(1, 8)]
    fingers = [
        robot.get_joint(f"finger_joint{index}").dofs_idx_local[0] for index in (1, 2)
    ]
    robot.set_dofs_kp([4500, 4500, 3500, 3500, 2000, 1500, 1200], arm)
    robot.set_dofs_kv([450, 450, 350, 350, 200, 150, 120], arm)
    robot.set_dofs_kp([2000, 2000], fingers)
    robot.set_dofs_kv([20, 20], fingers)
    robot.set_dofs_force_range([-12, -12], [12, 12], fingers)
    return arm, fingers


def _setup_sensor(
    backend, entity, spec, link, pose, marks, patch=None, *, bind_vertices=True
):
    if backend == "fem":
        position, rotation = pose
        local = (_numpy(entity.get_state().pos).reshape(-1, 3) - position) @ rotation
        if bind_vertices:
            indices = np.flatnonzero(np.isclose(local[:, 2], 0.0, atol=1e-8)).astype(
                np.int32
            )
            if not len(indices):
                raise RuntimeError(
                    "The finger gel has no FEM vertices on the bonded face"
                )
            entity.set_vertex_constraints(indices, link=link)
        tets = _numpy(entity.get_el2v())
        faces, _, _ = bind_markers(local, tets, np.empty((0, 3)))
        vertices, remap = np.unique(faces, return_inverse=True)
        rest, faces = local[vertices], remap.reshape(faces.shape)

        def sample_positions():
            world = _numpy(entity.get_state().pos).reshape(-1, 3)
            return world[vertices], world
    else:
        from .mpm import _particles, bind_gel

        tracker = bind_gel(
            entity, spec, link, position=pose[0], rotation=pose[1], patch=patch
        )
        rest, faces = tracker.rest, tracker.faces
        tets = None

        def sample_positions():
            return tracker.positions(entity), _particles(entity)

    marker_faces, weights = bind_surface_markers(rest, faces, marks)
    return rest, faces, marker_faces, weights, sample_positions, tets


def _motion_segments(motion, steps, lift_m, compression_m, thickness_m):
    """Resolve timed commands into total step count and segment endpoints."""
    if motion is None:
        return steps, None, lift_m
    if not motion or any(not isinstance(command, dict) for command in motion):
        raise ValueError("Grasp motion must contain action mappings")
    phases = []
    first_action = motion[0].get("action")
    if first_action != "approach":
        phases.append(("approach", 0, max(1, round(0.10 * steps)), 0.0))
    end = phases[-1][2] if phases else 0
    duration_s = end * STEP_S
    parameters = {
        "approach": set(),
        "close": {"compression_mm"},
        "hold": set(),
        "lift": {"height_mm"},
        "open": set(),
    }
    for command in motion:
        action = command.get("action")
        if not isinstance(action, str) or action not in parameters:
            raise ValueError(f"Unknown grasp action {action!r}")
        extra = command.keys() - {"action", "duration_s"} - parameters[action]
        if extra:
            raise ValueError(f"Unknown settings for grasp action {action!r}: {extra}")
        if action == "approach" and phases:
            raise ValueError("Grasp approach must be the first action")
        duration = command.get("duration_s")
        if (
            not isinstance(duration, (float, int))
            or not np.isfinite(duration)
            or duration < STEP_S
        ):
            raise ValueError(f"Grasp action duration must be at least {STEP_S:g} s")
        duration_s += duration
        next_end = round(duration_s / STEP_S)
        value = 0.0
        if action == "close":
            value = float(command.get("compression_mm", compression_m * 1000)) / 1000
            if not 0 < value < thickness_m:
                raise ValueError("Grasp compression must be below the gel thickness")
        elif action == "lift":
            value = float(command.get("height_mm", lift_m * 1000)) / 1000
            if not 0 < value <= 0.07:
                raise ValueError("Grasp lift must be positive and at most 70 mm")
        phases.append((action, end, next_end, value))
        end = next_end
    return end, phases, max((p[3] for p in phases if p[0] == "lift"), default=0.0)


def _robot_mesh(robot):
    vertices, faces, links, colors = [], [], [], []
    vertex_offset = 0
    for geom in robot.vgeoms:
        rotation = gs.utils.geom.quat_to_R(geom.init_quat)
        vertex = geom.init_vverts @ rotation.T + geom.init_pos
        face = geom.init_vfaces
        texture = geom.surface.get_rgba()
        rgba = getattr(texture, "color", (0.72, 0.74, 0.77, 1.0))
        if len(rgba) == 3:
            rgba = (*rgba, 1.0)
        vertices.append(vertex)
        faces.append(face + vertex_offset)
        links.append(np.full(len(face), geom.link.idx_local, dtype=np.int32))
        colors.append(np.broadcast_to(rgba, (len(face), 4)))
        vertex_offset += len(vertex)
    return {
        "robot_link_names": np.asarray([link.name for link in robot.links]),
        "robot_mesh_vertices_m": np.concatenate(vertices),
        "robot_mesh_faces": np.concatenate(faces),
        "robot_mesh_face_link": np.concatenate(links),
        "robot_mesh_face_rgba": np.concatenate(colors),
    }


def _default_targets(step, steps, waypoints, lift_m, opening, closed):
    start, grasp, raised = (
        waypoints[elevation] for elevation in (_APPROACH_M, 0.0, lift_m)
    )
    fraction = step / steps
    approach = _smooth_ramp(fraction / _PHASE_END["approach"])
    close = _smooth_ramp((fraction - _PHASE_END["approach"]) / 0.20)
    close -= _smooth_ramp((fraction - _PHASE_END["hold"]) / 0.14)
    lift = _smooth_ramp((fraction - 0.35) / 0.21)
    target = start[:7] + approach * (grasp[:7] - start[:7])
    target += lift * (raised[:7] - grasp[:7])
    phase = next(
        (
            name
            for name, end in (
                ("approach", 0.10),
                ("close", 0.30),
                ("hold_before_lift", 0.35),
                ("lift", 0.56),
                ("hold", 0.70),
                ("open", 0.84),
            )
            if step <= round(end * steps)
        ),
        "settle",
    )
    return target, opening + close * (closed - opening), phase


def _timed_targets(phases, waypoints, opening, uncompressed):
    arm = waypoints[_APPROACH_M][:7]
    fingers = opening
    yield arm, fingers, phases[0][0]
    for action, start, end, value in phases:
        target_arm = arm
        target_fingers = fingers
        if action == "approach":
            target_arm = waypoints[0.0][:7]
        elif action == "close":
            target_fingers = uncompressed - value
        elif action == "lift":
            target_arm = waypoints[value][:7]
        elif action == "open":
            target_fingers = opening
        for index in range(1, end - start + 1):
            fraction = _smooth_ramp(index / (end - start))
            yield (
                arm + fraction * (target_arm - arm),
                fingers + fraction * (target_fingers - fingers),
                action,
            )
        arm, fingers = target_arm, target_fingers


def _simulate(
    backend,
    preset,
    steps,
    save_every,
    lift_m,
    compression_m,
    modulus,
    capture_camera,
    phases,
    object_size,
    object_mass,
    patch,
):
    spec = preset.gel
    marks = preset.markers.positions(spec)
    with TemporaryDirectory(prefix="gentac-grasp-") as scratch:
        directory = Path(scratch)
        robot_path, carrier_thickness = _robot_asset(directory, spec, preset.housing)
        offset = _bond_offset(preset.housing)
        extra_opening = max(0.0, (object_size[1] - _BLOCK_SIZE_M[1]) / 2)
        opening = _OPEN_M + preset.housing.plate_depth_m + extra_opening
        uncompressed = object_size[1] / 2 - offset[1] + spec.size_m[2]
        compressions = (
            [value for action, _, _, value in phases if action == "close"]
            if phases is not None
            else [compression_m]
        )
        if opening > 0.04 or any(
            not 0 <= uncompressed - value < opening for value in compressions
        ):
            raise ValueError("Object width and compression exceed Franka finger travel")
        center = (*_BLOCK_CENTER_M[:2], object_size[2] / 2)
        lifts = [p[3] for p in phases if p[0] == "lift"] if phases else [lift_m]
        elevations = dict.fromkeys((_APPROACH_M, 0.0, *lifts))
        waypoints, poses = _plan(robot_path, elevations, center, offset, opening)
        scene, substeps = _grasp_scene(
            backend, spec, lift_m, capture_camera, object_size
        )
        try:
            if backend == "fem":
                backend_info = {
                    "sap_iterations": SAP_ITERATIONS,
                    "model": spec.model,
                    "hydroelastic_modulus_pa": modulus,
                    "gel_gravity_m_s2": scene.options.sim.gravity,
                    "bond": "Hard FEM vertex constraints on the finger link",
                }
            else:
                from .mpm import BOND_STIFFNESS_N_M, _model

                options = scene.options.mpm
                backend_info = {
                    "model": _model(spec),
                    "gel_gravity_m_s2": options.gravity,
                    "particle_spacing_m": options.particle_size,
                    "grid_spacing_m": 1 / options.grid_density,
                    "grid_bounds_m": (options.lower_bound, options.upper_bound),
                    "bond": "Basal particles linked to the finger by springs",
                    "bond_stiffness_n_m": BOND_STIFFNESS_N_M,
                    "rigid_contact_softness_m": _OBJECT_COUP_SOFTNESS_M,
                }
            backend_info.update(
                young_pa=spec.young_pa,
                poisson=spec.poisson,
                density_kg_m3=spec.density,
                surface_grid=spec.surface_grid,
                refine_levels=patch.levels,
                refine_scope="full_surface",
                gel_friction=spec.friction,
                rigid_coupling_friction=spec.friction,
            )
            robot = _add_robot(scene, robot_path)
            scene.add_entity(
                gs.morphs.Plane(),
                material=gs.materials.Rigid(
                    friction=0.35, coup_friction=0.35, needs_coup=False
                ),
                name="support",
            )
            block = scene.add_entity(
                gs.morphs.Box(size=object_size, pos=center),
                material=gs.materials.Rigid(
                    rho=object_mass / float(np.prod(object_size)),
                    friction=0.4,
                    coup_friction=spec.friction,
                    coup_softness=_OBJECT_COUP_SOFTNESS_M,
                    sdf_cell_size=0.001,
                ),
                surface=gs.surfaces.Default(color=(0.95, 0.47, 0.16, 1.0)),
                name="free_test_block",
            )
            mesh_path = directory / "gel.obj"
            gels = []
            if backend == "fem":
                make_gel_mesh(spec, patch).export(mesh_path)
            else:
                from .mpm import add_gel, install_contact_recorder

                recorder = install_contact_recorder(scene)
            for position, rotation in poses:
                quaternion = gs.utils.geom.R_to_quat(rotation.astype(float))
                if backend == "fem":
                    gel = _add_fem(
                        scene, spec, mesh_path, position, rotation, quaternion, modulus
                    )
                else:
                    gel = add_gel(
                        scene,
                        spec,
                        mesh_path,
                        position=tuple(position),
                        quaternion=tuple(quaternion),
                    )
                gels.append(gel)
            camera = None
            if capture_camera:
                camera = scene.add_camera(
                    res=(800, 640),
                    pos=(0.63, -0.22, 0.15),
                    lookat=(0.47, 0.0, 0.055),
                    fov=43,
                    near=0.01,
                    far=3.0,
                    GUI=False,
                )
            build_scene(scene, capture_camera=capture_camera)
            arm, finger_dofs = _configure_robot(robot, waypoints[_APPROACH_M])
            robot_mesh = _robot_mesh(robot)
            fingers = [robot.get_link(name) for name in _FINGERS]
            tracks = [
                _setup_sensor(backend, gel, spec, link, pose, marks, patch=patch)
                for gel, link, pose in zip(gels, fingers, poses, strict=True)
            ]
            if backend == "mpm":
                recorder.track_link(block.base_link)

            shared, finger_frames = [], [[], []]
            camera_frames = []
            empty = np.empty((0, 3))
            contacts = [(empty, empty), (empty, empty)]
            if phases is None:
                phase_samples = {round(edge * steps) for edge in _PHASE_END.values()}
                targets = (
                    _default_targets(
                        step,
                        steps,
                        waypoints,
                        lift_m,
                        opening,
                        uncompressed - compression_m,
                    )
                    for step in range(steps + 1)
                )
            else:
                phase_samples = {end for _, _, end, _ in phases}
                targets = _timed_targets(phases, waypoints, opening, uncompressed)
            for step, (target, finger_target, phase) in enumerate(
                progress(
                    targets,
                    total=steps + 1,
                    desc="Franka grasp",
                    phase=lambda item: item[2],
                )
            ):
                feedback = np.zeros((2, 6))
                if step:
                    robot.control_dofs_position(target, arm)
                    robot.control_dofs_position([finger_target] * 2, finger_dofs)
                    # The pose-following bond APIs are kinematic. Transfer the
                    # measured gel contact wrench back to each finger link.
                    for sample, finger, (points, forces) in zip(
                        feedback, fingers, contacts, strict=True
                    ):
                        if len(points):
                            pivot = _numpy(finger.get_pos())
                            sample[:3] = forces.sum(axis=0)
                            sample[3:] = np.cross(points - pivot, forces).sum(axis=0)
                            robot.apply_links_external_wrench(
                                force=sample[None, :3],
                                torque=sample[None, 3:],
                                links_idx_local=[finger.idx_local],
                            )
                    scene.step()
                    if backend == "fem":
                        contacts = _sample_fem(scene, gels, block.base_link)
                    else:
                        points, forces = recorder.sample_contacts()
                        left, right = [
                            _sensor_pose(finger, offset)[0] for finger in fingers
                        ]
                        mask = (points - (left + right) / 2) @ (left - right) >= 0
                        contacts = [
                            (points[mask], forces[mask]),
                            (points[~mask], forces[~mask]),
                        ]
                if step % save_every and step not in phase_samples and step != steps:
                    continue
                shared.append(
                    (
                        step,
                        _numpy(block.get_pos()),
                        _numpy(block.get_quat()),
                        _numpy(robot.get_qpos()),
                        feedback,
                        phase,
                        _numpy(robot.get_links_pos()),
                        _numpy(robot.get_links_quat()),
                    )
                )
                if camera is not None:
                    camera_frames.append(np.asarray(camera.render(rgb=True)[0]).copy())
                for finger, frames, track, (points, forces) in zip(
                    fingers, finger_frames, tracks, contacts, strict=True
                ):
                    origin, rotation = _sensor_pose(finger, offset)
                    surface, backend_world = track[4]()
                    frames.append(
                        (
                            origin,
                            rotation,
                            (surface - origin) @ rotation,
                            (points - origin) @ rotation,
                            forces @ rotation,
                            (backend_world - origin) @ rotation,
                        )
                    )
        finally:
            scene.destroy()

    (
        step,
        block_positions,
        block_quaternions,
        qpos,
        feedback,
        phase,
        link_pos,
        link_quat,
    ) = map(np.stack, zip(*shared, strict=True))
    state = {
        "step": step,
        "time_s": step * STEP_S,
        "object_xyz_m": block_positions,
        "object_quat_wxyz": block_quaternions,
        "robot_qpos": qpos,
        "applied_finger_wrench_world": feedback,
        "phase": phase,
        "robot_link_xyz_m": link_pos,
        "robot_link_quat_wxyz": link_quat,
        **robot_mesh,
    }
    if camera_frames:
        state["camera_rgb"] = np.stack(camera_frames)
    return (
        state,
        finger_frames,
        [(*track[:4], track[5]) for track in tracks],
        carrier_thickness,
        substeps,
        backend_info,
    )


def _save_fingers(
    stage,
    report,
    state,
    frames,
    tracks,
    preset,
    carrier_thickness,
    substeps,
    backend_info,
    hold,
    force_resolution=(32, 24),
    reference_m=(0.0, 0.0, 0.0),
    optics=None,
    tactile_camera=False,
    contact_source=None,
):
    sensor = report["sensor"]
    if contact_source is None:
        contact_source = (
            "SAP rigid-FEM impulses on the gel"
            if report["backend"] == "genesis-fem-sap"
            else "Legacy MPM grid-rigid impulses assigned by side of the gripper midplane"
        )
    steps, save_every = report["steps"], report["save_every"]
    for side, link, history, track in zip(
        _SIDES, _FINGERS, frames, tracks, strict=True
    ):
        origin, rotation, surfaces, points, forces, backend_positions = zip(
            *history, strict=True
        )
        rest, faces, marker_faces, weights, tets = track
        surface = np.stack(surfaces)
        backend_positions = np.stack(backend_positions)
        marker_xyz = np.einsum("fkvi,kv->fki", surface[:, marker_faces], weights)
        marker_rest = np.einsum("kvi,kv->ki", rest[marker_faces], weights)
        if not np.isfinite(surface).all() or not np.isfinite(backend_positions).all():
            raise RuntimeError(f"{side} gel returned nonfinite surface coordinates")
        offsets = np.r_[0, np.cumsum([len(sample) for sample in points])]
        contact_points = np.concatenate(points)
        contact_forces = np.concatenate(forces)
        loads = contact_series(
            contact_points,
            contact_forces,
            offsets,
            preset.gel.size_m,
            force_resolution,
            reference_m,
        )
        sensor_report = {
            "backend": report["backend"],
            "frame": "sensor",
            "step_s": STEP_S,
            "steps": steps,
            "save_every": save_every,
            "gel_volume_m3": preset.gel.volume_m3,
            "sensor": sensor,
            "preset_reference": preset.reference,
            **(
                {"preset_assumptions": preset.model_notes} if preset.model_notes else {}
            ),
            "plate": preset.housing.plate.metadata(preset.gel)
            if preset.housing.plate
            else None,
            "bond_target": "plate" if preset.housing.plate else "housing",
            "housing": {
                "center_m": (
                    0.0,
                    preset.housing.center_y_m,
                    -carrier_thickness / 2 - preset.housing.plate_depth_m,
                ),
                "size_m": (
                    *preset.housing.size_m(preset.gel)[:2],
                    carrier_thickness,
                ),
            },
            "mechanics": backend_info,
            "mount": {
                "parent": link,
                "translation_m": _bond_offset(preset.housing).tolist(),
                "housing_front_translation_m": _FINGER_OFFSET.tolist(),
                "rotation_matrix": _FINGER_ROTATION.tolist(),
            },
            "gel": asdict(preset.gel),
            "marker_layout": asdict(preset.markers),
            "contact": {
                "source": contact_source,
                "substep_s": STEP_S / substeps,
                **contact_metadata(
                    loads["contact_wrench"], force_resolution, reference_m
                ),
            },
        }
        arrays = dict(
            step=state["step"],
            time_s=state["time_s"],
            phase=state["phase"],
            backend_xyz_m=backend_positions,
            surface_rest_m=rest,
            surface_xyz_m=surface,
            surface_faces=faces,
            marker_id=np.arange(len(marker_rest)),
            marker_rest_m=marker_rest,
            marker_xyz_m=marker_xyz,
            marker_disp_m=marker_xyz - marker_rest,
            contact_offsets=offsets,
            contact_points_m=contact_points,
            contact_forces_n=contact_forces,
            wrench_reference_m=reference_m,
            sensor_world_xyz_m=np.stack(origin),
            sensor_world_rotation=np.stack(rotation),
            **loads,
        )
        if tets is not None:
            arrays["backend_tets"] = tets
        _save_run(
            stage / side,
            arrays,
            sensor_report,
            (optics or preset.camera) if tactile_camera else None,
            False,
        )
        report["sensors"][side] = {
            "peak_compression_n": sensor_report["contact"]["peak_compression_n"],
            "max_marker_displacement_m": float(
                np.linalg.norm(arrays["marker_disp_m"], axis=-1).max()
            ),
            "minimum_hold_compression_n": float(
                np.min(-loads["contact_wrench"][hold, 2])
            )
            if hold.any()
            else None,
            "final_compression_n": float(-loads["contact_wrench"][-1, 2]),
        }


def run(
    output: Path,
    *,
    backend: str = "fem",
    sensor: str = "gelsight_mini",
    steps: int = 410,
    surface_grid: int | None = None,
    refine_levels: int | None = None,
    save_every: int = 10,
    lift_m: float = 0.045,
    compression_m: float | None = None,
    hydroelastic_modulus_pa: float | None = None,
    capture_camera: bool = False,
    tactile_camera: bool = True,
    optics: CameraSpec | None = None,
    force_resolution: tuple[int, int] = (32, 24),
    reference_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    overwrite: bool = False,
    motion: list[dict] | None = None,
    size_mm: tuple[float, float, float] | None = None,
    mass_kg: float | None = None,
    offline: bool = False,
) -> dict:
    """Save synchronized Franka, object, and both sensor trajectories.

    A timed motion supplies action dictionaries with durations in seconds and
    optional close compression or lift height in millimetres. With no motion,
    the original approach, grasp, lift and release timing is used.
    """
    preset = get_sensor(sensor)
    if offline:
        capture_camera = False
        tactile_camera = False
    if (
        tactile_camera
        and optics
        and optics.profile in ("raster", "pathtrace")
        and optics.plate != preset.housing.plate
    ):
        raise ValueError("Physical and optical support plates must match")
    if surface_grid is not None:
        if surface_grid < 3:
            raise ValueError("Use at least three nodes per gel surface axis")
        preset = replace(preset, gel=replace(preset.gel, surface_grid=surface_grid))
    if refine_levels is None:
        refine_levels = preset.bench_refine_levels
    patch = ContactPatch.full_surface(preset.gel, refine_levels)
    if backend not in ("fem", "mpm"):
        raise ValueError("Choose fem or mpm")
    if len(force_resolution) != 2 or any(
        not isinstance(n, int) or n < 1 for n in force_resolution
    ):
        raise ValueError("Force map width and height must be positive integers")
    if np.shape(reference_m) != (3,) or not np.isfinite(reference_m).all():
        raise ValueError("Wrench reference must be a finite 3D point")
    if steps < 4 or save_every < 1:
        raise ValueError("Use at least four steps and a positive save interval")
    if compression_m is None:
        compression_m = preset.gel.size_m[2] * (0.20 if backend == "fem" else 0.30)
    if backend == "mpm" and hydroelastic_modulus_pa is not None:
        raise ValueError("Hydroelastic modulus is specific to FEM + SAP")
    if hydroelastic_modulus_pa is None:
        hydroelastic_modulus_pa = _GRASP_HYDROELASTIC_MODULUS_PA
    if not np.isfinite((lift_m, compression_m, hydroelastic_modulus_pa)).all():
        raise ValueError("Travel and modulus must be finite")
    if not (
        0 < lift_m <= 0.07
        and 0 < compression_m < preset.gel.size_m[2]
        and hydroelastic_modulus_pa > 0
    ):
        raise ValueError(
            "Use a positive lift up to 70 mm, compression below the gel thickness and a positive modulus"
        )
    object_size = _BLOCK_SIZE_M
    if size_mm is not None:
        size = np.asarray(size_mm, dtype=float)
        if size.shape != (3,) or not np.isfinite(size).all() or (size <= 0).any():
            raise ValueError(
                "Use three positive finite object dimensions in millimetres"
            )
        object_size = tuple(size / 1000)
    object_mass = (
        float(np.prod(object_size) * _BLOCK_DENSITY) if mass_kg is None else mass_kg
    )
    if not np.isfinite(object_mass) or object_mass <= 0:
        raise ValueError("Object mass must be positive and finite")
    steps, phases, lift_m = _motion_segments(
        motion, steps, lift_m, compression_m, preset.gel.size_m[2]
    )
    if output.exists() and not output.is_dir():
        raise NotADirectoryError(output)
    if output.exists() and not overwrite:
        raise FileExistsError(f"{output} already exists; use --overwrite to reuse it")
    if not gs._initialized:
        gs.init(backend=gs.cpu, precision="64", logging_level="warning")
    state, frames, tracks, carrier_thickness, substeps, backend_info = _simulate(
        backend,
        preset,
        steps,
        save_every,
        lift_m,
        compression_m,
        hydroelastic_modulus_pa,
        capture_camera,
        phases,
        object_size,
        object_mass,
        patch,
    )
    if not all(
        np.isfinite(value).all() for value in state.values() if value.dtype.kind != "U"
    ):
        raise RuntimeError("Franka grasp produced nonfinite state")
    height = state["object_xyz_m"][:, 2]
    if phases is None:
        hold = (state["step"] >= round(_PHASE_END["lift"] * steps)) & (
            state["step"] <= round(_PHASE_END["hold"] * steps)
        )
    else:
        hold = np.zeros(len(state["step"]), dtype=bool)
        holding_after_lift = False
        for action, start, end, _ in phases:
            if action == "lift":
                holding_after_lift = True
            elif action == "open":
                holding_after_lift = False
            elif action == "hold" and holding_after_lift:
                hold |= (state["step"] >= start) & (state["step"] <= end)
    hold_rise = float(np.min(height[hold]) - height[0]) if hold.any() else None
    object_rotation = gs.utils.geom.quat_to_R(state["object_quat_wxyz"])
    clearance = height - np.abs(object_rotation[:, 2, :]) @ (np.array(object_size) / 2)
    state["object_floor_clearance_m"] = clearance
    force_threshold = 0.05 * object_mass * 9.81
    minimum_clearance = min(0.004, 0.2 * lift_m)
    hold_count = int(hold.sum())
    hold_clearance = float(clearance[hold].min()) if hold_count else None
    peak_compression = compression_m
    if phases is not None:
        peak_compression = max(
            (value for action, _, _, value in phases if action == "close"),
            default=0.0,
        )
    report = {
        "scenario": "franka_grasp",
        "robot_asset": _ROBOT_ASSET,
        "backend": "genesis-fem-sap" if backend == "fem" else "genesis-mpm-legacy",
        "sensor": sensor,
        "steps": steps,
        "save_every": save_every,
        "step_s": STEP_S,
        "substep_s": STEP_S / substeps,
        "mechanics": backend_info,
        "object_size_m": object_size,
        "object_mass_kg": object_mass,
        "lift_target_m": lift_m,
        "maximum_object_rise_m": float(height.max() - height[0]),
        "minimum_hold_rise_m": hold_rise,
        "minimum_hold_clearance_m": hold_clearance,
        "hold_sample_count": hold_count,
        "minimum_required_hold_clearance_m": minimum_clearance,
        "minimum_required_hold_force_n": force_threshold,
        "final_object_rise_m": float(height[-1] - height[0]),
        "commanded_compression_m": peak_compression,
        "carrier_thickness_m": carrier_thickness,
        "phase_end_fractions": _PHASE_END if phases is None else None,
        "motion": [
            {
                "action": action,
                "start_step": start,
                "end_step": end,
                "duration_s": (end - start) * STEP_S,
                **({"compression_mm": value * 1000} if action == "close" else {}),
                **({"height_mm": value * 1000} if action == "lift" else {}),
            }
            for action, start, end, value in phases
        ]
        if phases is not None
        else None,
        "mount_reaction": "Last-substep object-on-gel force and moment applied to the finger during the next step.",
        "applied_finger_wrench_world": {
            "links": _FINGERS,
            "reference": "Finger link origins",
            "channels": ["Fx_N", "Fy_N", "Fz_N", "Mx_Nm", "My_Nm", "Mz_Nm"],
        },
        "rigid_collisions": "Free block and ground. Robot and carrier collision geometry disabled for this scene.",
        "sensors": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".grasp-", dir=output.parent) as scratch:
        stage = Path(scratch)
        _save_fingers(
            stage,
            report,
            state,
            frames,
            tracks,
            preset,
            carrier_thickness,
            substeps,
            backend_info,
            hold,
            force_resolution,
            reference_m,
            optics,
            tactile_camera,
        )
        report["grasp_succeeded"] = (
            hold_count >= 3
            and hold_clearance >= minimum_clearance
            and report["maximum_object_rise_m"] <= lift_m + max(0.004, 0.2 * lift_m)
            and all(
                side["minimum_hold_compression_n"] >= force_threshold
                for side in report["sensors"].values()
            )
        )
        report["release_succeeded"] = (
            report["grasp_succeeded"]
            and abs(float(clearance[-1])) < 0.003
            and all(
                abs(side["final_compression_n"]) < force_threshold
                for side in report["sensors"].values()
            )
        )
        np.savez_compressed(stage / "state.npz", **state)
        (stage / "run.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        if not output.exists():
            stage.rename(output)
        elif overwrite:
            for artifact in stage.rglob("*"):
                if artifact.is_file():
                    destination = output / artifact.relative_to(stage)
                    destination.parent.mkdir(exist_ok=True)
                    artifact.replace(destination)
        else:
            raise FileExistsError(f"{output} already exists")
    return report
