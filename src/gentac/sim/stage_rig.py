"""Common fixed-stage rig geometry, servo controls, and offline press driver."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..io.progress import progress
from ..sensors.geometry import make_tapered_housing
from ..sensors.spec import GelSpec, HousingSpec
from ..stage.force_control import HOLD, ForceControl
from ..stage.indenter import PRIMITIVES, TOOLS, lower_samples, tool_mesh
from ..stage.motion import Motion

STEP_S = 0.002
GAP_M = 0.0001
# Leave room for the quadratic MPM grid stencil after withdrawal.
RELEASE_GAP_M = 0.001
STAGE_KP = 40_000.0
STAGE_KV = 60.0
STAGE_MAX_FORCE_N = 30.0
STAGE_LINK_MASS_KG = 0.02
STAGE_YAW_KP = 0.25
STAGE_YAW_KV = 0.00035
STAGE_MAX_TORQUE_NM = 0.09

SHAPES = tuple(TOOLS)


def stage_urdf(
    radius_m: float,
    shape: str = "sphere",
    *,
    free: bool = False,
    xyz: bool = False,
    yaw: bool = False,
) -> str:
    """Build a slide URDF whose tool datum lies one nominal radius above the tip."""
    if shape not in SHAPES:
        raise ValueError(f"Unknown indenter shape: {shape}")
    d = 2 * radius_m
    geometry = {
        "sphere": f'<sphere radius="{radius_m}"/>',
        "box": f'<box size="{d} {d} {d}"/>',
        "cylinder": f'<cylinder radius="{radius_m}" length="{d}"/>',
    }.get(shape, '<mesh filename="tool.obj"/>')
    mr2 = STAGE_LINK_MASS_KG * radius_m**2
    # Approximate non-primitive tools by a uniform reference cube at the datum.
    inertia = {"sphere": 0.4, "box": 2 / 3, "cylinder": 7 / 12}.get(shape, 2 / 3) * mr2
    inertia_z = 0.5 * mr2 if shape == "cylinder" else inertia
    tool = f"""<link name="indenter">
        <inertial><mass value="{STAGE_LINK_MASS_KG}"/><inertia ixx="{inertia}" iyy="{inertia}" izz="{inertia_z}" ixy="0" ixz="0" iyz="0"/></inertial>
        <visual><geometry>{geometry}</geometry></visual>
        <collision><geometry>{geometry}</geometry></collision>
      </link>"""
    if free:
        return f'<robot name="free_tool">{tool}</robot>'
    y_slide = (
        f"""
      <link name="lateral">
        <inertial><mass value="{STAGE_LINK_MASS_KG}"/><inertia ixx="1e-6" iyy="1e-6" izz="1e-6" ixy="0" ixz="0" iyz="0"/></inertial>
      </link>
      <joint name="slide_y" type="prismatic">
        <parent link="carriage"/><child link="lateral"/><axis xyz="0 1 0"/>
        <limit lower="-1" upper="1" effort="{STAGE_MAX_FORCE_N}" velocity="1"/>
      </joint>"""
        if xyz
        else ""
    )
    yaw_stage = (
        f"""
      <link name="vertical">
        <inertial><mass value="{STAGE_LINK_MASS_KG}"/><inertia ixx="1e-6" iyy="1e-6" izz="1e-6" ixy="0" ixz="0" iyz="0"/></inertial>
      </link>
      <joint name="yaw" type="continuous">
        <parent link="vertical"/><child link="indenter"/><axis xyz="0 0 1"/>
        <limit effort="{STAGE_MAX_TORQUE_NM}" velocity="100"/>
      </joint>"""
        if yaw
        else ""
    )
    return f"""<robot name="indentation_stage">
      <link name="base"/>
      <link name="carriage">
        <inertial><mass value="{STAGE_LINK_MASS_KG}"/><inertia ixx="1e-6" iyy="1e-6" izz="1e-6" ixy="0" ixz="0" iyz="0"/></inertial>
      </link>
      {tool}
      <joint name="slide_x" type="prismatic">
        <parent link="base"/><child link="carriage"/><axis xyz="1 0 0"/>
        <limit lower="-1" upper="1" effort="{STAGE_MAX_FORCE_N}" velocity="1"/>
      </joint>
      {y_slide}
      {yaw_stage}
      <joint name="slide_z" type="prismatic">
        <parent link="{"lateral" if xyz else "carriage"}"/><child link="{"vertical" if yaw else "indenter"}"/><axis xyz="0 0 1"/>
        <limit lower="-1" upper="1" effort="{STAGE_MAX_FORCE_N}" velocity="1"/>
      </joint>
    </robot>"""


def stage_morph(
    directory: Path,
    shape: str,
    radius: float,
    position: tuple[float, float, float],
    *,
    free: bool = False,
    xyz: bool = False,
    yaw: bool = False,
) -> Any:
    """Create a Genesis URDF morph for the indenter stage with unmodified mesh geometry."""
    import genesis as gs

    path = directory / "indentation_stage.urdf"
    options: dict[str, Any] = {}
    if shape not in PRIMITIVES:
        tool_mesh(shape, radius).export(directory / "tool.obj", digits=12)
        options.update(convexify=False, decimate=False, watertighten=None)
    path.write_text(
        stage_urdf(radius, shape, free=free, xyz=xyz, yaw=yaw), encoding="utf-8"
    )
    return gs.morphs.URDF(file=str(path), pos=position, fixed=not free, **options)


def smooth_ramp(phase: float) -> float:
    """Evaluate the C1 cubic smoothstep ramp clamped to ``[0, 1]``."""
    clamped = min(max(phase, 0.0), 1.0)
    return clamped**2 * (3.0 - 2.0 * clamped)


_smooth_ramp = smooth_ramp


def contact_height(
    spec: GelSpec,
    shape: str,
    y: float,
    radius: float,
    *,
    yaw: float = 0.0,
) -> float:
    """Return tool bottom Z at first contact with the rest surface."""
    if not spec.crown_m:
        return spec.size_m[2]
    if shape not in PRIMITIVES:
        pts = lower_samples(shape, radius)
        transverse = np.sin(yaw) * pts[:, 0] + np.cos(yaw) * pts[:, 1]
        return float(np.max(spec.height_at(y + transverse) - pts[:, 2]) - radius)
    if shape != "sphere":
        # The highest point under a flat footprint is closest to the crown.
        span = (
            radius * (abs(np.sin(yaw)) + abs(np.cos(yaw))) if shape == "box" else radius
        )
        return float(spec.height_at(np.clip(0.0, y - span, y + span)))
    knots = np.linspace(-spec.size_m[1] / 2, spec.size_m[1] / 2, spec.surface_grid)
    slope = np.diff(spec.height_at(knots)) / np.diff(knots)
    # Maximize surface Z minus the sphere sag on each intersecting strip.
    low = np.maximum(knots[:-1] - y, -radius)
    high = np.minimum(knots[1:] - y, radius)
    inside = low <= high
    dy = np.clip(radius * slope / np.hypot(1, slope), low, high)[inside]
    return float(
        np.max(spec.height_at(y + dy) + np.sqrt(np.maximum(0, radius**2 - dy**2)))
        - radius
    )


def validate_stage(
    spec: GelSpec,
    depth_m: float | None,
    steps: int,
    save_every: int,
    radius_m: float,
    slide_m: float,
    offset_m: tuple[float, float],
    shape: str,
) -> None:
    """Reject invalid fixed-stage trajectories before initializing Genesis."""
    if shape not in SHAPES:
        raise ValueError(f"Unknown indenter shape: {shape}")
    width, length, _ = spec.size_m
    if spec.bonded_face != "bottom":
        raise ValueError("The fixed bench supports a bottom bonded face")
    if steps < 2 or save_every < 1:
        raise ValueError("Use at least two steps and a positive save interval")
    if not np.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("Tool radius must be finite and positive")
    if depth_m is not None and not 0 < depth_m < min(
        float(spec.height_at(offset_m[1])), radius_m
    ):
        raise ValueError(
            "Indentation must be positive and smaller than the gel thickness and tool half-height"
        )
    x0, y0 = offset_m
    if (
        not np.isfinite((x0, y0, slide_m)).all()
        or max(abs(x0), abs(x0 + slide_m)) + radius_m > width / 2
        or abs(y0) + radius_m > length / 2
    ):
        raise ValueError("The entire tool footprint must stay within the gel")


validate_bench = validate_stage


def trajectory(
    step: int,
    steps: int,
    depth_m: float,
    slide_m: float,
    release: bool,
) -> tuple[float, float]:
    """Return signed X travel and downward Z travel from the initial gap."""
    fraction = step / steps / (0.7 if release else 1.0)
    press = smooth_ramp(fraction / (0.45 if slide_m else 0.8))
    if release:
        press -= smooth_ramp((step / steps - 0.7) / 0.2)
    travel = (depth_m + (RELEASE_GAP_M if release else GAP_M)) * press
    lateral = slide_m * smooth_ramp((fraction - 0.55) / 0.30)
    return lateral, travel


def add_table(
    scene: Any,
    housing_size: tuple[float, float, float],
    housing_center: tuple[float, float, float],
) -> None:
    """Show the supporting tabletop under the fixed housing without extra contacts."""
    import genesis as gs

    span = max(housing_size)
    scene.add_entity(
        gs.morphs.Box(
            size=(8 * span, 8 * span, span / 4),
            pos=(0, 0, housing_center[2] - housing_size[2] / 2 - span / 8),
            fixed=True,
            collision=False,
        ),
        material=gs.materials.Rigid(),
        surface=gs.surfaces.Default(color=(0.46, 0.43, 0.39, 1.0)),
        name="table",
    )


def add_housing(
    scene: Any,
    size: tuple[float, float, float],
    center: tuple[float, float, float],
    directory: Path,
    *,
    tapered: bool,
    sections: tuple[tuple[float, float, float], ...] = (),
) -> Any:
    """Create the stationary backing link for adhesive constraints."""
    import genesis as gs

    if tapered:
        path = directory / "housing.obj"
        make_tapered_housing(size, sections).export(path)
        morph = gs.morphs.Mesh(
            file=str(path),
            pos=center,
            fixed=True,
            collision=False,
            decimate=False,
            convexify=False,
        )
        color = (0.12, 0.14, 0.17, 1.0)
    else:
        morph = gs.morphs.Box(size=size, pos=center, fixed=True, collision=False)
        color = (0.32, 0.37, 0.48, 1.0)
    return scene.add_entity(
        morph,
        material=gs.materials.Rigid(),
        surface=gs.surfaces.Default(color=color),
        name="sensor_housing",
    )


def add_backing(
    scene: Any,
    gel: GelSpec,
    housing: HousingSpec,
    directory: Path,
    capture_camera: bool,
) -> tuple[Any, tuple[float, float, float], tuple[float, float, float]]:
    """Fix the housing and its optional rigid plate together in the world frame."""
    import genesis as gs

    size = housing.size_m(gel)
    center = (0.0, housing.center_y_m, -housing.plate_depth_m - size[2] / 2)
    if capture_camera:
        add_table(scene, size, center)
    body = add_housing(
        scene,
        size,
        center,
        directory,
        tapered=housing.tapered,
        sections=housing.sections,
    )
    if housing.plate:
        plate = housing.plate
        body = scene.add_entity(
            gs.morphs.Box(
                size=plate.size_m(gel),
                pos=(0.0, 0.0, -plate.thickness_m / 2),
                fixed=True,
                collision=False,
            ),
            material=gs.materials.Rigid(rho=plate.density_kg_m3),
            surface=gs.surfaces.Default(color=(0.58, 0.76, 0.86, 1.0)),
            name="acrylic_plate",
        )
    return body, size, center


def add_stage_camera(
    scene: Any,
    housing_size: tuple[float, float, float],
    gel_height_m: float,
    radius_m: float,
) -> Any:
    """Attach the standard oblique inspection camera to a fixed-stage scene."""
    span = max(*housing_size[:2], housing_size[2] + gel_height_m + 2 * radius_m)
    return scene.add_camera(
        res=(800, 700),
        pos=(1.3 * span, -1.7 * span, 1.27 * span),
        lookat=(0, 0, (gel_height_m - housing_size[2]) / 2),
        fov=32,
        near=0.04 * span,
        far=8 * span,
        GUI=False,
    )


def surface_overlap(
    vertices: NDArray[np.floating],
    faces: NDArray[np.integer],
    center: NDArray[np.floating],
    radius: float,
    shape: str,
) -> float:
    """Estimate ideal tool penetration, in metres, over the contact surface."""
    if shape == "sphere":
        from trimesh.triangles import closest_point

        nearest = closest_point(
            (vertices[faces] - center) * 1000, np.zeros((len(faces), 3))
        )
        return max(0.0, radius - float(np.linalg.norm(nearest, axis=1).min()) / 1000)

    # Cast vertical samples from the lower envelope of the actual tool.
    # Box and cylinder also include all gel vertices under the footprint.
    rel = vertices - center
    if shape not in PRIMITIVES:
        x, y, z = lower_samples(shape, radius).T
        highest = -np.inf
    else:
        x, y = np.meshgrid(*[np.linspace(-radius, radius, 41)] * 2)
        x, y = x.ravel(), y.ravel()
        inside = np.max(np.abs(rel[:, :2]), axis=1) <= radius
        if shape == "cylinder":
            inside = np.linalg.norm(rel[:, :2], axis=1) <= radius
            mask = x * x + y * y <= radius * radius
            angle = np.linspace(0, 2 * np.pi, 128, endpoint=False)
            x, y = (
                np.r_[x[mask], radius * np.cos(angle)],
                np.r_[y[mask], radius * np.sin(angle)],
            )
        z = np.full_like(x, -radius)
        highest = float(np.max(rel[inside, 2], initial=-np.inf)) + radius
    # Evaluate each overlapping face independently. Folds can project multiple
    # triangles onto the same ray, in which case the highest point matters.
    tris = rel[faces]
    candidates = (tris[:, :, :2].min(axis=1) <= radius).all(axis=1) & (
        tris[:, :, :2].max(axis=1) >= -radius
    ).all(axis=1)
    for a, b, c in tris[candidates]:
        u, v = b - a, c - a
        det = u[0] * v[1] - u[1] * v[0]
        if abs(det) < 1e-20:
            continue
        wb = ((x - a[0]) * v[1] - (y - a[1]) * v[0]) / det
        wc = (u[0] * (y - a[1]) - u[1] * (x - a[0])) / det
        mask = (wb >= -1e-10) & (wc >= -1e-10) & (wb + wc <= 1 + 1e-10)
        heights = a[2] + wb[mask] * u[2] + wc[mask] * v[2]
        highest = max(highest, float((heights - z[mask]).max(initial=-np.inf)))
    return max(0.0, highest)


def configure_slides(stage: Any, axes: str) -> list[int]:
    """Configure uniform servo gains and force limits on active translation axes."""
    dofs = [stage.get_joint(f"slide_{axis}").dofs_idx_local[0] for axis in axes]
    stage.set_dofs_kp([STAGE_KP] * len(dofs), dofs)
    stage.set_dofs_kv([STAGE_KV] * len(dofs), dofs)
    stage.set_dofs_force_range(
        [-STAGE_MAX_FORCE_N] * len(dofs), [STAGE_MAX_FORCE_N] * len(dofs), dofs
    )
    return dofs


def run_stage(
    scene: Any,
    stage: Any,
    camera: Any,
    *,
    rest: NDArray[np.float64],
    sample_positions: Callable[[], NDArray[np.float64]],
    sample_contacts: Callable[[], tuple[NDArray[np.float64], NDArray[np.float64]]],
    steps: int,
    save_every: int,
    depth_m: float | None,
    slide_m: float,
    release: bool,
    start: tuple[float, float, float],
    control: ForceControl | None = None,
    motion: Motion | None = None,
    dt_s: float = STEP_S,
    sample_backend_positions: Callable[[], NDArray[np.float64]] | None = None,
) -> dict[str, NDArray[Any]]:
    """Drive the indentation stage and sample identical physical instants across backends."""
    tool = stage.get_link("indenter")
    force_mode = motion.mode == "force" if motion is not None else control is not None
    boundary_steps = set(motion.boundaries) if motion is not None else set()
    commands, quats, angular, quiet, target_quats, backend_frames = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    if force_mode:
        mass = float(tool.get_mass().item())
        weight = mass * control.gravity_m_s2 if control is not None else 0.0
        if control is not None and control.force_n[2] >= weight:
            raise ValueError("The combined target and weight must press into the gel")
        streak = 0
        previous = np.zeros(6)
    elif motion is None:
        assert depth_m is not None
        dofs = configure_slides(stage, "xz")
    else:
        dofs = configure_slides(stage, "xyz")
        yaw_dofs = stage.get_joint("yaw").dofs_idx_local
        # The URDF default rotor inertia is 0.1 kg m², far above the
        # millimeter-scale tool inertia already authored on the indenter.
        stage.set_dofs_armature([0.0], yaw_dofs)
        stage.set_dofs_kp([STAGE_YAW_KP], yaw_dofs)
        stage.set_dofs_kv([STAGE_YAW_KV], yaw_dofs)
        stage.set_dofs_force_range(
            [-STAGE_MAX_TORQUE_NM], [STAGE_MAX_TORQUE_NM], yaw_dofs
        )
        dofs.extend(yaw_dofs)
    frames, centers, targets, velocities, frame_steps = [], [], [], [], []
    points, forces, offsets, images = [], [], [0], []
    for step in progress(
        range(steps + 1),
        total=steps + 1,
        desc="Simulating press",
        phase=motion.action_name.__getitem__ if motion is not None else None,
    ):
        if force_mode:
            command = (
                motion.targets[step]
                if motion is not None
                else control.command(step / steps, release)
            )
            if step:
                tool.apply_external_wrench(
                    force=command[:3] - [0.0, 0.0, weight], torque=command[3:]
                )
        elif motion is not None:
            position = motion.targets[step]
            if step:
                stage.control_dofs_position(position, dofs)
        else:
            lateral, travel = trajectory(step, steps, depth_m, slide_m, release)
            if step:
                stage.control_dofs_position([lateral, -travel], dofs)
        if step:
            scene.step()
        save = step % save_every == 0 or step == steps or step in boundary_steps
        if force_mode or (motion is not None and save):
            velocity = tool.get_vel().detach().cpu().numpy().reshape(3).copy()
            omega = tool.get_ang().detach().cpu().numpy().reshape(3).copy()
        if force_mode:
            twist = np.r_[velocity, omega]
            if motion is not None:
                loaded_hold = motion.action_name[step] == "hold" and command[2] < 0
            else:
                phase = step / steps / (0.7 if release else 1.0)
                loaded_hold = not control.cycles and 0.6 <= phase <= 1.0
            still = loaded_hold and HOLD.quiet(twist, previous, dt_s)
            previous = twist
            streak = streak + 1 if still else 0
        if not save:
            continue
        if step:
            xyz, force = sample_contacts()
            points.append(xyz)
            forces.append(force)
        offsets.append(offsets[-1] + (len(xyz) if step else 0))
        frames.append(sample_positions() if step else rest)
        centers.append(tool.get_pos().detach().cpu().numpy().reshape(3).copy())
        if motion is not None and sample_backend_positions is not None:
            backend_frames.append(sample_backend_positions())
        if motion is not None or force_mode:
            quats.append(tool.get_quat().detach().cpu().numpy().reshape(4).copy())
            velocities.append(velocity)
            angular.append(omega)
        if force_mode:
            commands.append(command)
            quiet.append(streak >= HOLD.consecutive_steps)
        elif motion is not None:
            targets.append(np.asarray(start) + position[:3])
            half_yaw = position[3] / 2
            target_quats.append([np.cos(half_yaw), 0.0, 0.0, np.sin(half_yaw)])
        else:
            targets.append(np.asarray(start) + [lateral, 0, -travel])
            vx, vz = stage.get_dofs_velocity(dofs).detach().cpu().numpy().reshape(2)
            velocities.append([vx, 0, vz])
        frame_steps.append(step)
        if camera is not None:
            images.append(np.asarray(camera.render(rgb=True)[0]).copy())
    state: dict[str, NDArray[Any]] = {
        "rest": rest,
        "positions": np.stack(frames),
        "step": np.asarray(frame_steps),
        "time_s": dt_s * np.asarray(frame_steps),
        "contact_offsets": np.asarray(offsets),
        "contact_points_m": np.concatenate(points)
        if points
        else np.empty((0, 3), dtype=np.float64),
        "contact_forces_n": np.concatenate(forces)
        if forces
        else np.empty((0, 3), dtype=np.float64),
        "indenter_center": np.stack(centers),
        "indenter_velocity": np.asarray(velocities),
    }
    if quats:
        state.update(
            indenter_quat_wxyz=np.stack(quats),
            indenter_angular_velocity_rad_s=np.stack(angular),
        )
    if force_mode:
        state.update(
            command_wrench=np.stack(commands),
            tool_mass_kg=np.asarray(mass),
        )
        state["quiet_hold"] = np.asarray(quiet)
    else:
        state["indenter_target_center"] = np.stack(targets)
    if target_quats:
        state["indenter_target_quat_wxyz"] = np.stack(target_quats)
    if motion is not None:
        state["backend_xyz_m"] = (
            np.stack(backend_frames) if backend_frames else state["positions"]
        )
    if not all(np.isfinite(array).all() for array in state.values()):
        raise RuntimeError("The bench produced non-finite readings")
    if motion is None and (
        not len(state["contact_forces_n"])
        or np.max(np.abs(state["positions"] - rest)) < 1e-9
    ):
        raise RuntimeError(
            "No measurable contact sampled. Increase steps or decrease save interval."
        )
    if motion is not None:
        state.update(
            action_index=motion.action_index[frame_steps],
            action_name=motion.action_name[frame_steps],
            action_phase=motion.action_phase[frame_steps],
        )
    if images:
        state["camera_rgb"] = np.stack(images)
    return state


@dataclass
class StageSession:
    """Live fixed-stage resources valid inside a backend's scene context."""

    scene: Any
    stage: Any
    camera: Any
    rest: NDArray[np.float64]
    sample_positions: Callable[[], NDArray[np.float64]]
    sample_contacts: Callable[[], tuple[NDArray[np.float64], NDArray[np.float64]]]
    start: tuple[float, float, float]
    metadata: dict[str, Any]
    sample_backend_positions: Callable[[], NDArray[np.float64]] | None = None

    def run(self, **trajectory_options: Any) -> dict[str, Any]:
        """Capture the offline press trajectory using this live session."""
        state = run_stage(
            self.scene,
            self.stage,
            self.camera,
            rest=self.rest,
            sample_positions=self.sample_positions,
            sample_contacts=self.sample_contacts,
            start=self.start,
            sample_backend_positions=self.sample_backend_positions,
            **trajectory_options,
        )
        return {**state, **self.metadata}
