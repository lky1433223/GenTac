"""OpenViTac offline asset loader and Genesis SceneHooks implementation."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import genesis as gs
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from ...backends import IPC_CONTACT_DISTANCE_M
from ...io.recording import ROOT, read_json
from ...robot import HOME
from ..core.scene_spec import SceneActors
from .mechanics import FractureMonitor, build_revolute_pair_mjcf
from .spec import Actor, RevoluteJoint, ToolGeometry

if TYPE_CHECKING:
    from ..core.env import Environment
    from ..core.task import BaseTask
    from .runner import OpenViTacTask

ASSETS = ROOT / "assets" / "openvitac"
MANIFEST = read_json(ASSETS / "manifest.json")
MATERIALS: dict[str, dict[str, Any]] = MANIFEST["materials"]

_PANDA_JOINT_NAMES = (
    "panda_joint1",
    "panda_joint2",
    "panda_joint3",
    "panda_joint4",
    "panda_joint5",
    "panda_joint6",
    "panda_joint7",
    "panda_finger_joint1",
    "panda_finger_joint2",
)


def _xyzw_to_wxyz(
    q: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    return (float(q[3]), float(q[0]), float(q[1]), float(q[2]))


def _material_rgba(usd_rel: str) -> tuple[float, float, float, float]:
    props = MATERIALS.get(usd_rel, {"srgb8": [184, 184, 184], "alpha": 1.0})
    r, g, b = props["srgb8"]
    return (r / 255.0, g / 255.0, b / 255.0, float(props.get("alpha", 1.0)))


def _attach_visual(entity: Any, usd_rel: str) -> trimesh.Trimesh | None:
    vis_rel = MANIFEST["visual"].get(usd_rel)
    if vis_rel is None or not getattr(entity, "vgeoms", None):
        return None
    props = MATERIALS.get(
        usd_rel,
        {"srgb8": [184, 184, 184], "alpha": 1.0, "metallic": 0.0, "roughness": 0.5},
    )
    material = trimesh.visual.material.PBRMaterial(
        name=Path(usd_rel).stem,
        baseColorFactor=[*props["srgb8"], round(255 * float(props.get("alpha", 1.0)))],
        metallicFactor=float(props.get("metallic", 0.0)),
        roughnessFactor=float(props.get("roughness", 0.5)),
    )
    with np.load(ASSETS / vis_rel) as source:
        mesh = trimesh.Trimesh(
            vertices=source["vertices"],
            faces=source["faces"],
            vertex_normals=source["normals"],
            process=False,
            visual=trimesh.visual.TextureVisuals(material=material),
        )
    geom = entity.vgeoms[0]
    geom.desc.vmesh = gs.Mesh(mesh=mesh, surface=geom.surface)
    return mesh


def _collision_obj_path(actor: Actor) -> Path | None:
    for key in (actor.tactile_mesh, actor.uipc_fixed_mesh, actor.usd):
        if key and key in MANIFEST["collision"]:
            return ASSETS / MANIFEST["collision"][key]
    return None


def load_tool_geometry(embodiment_name: str) -> ToolGeometry:
    """Load pre-extracted OpenViTac ToolGeometry for ``embodiment_name``."""
    raw = MANIFEST["tool_geometries"][embodiment_name]
    return ToolGeometry(
        ee_link=str(raw["ee_link"]),
        center_in_ee=tuple(float(v) for v in raw["center_in_ee"]),
        pad_normal_in_ee=tuple(float(v) for v in raw["pad_normal_in_ee"]),
        pad_extent=tuple(float(v) for v in raw["pad_extent"]),
        pad_gap_closed=float(raw["pad_gap_closed"]),
        open_travel=float(raw["open_travel"]),
        finger_count=int(raw["finger_count"]),
        finger_q=(float(raw["finger_q"][0]), float(raw["finger_q"][1])),
        closed_at_upper=bool(raw.get("closed_at_upper", False)),
    )


class _StaticPoseHandle:
    """Lightweight pose handle for static actors whose collision is split into boxes."""

    def __init__(
        self,
        pos: tuple[float, float, float],
        quat_wxyz: tuple[float, float, float, float],
    ) -> None:
        self._pos = np.asarray(pos, dtype=np.float64)
        self._quat = np.asarray(quat_wxyz, dtype=np.float64)

    def get_pos(self) -> np.ndarray:
        return self._pos.copy()

    def get_quat(self) -> np.ndarray:
        return self._quat.copy()


class OpenViTacSceneHooks:
    """SceneHooks implementation for the OpenViTac 10-task suite."""

    def lighting(self) -> gs.options.VisOptions:
        return gs.options.VisOptions(shadow=False, **MANIFEST["illumination"])

    def add_support(self, scene: gs.Scene, *, ipc: bool = False) -> None:
        # Keep an invisible safety plane at z=0 for non-IPC; in IPC mode every
        # OpenViTac task supplies its own fixed plate box, so disable IPC on the
        # fallback plane to avoid HalfPlaneVertexDistanceCheck against plate boxes.
        scene.add_entity(
            gs.morphs.Plane(visualization=False),
            material=gs.materials.Rigid(needs_coup=False),
            name="ground_plane",
        )

    def add_actors(
        self,
        scene: gs.Scene,
        task: BaseTask,
        coupling_friction: float | None,
        *,
        ipc: bool = False,
    ) -> SceneActors:
        ov_task: OpenViTacTask = task  # type: ignore[assignment]
        spec = ov_task.scene_spec
        actor_poses = ov_task.randomization.actor_poses
        actor_by_path = {a.prim_path: a for a in spec.actors}

        # Identify revolute joint pairs (e.g. gear_assembly base + blue_gear).
        revolute_by_child: dict[str, RevoluteJoint] = {}
        revolute_parents: set[str] = set()
        for joint in spec.joints:
            if isinstance(joint, RevoluteJoint) and joint.parent is not None:
                revolute_by_child[joint.child] = joint
                revolute_parents.add(joint.parent)

        entities: list[Any] = []
        visual_meshes: list[trimesh.Trimesh] = []
        densities: list[float] = []
        fixed_names: list[str] = []
        actor_handles: dict[str, Any] = {}
        primary_entity: Any = None
        contact_mesh: trimesh.Trimesh | None = None
        contact_prim = ov_task.primary_prim

        def pose_of(
            a: Actor,
        ) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
            override = actor_poses.get(a.prim_path)
            if override is not None:
                return override.position, override.quaternion_xyzw
            return a.pos, a.rot

        # 1. Build revolute pairs first so parent and child share one articulation.
        handled_prims: set[str] = set()
        for child_prim, joint in revolute_by_child.items():
            assert joint.parent is not None
            parent_actor = actor_by_path[joint.parent]
            child_actor = actor_by_path[child_prim]
            p_pos, p_rot = pose_of(parent_actor)
            c_pos, c_rot = pose_of(child_actor)
            child_obj = _collision_obj_path(child_actor)
            assert child_obj is not None
            mjcf_path = build_revolute_pair_mjcf(
                ov_task.scratch_dir,
                parent_actor,
                child_actor,
                joint,
                child_obj,
                p_pos,
                p_rot,
                c_pos,
                c_rot,
                _material_rgba(parent_actor.usd),
                _material_rgba(child_actor.usd),
            )
            art = scene.add_entity(
                gs.morphs.MJCF(
                    file=str(mjcf_path),
                    decimate=False,
                    decompose_object_error_threshold=0.0,
                    coacd_options=gs.options.CoacdOptions(threshold=0.02),
                ),
                material=gs.materials.Rigid(
                    friction=0.8,
                    coup_friction=coupling_friction or 0.8,
                    needs_coup=ipc or coupling_friction is not None,
                    coup_type="ipc_only" if ipc else None,
                ),
            )
            actor_handles[parent_actor.prim_path] = art.get_link(parent_actor.id)
            actor_handles[child_actor.prim_path] = art.get_link(child_actor.id)
            fixed_names.append(parent_actor.id)
            handled_prims.add(parent_actor.prim_path)
            handled_prims.add(child_actor.prim_path)

            # Add visual-only overlay for the parent fixture so its authored shape renders.
            parent_obj = _collision_obj_path(parent_actor)
            if parent_obj is not None:
                vis_ent = scene.add_entity(
                    gs.morphs.Mesh(
                        file=str(parent_obj),
                        pos=p_pos,
                        quat=_xyzw_to_wxyz(p_rot),
                        fixed=True,
                        collision=False,
                        decimate=False,
                    ),
                    material=gs.materials.Rigid(needs_coup=False),
                    surface=gs.surfaces.Default(color=_material_rgba(parent_actor.usd)),
                    name=f"{parent_actor.id}_visual",
                )
                _attach_visual(vis_ent, parent_actor.usd)

        # 2. Build remaining static and dynamic actors.
        for actor in spec.actors:
            if actor.prim_path in handled_prims:
                continue
            pos, rot_xyzw = pose_of(actor)
            quat_wxyz = _xyzw_to_wxyz(rot_xyzw)
            rgba = _material_rgba(actor.usd)
            props = MATERIALS.get(actor.usd, {"roughness": 0.5, "metallic": 0.0})

            if not actor.dynamic:
                fixed_names.append(actor.id)
                boxes = actor.uipc_fixed_boxes
                # Tasks like insert_USB / pull_drawer omit uipc_fixed_boxes on plate.usda;
                # provide the 1.0 x 1.0 x 0.005 m tabletop box matching plate.usda.
                if not boxes and actor.id == "plate":
                    boxes = (((0.0, 0.0, 0.0), (0.5, 0.5, 0.0025)),)

                if boxes:
                    rot_m = Rotation.from_quat(rot_xyzw).as_matrix()
                    for b_idx, (local_c, half_ext) in enumerate(boxes):
                        # Preserve top face while avoiding thin-slab SDF tunneling and
                        # high-aspect-ratio TetGen blowup in non-IPC modes.
                        lc = np.asarray(local_c, dtype=np.float64).copy()
                        he = np.asarray(half_ext, dtype=np.float64).copy()
                        if not ipc:
                            min_hz = 0.02 if actor.id == "plate" else 0.002
                            if he[2] < min_hz:
                                top_z = lc[2] + he[2]
                                he[2] = min_hz
                                lc[2] = top_z - he[2]
                        world_c = np.asarray(pos) + rot_m @ lc
                        scene.add_entity(
                            gs.morphs.Box(
                                size=tuple(2.0 * float(v) for v in he),
                                pos=tuple(float(v) for v in world_c),
                                quat=quat_wxyz,
                                fixed=True,
                                visualization=False,
                            ),
                            material=gs.materials.Rigid(
                                friction=0.8,
                                coup_friction=coupling_friction or 0.8,
                                needs_coup=(
                                    ipc
                                    or coupling_friction is not None
                                    or task.needs_fem_object_solver
                                ),
                                coup_type="ipc_only" if ipc else None,
                            ),
                            name=f"{actor.id}_col_{b_idx}",
                        )
                    actor_handles[actor.prim_path] = _StaticPoseHandle(pos, quat_wxyz)
                    vis_obj = _collision_obj_path(actor)
                    if vis_obj is not None:
                        vis_ent = scene.add_entity(
                            gs.morphs.Mesh(
                                file=str(vis_obj),
                                pos=pos,
                                quat=quat_wxyz,
                                fixed=True,
                                collision=False,
                                decimate=False,
                            ),
                            material=gs.materials.Rigid(needs_coup=False),
                            surface=gs.surfaces.Default(
                                color=rgba,
                                roughness=float(props.get("roughness", 0.5)),
                                metallic=float(props.get("metallic", 0.0)),
                            ),
                            name=f"{actor.id}_vis",
                        )
                        _attach_visual(vis_ent, actor.usd)
                elif actor.uipc_fixed_mesh is not None:
                    col_obj = _collision_obj_path(actor)
                    assert col_obj is not None
                    mesh_geom: dict[str, Any] = (
                        {
                            "decompose_object_error_threshold": 0.0,
                            "coacd_options": gs.options.CoacdOptions(threshold=0.02),
                        }
                        if coupling_friction is None and not ipc
                        else {"convexify": False}
                    )
                    ent = scene.add_entity(
                        gs.morphs.Mesh(
                            file=str(col_obj),
                            pos=pos,
                            quat=quat_wxyz,
                            fixed=True,
                            decimate=False,
                            **mesh_geom,
                        ),
                        material=gs.materials.Rigid(
                            friction=0.8,
                            coup_friction=coupling_friction or 0.8,
                            needs_coup=ipc or coupling_friction is not None,
                            coup_type="ipc_only" if ipc else None,
                        ),
                        surface=gs.surfaces.Default(
                            color=rgba,
                            roughness=float(props.get("roughness", 0.5)),
                            metallic=float(props.get("metallic", 0.0)),
                        ),
                        name=actor.id,
                    )
                    _attach_visual(ent, actor.usd)
                    actor_handles[actor.prim_path] = ent
                else:
                    # Purely decorative static prop (e.g. kitchen_decoration).
                    vis_obj = _collision_obj_path(actor)
                    if vis_obj is not None:
                        ent = scene.add_entity(
                            gs.morphs.Mesh(
                                file=str(vis_obj),
                                pos=pos,
                                quat=quat_wxyz,
                                fixed=True,
                                collision=False,
                                decimate=False,
                            ),
                            material=gs.materials.Rigid(needs_coup=False),
                            surface=gs.surfaces.Default(color=rgba),
                            name=actor.id,
                        )
                        actor_handles[actor.prim_path] = ent
                continue

            # Dynamic actor: FEM soft body or rigid body.
            col_obj = _collision_obj_path(actor)
            assert col_obj is not None, (
                f"No collision mesh for dynamic actor {actor.id}"
            )
            density = float(actor.density) if actor.density is not None else 1000.0
            spawn_pos = list(pos)
            if ipc:
                verts = trimesh.load_mesh(col_obj).vertices
                rot_m = Rotation.from_quat(rot_xyzw).as_matrix()
                bottom = float((verts @ rot_m[2, :]).min()) + spawn_pos[2]
                spawn_pos[2] += max(0.0, IPC_CONTACT_DISTANCE_M - bottom)

            if actor.constitution == "fem":
                assert actor.youngs_mpa is not None and actor.poisson is not None
                ent = scene.add_entity(
                    gs.morphs.Mesh(
                        file=str(col_obj),
                        pos=tuple(spawn_pos),
                        quat=quat_wxyz,
                        decimate=False,
                    ),
                    material=gs.materials.FEM.Elastic(
                        E=float(actor.youngs_mpa) * 1e6,
                        nu=float(actor.poisson),
                        rho=density,
                    ),
                    surface=gs.surfaces.Default(
                        color=rgba,
                        roughness=float(props.get("roughness", 0.5)),
                        metallic=float(props.get("metallic", 0.0)),
                    ),
                    name=actor.id,
                )
                mesh = trimesh.load_mesh(col_obj)
            else:
                is_concave_dyn = actor.id in {"upper_drawer", "red_gear", "blue_gear"}
                dyn_geom: dict[str, Any] = {
                    "convexify": (
                        coupling_friction is None and not ipc and not is_concave_dyn
                    )
                }
                ent = scene.add_entity(
                    gs.morphs.Mesh(
                        file=str(col_obj),
                        pos=tuple(spawn_pos),
                        quat=quat_wxyz,
                        fixed=False,
                        decimate=False,
                        **dyn_geom,
                    ),
                    material=gs.materials.Rigid(
                        rho=density,
                        friction=task.friction or 2.5,
                        coup_friction=coupling_friction
                        if coupling_friction is not None
                        else (task.friction or 2.5),
                        needs_coup=ipc or coupling_friction is not None,
                        coup_type="ipc_only" if ipc else None,
                    ),
                    surface=gs.surfaces.Default(
                        color=rgba,
                        roughness=float(props.get("roughness", 0.5)),
                        metallic=float(props.get("metallic", 0.0)),
                    ),
                    name=actor.id,
                )
                mesh = _attach_visual(ent, actor.usd) or trimesh.load_mesh(col_obj)

            actor_handles[actor.prim_path] = ent
            entities.append(ent)
            visual_meshes.append(mesh)
            densities.append(density)
            if actor.prim_path == contact_prim or primary_entity is None:
                primary_entity = ent
                contact_mesh = trimesh.load_mesh(col_obj)

        return SceneActors(
            entities=entities,
            visual_meshes=visual_meshes,
            densities=densities,
            contact_mesh=contact_mesh,
            primary_entity=primary_entity,
            fixed_actor_names=fixed_names,
            actor_handles=actor_handles,
        )

    def add_cameras(self, scene: gs.Scene, task: BaseTask) -> tuple[Any, Any]:
        ov_task: OpenViTacTask = task  # type: ignore[assignment]
        head_spec = next(
            (c for c in ov_task.scene_spec.cameras if c.role == "head"), None
        )
        if head_spec is not None and head_spec.intrinsics is not None:
            axes = Rotation.from_quat(head_spec.rot).as_matrix()
            loc = np.asarray(head_spec.pos, dtype=np.float64)
            intr = head_spec.intrinsics
            v_fov = float(
                np.rad2deg(
                    2.0
                    * np.arctan(
                        intr.horizontal_aperture
                        * head_spec.height
                        / (2.0 * intr.focal_length * head_spec.width)
                    )
                )
            )
            head = scene.add_camera(
                res=(head_spec.width, head_spec.height),
                pos=tuple(loc),
                lookat=tuple(loc - axes[:, 2]),
                up=tuple(axes[:, 1]),
                fov=v_fov,
                near=intr.clipping_range[0],
                far=intr.clipping_range[1],
                GUI=False,
            )
        else:
            head = scene.add_camera(
                res=(480, 270),
                pos=(1.0, 0.0, 0.15),
                lookat=(0.45, 0.0, 0.05),
                fov=40.0,
                GUI=False,
            )
        wrist = scene.add_camera(res=(480, 270), GUI=False)
        return head, wrist

    def plate_geometry(self) -> dict[str, np.ndarray]:
        return {}

    def recording_metadata(self, task: BaseTask) -> dict[str, Any]:
        ov_task: OpenViTacTask = task  # type: ignore[assignment]
        return {
            "suite": "openvitac",
            "instruction": ov_task.randomization.instruction,
            "lighting": MANIFEST["illumination"],
            "source_revision": "third_party/OpenViTac",
        }

    def initial_qpos(self, task: BaseTask) -> np.ndarray | None:
        ov_task: OpenViTacTask = task  # type: ignore[assignment]
        spec = ov_task.scene_spec
        merged = dict(spec.embodiment.default_joint_pos)
        if spec.joint_pos:
            merged.update(spec.joint_pos)
        q = HOME.copy()
        for idx, jname in enumerate(_PANDA_JOINT_NAMES):
            for pattern, val in merged.items():
                if re.fullmatch(pattern, jname):
                    q[idx] = float(val)
        return q

    def post_step_hooks(self, env: Environment) -> list[Callable[[Environment], None]]:
        ov_task: OpenViTacTask = env.task  # type: ignore[assignment]
        hooks: list[Callable[[Environment], None]] = []
        ov_task.fracture_monitors.clear()
        for actor in ov_task.scene_spec.actors:
            if actor.fracture is not None:
                monitor = FractureMonitor(
                    intact_prim=actor.prim_path,
                    spec=actor.fracture,
                    shard_prims=actor.fracture.shard_prims,
                )
                ov_task.fracture_monitors[actor.prim_path] = monitor
                hooks.append(monitor)
        return hooks

    def on_reset(self, env: Environment) -> None:
        ov_task: OpenViTacTask = env.task  # type: ignore[assignment]
        for monitor in ov_task.fracture_monitors.values():
            monitor.reset()


OPENVITAC_SCENE_HOOKS = OpenViTacSceneHooks()

__all__ = [
    "ASSETS",
    "MANIFEST",
    "OPENVITAC_SCENE_HOOKS",
    "OpenViTacSceneHooks",
    "load_tool_geometry",
]
