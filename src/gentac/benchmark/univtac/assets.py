"""Visual assets, collision rules, and SceneHooks for the UniVTAC suite."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import genesis as gs
import numpy as np
import trimesh
from PIL import Image
from scipy.spatial.transform import Rotation

from ...backends import IPC_CONTACT_DISTANCE_M
from ...io.recording import ROOT, read_json
from ...robot import quat
from ..core.scene_spec import SceneActors

if TYPE_CHECKING:
    from ..core.env import Environment
    from ..core.task import BaseTask

ASSETS = ROOT / "assets" / "univtac"
MANIFEST = read_json(ASSETS / "manifest.json")
MATERIALS = MANIFEST["materials"]
CHERRY = ASSETS / "source" / "scene" / "texture" / "Cherry"

# A single hull fills these bores and tapers the cylindrical bottle necks.
SOCKETS = {"TestTubeBase", "TestTubeHoleSlot", "TestTubeSlot", "HDMISlot", "KeySlot"}
BOTTLES = {"Bottle", "BottleLift"}


def lighting() -> gs.options.VisOptions:
    """Use the precomputed low-frequency approximation of the source EXR dome."""
    return gs.options.VisOptions(shadow=False, **MANIFEST["illumination"])


@lru_cache(maxsize=3)
def _wood(channel: str) -> Image.Image:
    with Image.open(CHERRY / f"Cherry_{channel}.png") as image:
        return image.convert("RGB")


def _attach(entity, name: str, material) -> trimesh.Trimesh:
    # Genesis 1.4.6 reads the visual description at build time. Replace its
    # mesh before adding the next entity so visual vertex offsets stay valid.
    # Leave the authored-to-inertial transform and collision geoms intact.
    (geom,) = entity.vgeoms
    with np.load(ASSETS / "visual" / f"{name}.npz") as source:
        uv = source.get("uv")
        mesh = trimesh.Trimesh(
            vertices=source["vertices"],
            faces=source["faces"],
            vertex_normals=source["normals"],
            process=False,
            visual=trimesh.visual.TextureVisuals(uv=uv, material=material),
        )
    geom.desc.vmesh = gs.Mesh(mesh=mesh, surface=geom.surface, uvs=uv)
    return mesh


def apply_visual(actor, name: str) -> trimesh.Trimesh:
    """Attach the authored face-corner normals, UVs, and glTF PBR factors."""
    props = MATERIALS[name]
    material = trimesh.visual.material.PBRMaterial(
        name=props["material"],
        baseColorFactor=[*props["srgb8"], round(255 * props["alpha"])],
        metallicFactor=props["metallic"],
        roughnessFactor=props["roughness"],
    )
    return _attach(actor, name, material)


def add_support(scene: gs.Scene, *, ipc: bool = False) -> None:
    """Keep the Z=0 contact plane and align the top of the visible plate to it."""
    scene.add_entity(
        gs.morphs.Plane(visualization=False),
        material=gs.materials.Rigid(
            needs_coup=ipc, coup_type="ipc_only" if ipc else None
        ),
        name="support",
    )
    plate = scene.add_entity(
        gs.morphs.Box(
            size=(1.0, 1.0, 0.005), pos=(0.5, 0, -0.0025), fixed=True, collision=False
        ),
        material=gs.materials.Rigid(needs_coup=False),
        name="cherry_plate",
    )
    material = trimesh.visual.material.PBRMaterial(
        name="Cherry",
        baseColorTexture=_wood("BaseColor"),
        baseColorFactor=[255] * 4,
        normalTexture=_wood("N"),
        metallicRoughnessTexture=_wood("ORM"),
        metallicFactor=1.0,
        roughnessFactor=1.0,
    )
    _attach(plate, "plate", material)


def plate_geometry() -> dict[str, np.ndarray]:
    """Embed the plate and its albedo so geometry replay is self-contained."""
    with np.load(ASSETS / "visual" / "plate.npz") as data:
        return {
            "actor_mesh_plate_vertices": data["vertices"] + [0.5, 0, -0.0025],
            "actor_mesh_plate_faces": data["faces"],
            "actor_mesh_plate_uv": data["uv"],
            "actor_mesh_plate_rgb": np.asarray(_wood("BaseColor")),
        }


def add_actors(
    scene: gs.Scene,
    task: BaseTask,
    coupling_friction: float | None,
    *,
    ipc: bool = False,
) -> tuple[list[Any], list[trimesh.Trimesh], list[float]]:
    """Build UniVTAC task assets for rigid, FEM+SAP, and IPC scenes."""
    actors = []
    meshes = []
    densities = []
    for actor_decl in task.active_actors:
        name = actor_decl.asset
        frame = actor_decl.initial.to_transformation_matrix()
        density = actor_decl.density
        asset = ASSETS / (name + ".obj")
        densities.append(density)
        props = MATERIALS[name]
        color = (*[v / 255 for v in props["srgb8"]], props["alpha"])
        geometry: dict[str, Any] = {}
        if ipc or (coupling_friction is None and name in SOCKETS):
            geometry = {"convexify": False, "watertighten": None}
        elif coupling_friction is None and name in BOTTLES:
            geometry = {
                "decompose_object_error_threshold": 0.0,
                "coacd_options": gs.options.CoacdOptions(threshold=0.02),
            }
        elif coupling_friction is not None:
            geometry = {"convexify": False}
        actor_friction = task.friction or 0.5
        if ipc:
            # The barrier requires positive separation from the table at frame zero.
            vertices = trimesh.load_mesh(asset).vertices
            bottom = (vertices @ frame[2, :3]).min() + frame[2, 3]
            frame[2, 3] += max(0.0, IPC_CONTACT_DISTANCE_M - bottom)
        entity = scene.add_entity(
            gs.morphs.Mesh(
                file=str(asset),
                pos=tuple(frame[:3, 3]),
                quat=tuple(quat(frame)),
                fixed=False,
                **geometry,
                decimate=False,
            ),
            material=gs.materials.Rigid(
                rho=density,
                friction=actor_friction,
                coup_friction=(
                    coupling_friction
                    if coupling_friction is not None
                    else actor_friction
                    if ipc
                    else 0.5
                ),
                needs_coup=ipc or coupling_friction is not None,
                coup_type="ipc_only" if ipc else None,
            ),
            surface=gs.surfaces.Default(
                color=color,
                roughness=props["roughness"],
                metallic=props["metallic"],
                smooth=True,
            ),
            name=name,
        )
        meshes.append(apply_visual(entity, name))
        actors.append(entity)
    return actors, meshes, densities


class UniVTACSceneHooks:
    """SceneHooks implementation for the UniVTAC benchmark suite."""

    def lighting(self) -> gs.options.VisOptions:
        return lighting()

    def add_support(self, scene: gs.Scene, *, ipc: bool = False) -> None:
        add_support(scene, ipc=ipc)

    def add_actors(
        self,
        scene: gs.Scene,
        task: BaseTask,
        coupling_friction: float | None,
        *,
        ipc: bool = False,
    ) -> SceneActors:
        entities, meshes, densities = add_actors(
            scene, task, coupling_friction, ipc=ipc
        )
        primary_name = next(iter(task.actors))
        contact_mesh = trimesh.load_mesh(ASSETS / (primary_name + ".obj"))
        return SceneActors(
            entities=entities,
            visual_meshes=meshes,
            densities=densities,
            contact_mesh=contact_mesh,
            primary_entity=entities[0],
        )

    def add_cameras(self, scene: gs.Scene, task: BaseTask) -> tuple[Any, Any]:
        # UniVTAC CameraCfg uses OpenGL camera axes and scalar-first quaternions.
        location, orientation, focal, aperture, near = {
            "grasp_classify": (
                (1.0, 0.0, 0.15),
                (0.5, 0.5, 0.5, 0.5),
                2.5,
                3.6,
                0.1,
            ),
            "insert_HDMI": (
                (0.74, 0.0, 0.066),
                (0.512, 0.512, 0.487, 0.487),
                2.5,
                3.6,
                0.1,
            ),
        }.get(
            task.name,
            ((0.554, 1.0, 0.15), (0.0, 0.0, 0.707, 0.707), 1.94, 2.688, 0.01),
        )
        axes = Rotation.from_quat(np.roll(orientation, -1)).as_matrix()
        head = scene.add_camera(
            res=(480, 270),
            pos=location,
            lookat=tuple(location - axes[:, 2]),
            up=tuple(axes[:, 1]),
            fov=float(np.rad2deg(2 * np.arctan(aperture * 270 / (2 * focal * 480)))),
            near=near,
            far=100.0,
            GUI=False,
        )
        wrist = scene.add_camera(res=(480, 270), GUI=False)
        return head, wrist

    def plate_geometry(self) -> dict[str, np.ndarray]:
        return plate_geometry()

    def recording_metadata(self, task: BaseTask) -> dict[str, Any]:
        return {
            "actor_materials": {name: MATERIALS[name] for name in task.actors},
            "lighting": MANIFEST["illumination"],
            "plate_material": "Cherry",
            "source_revision": "univtac/UniVTAC@0dafa10262e22f486f160a55d6f11aeab12d8e7b",
        }

    def initial_qpos(self, task: BaseTask) -> np.ndarray | None:
        del task
        return None

    def post_step_hooks(self, env: Environment) -> list[Callable[[Environment], None]]:
        del env
        return []

    def on_reset(self, env: Environment) -> None:
        del env


UNIVTAC_SCENE_HOOKS = UniVTACSceneHooks()
