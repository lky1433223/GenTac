"""Visual assets from the pinned UniVTAC USDs, independent of contact meshes."""

from __future__ import annotations

from functools import lru_cache

import genesis as gs
import numpy as np
import trimesh
from PIL import Image

from ...io.recording import ROOT, read_json

ASSETS = ROOT / "assets" / "univtac"
MANIFEST = read_json(ASSETS / "manifest.json")
MATERIALS = MANIFEST["materials"]
CHERRY = ASSETS / "source" / "scene" / "texture" / "Cherry"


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
