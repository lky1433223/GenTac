"""Export OpenViTac USD/USDA and tetrahedral mesh assets into assets/openvitac/."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = ROOT / "third_party" / "OpenViTac" / "assets"
OUT_ROOT = ROOT / "assets" / "openvitac"


def _read_usda(path: Path) -> str:
    """Return ASCII USDA text for a ``.usda`` or binary ``.usd`` file."""
    raw = path.read_bytes()
    if raw.startswith(b"PXR-USDC"):
        result = subprocess.run(
            ["/usr/bin/usdcat", str(path)],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout
    return raw.decode("utf-8", errors="replace")


def _parse_float_tuples(text: str) -> np.ndarray:
    """Parse USD array of ``(a, b, ...)`` tuples into a 2D float64 array."""
    rows = re.findall(r"\(([^()]+)\)", text)
    if not rows:
        return np.empty((0, 0), dtype=np.float64)
    return np.array(
        [[float(v.strip()) for v in row.split(",") if v.strip()] for row in rows],
        dtype=np.float64,
    )


def _parse_int_list(text: str) -> np.ndarray:
    """Parse USD array of integers."""
    nums = re.findall(r"-?\d+", text)
    return np.array([int(v) for v in nums], dtype=np.int64)


def _extract_array_block(body: str, attr_pattern: str) -> str | None:
    """Extract the ``[...]`` payload for a USD array attribute."""
    match = re.search(attr_pattern + r"\s*=\s*\[", body)
    if match is None:
        return None
    start = match.end()
    depth = 1
    idx = start
    while idx < len(body) and depth > 0:
        ch = body[idx]
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        idx += 1
    return body[start : idx - 1]


def _extract_vec(body: str, attr_pattern: str) -> np.ndarray | None:
    """Extract a single ``(x, y, ...)`` tuple attribute."""
    match = re.search(attr_pattern + r"\s*=\s*\(([^()]+)\)", body)
    if match is None:
        return None
    return np.array(
        [float(v.strip()) for v in match.group(1).split(",") if v.strip()],
        dtype=np.float64,
    )


def _xform_matrix(body: str) -> np.ndarray:
    """Compute the 4x4 column-vector local-to-parent transform of a USD prim."""
    # Only inspect direct attributes before any nested `def ` / `over ` block.
    nested = re.search(r"\n\s*(?:def|over|class)\s+", body)
    head = body[: nested.start()] if nested else body

    order_match = re.search(r"xformOpOrder\s*=\s*\[([^\]]*)\]", head)
    if order_match is None:
        ops = [
            "xformOp:transform",
            "xformOp:translate",
            "xformOp:orient",
            "xformOp:rotateXYZ",
            "xformOp:rotateX",
            "xformOp:rotateY",
            "xformOp:rotateZ",
            "xformOp:scale",
        ]
    else:
        ops = re.findall(r'"([^"]+)"', order_match.group(1))

    mat = np.eye(4, dtype=np.float64)
    for op in ops:
        if op.startswith("!invert!"):
            invert = True
            op_name = op[len("!invert!") :]
        else:
            invert = False
            op_name = op
        escaped = re.escape(op_name)
        step = np.eye(4, dtype=np.float64)
        if op_name.startswith("xformOp:transform"):
            m_match = re.search(
                escaped + r"\s*=\s*\(\s*(\([^;]+?\))\s*\)", head, flags=re.DOTALL
            )
            if m_match:
                rows = _parse_float_tuples(m_match.group(1))
                if rows.shape == (4, 4):
                    # USD stores row-vector matrices; transpose for column-vector use.
                    step = rows.T
        elif op_name.startswith("xformOp:translate"):
            vec = _extract_vec(head, escaped)
            if vec is not None and vec.size == 3:
                step[:3, 3] = vec
        elif op_name.startswith("xformOp:orient"):
            q = _extract_vec(head, escaped)
            if q is not None and q.size == 4:
                # USD quatd/quatf is (w, x, y, z) -> scipy expects (x, y, z, w).
                step[:3, :3] = Rotation.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
        elif op_name.startswith("xformOp:rotateXYZ"):
            r = _extract_vec(head, escaped)
            if r is not None and r.size == 3:
                step[:3, :3] = Rotation.from_euler("xyz", r, degrees=True).as_matrix()
        elif op_name.startswith("xformOp:rotateZYX"):
            r = _extract_vec(head, escaped)
            if r is not None and r.size == 3:
                step[:3, :3] = Rotation.from_euler("zyx", r, degrees=True).as_matrix()
        elif op_name.startswith("xformOp:rotateX"):
            m = re.search(escaped + r"\s*=\s*([-+0-9.eE]+)", head)
            if m:
                step[:3, :3] = Rotation.from_euler(
                    "x", float(m.group(1)), degrees=True
                ).as_matrix()
        elif op_name.startswith("xformOp:rotateY"):
            m = re.search(escaped + r"\s*=\s*([-+0-9.eE]+)", head)
            if m:
                step[:3, :3] = Rotation.from_euler(
                    "y", float(m.group(1)), degrees=True
                ).as_matrix()
        elif op_name.startswith("xformOp:rotateZ"):
            m = re.search(escaped + r"\s*=\s*([-+0-9.eE]+)", head)
            if m:
                step[:3, :3] = Rotation.from_euler(
                    "z", float(m.group(1)), degrees=True
                ).as_matrix()
        elif op_name.startswith("xformOp:scale"):
            s = _extract_vec(head, escaped)
            if s is not None and s.size == 3:
                step[0, 0], step[1, 1], step[2, 2] = s
        if invert:
            step = np.linalg.inv(step)
        mat = mat @ step
    return mat


def _iter_prim_blocks(text: str) -> list[tuple[str, str, str, int, int]]:
    """Return top-level ``(kind, type_name, prim_name, body_start, body_end)`` blocks."""
    blocks: list[tuple[str, str, str, int, int]] = []
    pattern = re.compile(
        r'(?:^|\n)[ \t]*(def|over)\s+(?:([A-Za-z0-9_]+)\s+)?"([^"]+)"[^{]*\{',
        flags=re.MULTILINE,
    )
    pos = 0
    while pos < len(text):
        match = pattern.search(text, pos)
        if match is None:
            break
        body_start = match.end()
        depth = 1
        idx = body_start
        while idx < len(text) and depth > 0:
            ch = text[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            idx += 1
        body_end = idx - 1
        blocks.append(
            (match.group(1), match.group(2) or "", match.group(3), body_start, body_end)
        )
        pos = idx
    return blocks


def _extract_material(text: str) -> dict[str, Any]:
    """Extract representative PBR material values from USDA text."""
    color = None
    for pat in (
        r"inputs:diffuse_color_constant",
        r"inputs:diffuseColor",
        r"inputs:base_color_constant",
        r"primvars:displayColor\s*=\s*\[",
    ):
        vec = _extract_vec(text, pat)
        if vec is not None and vec.size == 3:
            color = np.clip(vec, 0.0, 1.0)
            break
    if color is None:
        color = np.array([0.72, 0.72, 0.72], dtype=np.float64)

    metallic = 0.0
    for pat in (r"inputs:metallic_constant", r"inputs:metallic"):
        m = re.search(pat + r"\s*=\s*([-+0-9.eE]+)", text)
        if m:
            metallic = float(np.clip(float(m.group(1)), 0.0, 1.0))
            break

    roughness = 0.5
    for pat in (
        r"inputs:reflection_roughness_constant",
        r"inputs:roughness",
    ):
        m = re.search(pat + r"\s*=\s*([-+0-9.eE]+)", text)
        if m:
            roughness = float(np.clip(float(m.group(1)), 0.0, 1.0))
            break

    alpha = 1.0
    for pat in (r"inputs:opacity_constant", r"inputs:opacity"):
        m = re.search(pat + r"\s*=\s*([-+0-9.eE]+)", text)
        if m:
            alpha = float(np.clip(float(m.group(1)), 0.0, 1.0))
            break

    tex_match = re.search(r"inputs:(?:diffuse_texture|file)\s*=\s*@([^@]+)@", text)
    texture = tex_match.group(1) if tex_match else None
    return {
        "srgb8": [round(float(c) * 255) for c in color],
        "metallic": metallic,
        "roughness": roughness,
        "alpha": alpha,
        "texture": texture,
    }


def _collect_meshes(
    text: str, parent_mat: np.ndarray, out: list[trimesh.Trimesh]
) -> None:
    """Recursively collect transformed trimesh objects from USD Mesh/Cube prims."""
    for _, type_name, _, start, end in _iter_prim_blocks(text):
        body = text[start:end]
        local_mat = _xform_matrix(body)
        world_mat = parent_mat @ local_mat
        if type_name == "Mesh":
            pts_raw = _extract_array_block(body, r"point3[fd]\[\]\s+points")
            cnt_raw = _extract_array_block(body, r"int\[\]\s+faceVertexCounts")
            idx_raw = _extract_array_block(body, r"int\[\]\s+faceVertexIndices")
            if pts_raw and cnt_raw and idx_raw:
                pts = _parse_float_tuples(pts_raw)
                counts = _parse_int_list(cnt_raw)
                indices = _parse_int_list(idx_raw)
                tris = []
                cursor = 0
                for c in counts:
                    poly = indices[cursor : cursor + c]
                    cursor += c
                    for k in range(1, c - 1):
                        tris.append([poly[0], poly[k], poly[k + 1]])
                if pts.size > 0 and tris:
                    verts_h = np.c_[pts, np.ones(len(pts))]
                    verts = (verts_h @ world_mat.T)[:, :3]
                    faces = np.asarray(tris, dtype=np.int32)
                    if np.linalg.det(world_mat[:3, :3]) < 0:
                        faces = faces[:, [0, 2, 1]]
                    out.append(
                        trimesh.Trimesh(vertices=verts, faces=faces, process=False)
                    )
        elif type_name == "Cube":
            size_m = re.search(r"double\s+size\s*=\s*([-+0-9.eE]+)", body)
            size = float(size_m.group(1)) if size_m else 2.0
            box = trimesh.creation.box(extents=(size, size, size))
            box.apply_transform(world_mat)
            out.append(box)
        elif type_name == "Cylinder":
            rad_m = re.search(r"double\s+radius\s*=\s*([-+0-9.eE]+)", body)
            h_m = re.search(r"double\s+height\s*=\s*([-+0-9.eE]+)", body)
            rad = float(rad_m.group(1)) if rad_m else 1.0
            height = float(h_m.group(1)) if h_m else 2.0
            cyl = trimesh.creation.cylinder(radius=rad, height=height)
            cyl.apply_transform(world_mat)
            out.append(cyl)
        else:
            _collect_meshes(body, world_mat, out)


def _tet_boundary_mesh(tet_path: Path) -> trimesh.Trimesh:
    """Extract outward-oriented boundary triangle mesh from a ``*_tet.npz`` file."""
    with np.load(tet_path) as data:
        v_key = "verts" if "verts" in data else "vertices"
        verts = np.asarray(data[v_key], dtype=np.float64)
        tets = np.asarray(data["tets"], dtype=np.int64)

    # All 4 faces per tet, with their opposite vertex index.
    face_specs = (
        (0, 1, 2, 3),
        (0, 1, 3, 2),
        (0, 2, 3, 1),
        (1, 2, 3, 0),
    )
    face_count: dict[tuple[int, int, int], tuple[int, int, int, int]] = {}
    duplicates: set[tuple[int, int, int]] = set()
    for tet in tets:
        for i0, i1, i2, opp in face_specs:
            v0, v1, v2, vo = int(tet[i0]), int(tet[i1]), int(tet[i2]), int(tet[opp])
            key = tuple(sorted((v0, v1, v2)))
            if key in duplicates:
                continue
            if key in face_count:
                del face_count[key]
                duplicates.add(key)
            else:
                face_count[key] = (v0, v1, v2, vo)

    faces = []
    for v0, v1, v2, vo in face_count.values():
        p0, p1, p2, po = verts[v0], verts[v1], verts[v2], verts[vo]
        normal = np.cross(p1 - p0, p2 - p0)
        # Ensure normal points away from the opposite interior vertex.
        if float(np.dot(normal, po - p0)) > 0.0:
            faces.append((v0, v2, v1))
        else:
            faces.append((v0, v1, v2))

    # Compact to boundary vertices only.
    faces_arr = np.asarray(faces, dtype=np.int64)
    used, inverse = np.unique(faces_arr, return_inverse=True)
    b_verts = verts[used]
    b_faces = inverse.reshape(-1, 3).astype(np.int32)
    return trimesh.Trimesh(vertices=b_verts, faces=b_faces, process=False)


def _export_visual_npz(mesh: trimesh.Trimesh, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        vertices=np.asarray(mesh.vertices, dtype=np.float32),
        faces=np.asarray(mesh.faces, dtype=np.int32),
        normals=np.asarray(mesh.vertex_normals, dtype=np.float32),
    )


def _export_collision_obj(mesh: trimesh.Trimesh, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(out_path, file_type="obj")


def main() -> None:
    sys.path.insert(
        0, str(ROOT / "third_party" / "OpenViTac" / "packages" / "spec" / "src")
    )
    sys.path.insert(
        0, str(ROOT / "third_party" / "OpenViTac" / "packages" / "tasks" / "src")
    )
    from openvitac_tasks.prefabricated import TASKS

    usd_refs: set[str] = set()
    tet_refs: set[str] = set()
    for task in TASKS.values():
        # Include both nominal actors and sampled variants across a few seeds.
        actor_pool = list(task.actors)
        for seed in range(6):
            rand = task.setup(seed)
            if rand.actors:
                actor_pool.extend(rand.actors)
        for actor in actor_pool:
            usd_refs.add(actor.usd)
            if actor.tactile_mesh:
                tet_refs.add(actor.tactile_mesh)
            if actor.uipc_fixed_mesh:
                tet_refs.add(actor.uipc_fixed_mesh)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "source": "third_party/OpenViTac/assets",
        "illumination": {
            "ambient_light": [0.35, 0.35, 0.35],
            "lights": [
                {
                    "type": "directional",
                    "dir": [-0.35, -0.45, -0.82],
                    "color": [1.0, 0.99, 0.97],
                    "intensity": 3.2,
                },
                {
                    "type": "directional",
                    "dir": [0.6, 0.3, -0.74],
                    "color": [0.85, 0.9, 1.0],
                    "intensity": 1.4,
                },
            ],
        },
        "collision": {},
        "visual": {},
        "tet": {},
        "materials": {},
        "tool_geometries": {
            "franka_panda_gsmini": {
                "ee_link": "panda_hand",
                "center_in_ee": [-0.000081645, -0.000229411, 0.118181646],
                "pad_normal_in_ee": [0.0, 1.0, 0.0],
                "pad_extent": [0.02075, 0.004, 0.02525],
                "pad_gap_closed": 0.007127577,
                "open_travel": 0.039999999,
                "finger_count": 2,
                "finger_q": [0.0, 0.04],
                "closed_at_upper": False,
            },
            "franka_panda_xense": {
                "ee_link": "panda_hand",
                "center_in_ee": [0.0, 0.0, 0.125],
                "pad_normal_in_ee": [0.0, 1.0, 0.0],
                "pad_extent": [0.017476, 0.002082, 0.029366],
                "pad_gap_closed": 0.002,
                "open_travel": 0.04,
                "finger_count": 2,
                "finger_q": [0.0, 0.04],
                "closed_at_upper": False,
            },
        },
    }

    # 1. Export all tetrahedral meshes -> collision .obj + tet .npz
    for rel in sorted(tet_refs):
        src = SOURCE_ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing tet mesh: {src}")
        mesh = _tet_boundary_mesh(src)
        stem = str(Path(rel).with_suffix(""))
        obj_rel = f"collision/{stem}.obj"
        tet_rel = f"tet/{rel}"
        _export_collision_obj(mesh, OUT_ROOT / obj_rel)
        (OUT_ROOT / tet_rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, OUT_ROOT / tet_rel)
        manifest["collision"][rel] = obj_rel
        manifest["tet"][rel] = tet_rel
        print(
            f"[tet] {rel} -> {obj_rel} "
            f"(verts={len(mesh.vertices)}, faces={len(mesh.faces)}, "
            f"extents={np.round(mesh.extents, 4).tolist()})"
        )

    # 2. Export all USD/USDA visual meshes -> visual .npz + fallback collision .obj
    for rel in sorted(usd_refs):
        src = SOURCE_ROOT / rel
        if not src.is_file():
            raise FileNotFoundError(f"Missing USD asset: {src}")
        text = _read_usda(src)
        mat = _extract_material(text)
        meshes: list[trimesh.Trimesh] = []
        _collect_meshes(text, np.eye(4, dtype=np.float64), meshes)
        stem = str(Path(rel).with_suffix(""))
        manifest["materials"][rel] = mat
        if meshes:
            combined = (
                trimesh.util.concatenate(meshes) if len(meshes) > 1 else meshes[0]
            )
            vis_rel = f"visual/{stem}.npz"
            _export_visual_npz(combined, OUT_ROOT / vis_rel)
            manifest["visual"][rel] = vis_rel
            obj_rel = f"collision/{stem}.obj"
            _export_collision_obj(combined, OUT_ROOT / obj_rel)
            manifest["collision"][rel] = obj_rel
            print(
                f"[usd] {rel} -> {vis_rel} "
                f"(verts={len(combined.vertices)}, faces={len(combined.faces)}, "
                f"extents={np.round(combined.extents, 4).tolist()}, srgb={mat['srgb8']})"
            )
        else:
            print(f"[usd] WARNING: no mesh primitives extracted from {rel}")

    with (OUT_ROOT / "manifest.json").open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
    print(f"Wrote {OUT_ROOT / 'manifest.json'}")


if __name__ == "__main__":
    main()
