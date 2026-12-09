"""Planar acrylic light guide with optically coupled rectangular edge emitters."""

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from .refraction import fresnel

if TYPE_CHECKING:
    from .tactile_camera import CameraSpec


def _medium(mi, material):
    sigma = material.absorption_m_inv + material.scattering_m_inv
    if not sigma:
        return None
    return mi.load_dict(
        {
            "type": "homogeneous",
            "sigma_t": float(sigma),
            "albedo": material.scattering_m_inv / sigma,
        }
    )


def _boundary(mi, inside, outside, interior, exterior=None):
    # The normal points from the interior medium to the exterior medium.
    spec = {
        "bsdf": mi.load_dict(
            {"type": "dielectric", "int_ior": inside, "ext_ior": outside}
            if inside != outside
            else {"type": "null"}
        )
    }
    if interior is not None:
        spec["interior"] = interior
    if exterior is not None:
        spec["exterior"] = exterior
    return spec


def _wall(mi, vertices, triangles, uv, span, boundary):
    # Connect the deformed perimeter to the fixed, bonded perimeter at z=0.
    edges = np.concatenate(
        [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
    )
    _, first, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True
    )
    rim = edges[first[counts == 1]]
    ids, idx = np.unique(rim, return_inverse=True)
    a, b = idx.reshape(-1, 2).T
    n = len(ids)
    xyz = np.vstack(
        [vertices[ids], np.column_stack(((uv[ids] - 0.5) * span, np.zeros(n)))]
    )
    faces = np.vstack(
        [np.column_stack((a, a + n, b + n)), np.column_stack((a, b + n, b))]
    )
    props = mi.Properties()
    for key, obj in boundary.items():
        props[key] = obj
    mesh = mi.Mesh("silicone_walls", len(xyz), len(faces), props)
    params = mi.traverse(mesh)
    params["vertex_positions"] = xyz.astype(np.float32).ravel()
    params["faces"] = faces.astype(np.uint32).ravel()
    params.update()
    return mesh


def add_plate(
    mi: Any,
    scene: dict,
    camera: "CameraSpec",
    span: NDArray,
    vertices: NDArray,
    triangles: NDArray,
    uv: NDArray,
) -> None:
    """Build one shared bond interface, a finite light guide and a closed gel perimeter."""
    plate = camera.plate
    t = plate.thickness_m
    pmma = _medium(mi, plate)
    gel = _medium(mi, camera)
    air_face = _boundary(mi, plate.ior, 1.0, pmma)
    bond = _boundary(mi, plate.ior, camera.ior, pmma, gel)
    transform = mi.ScalarTransform4f
    scale = transform.scale([span[0] / 2, span[1] / 2, 1])
    scene["plate_bottom"] = {
        "type": "rectangle",
        "to_world": transform.translate([0, 0, -t])
        @ transform.rotate([1, 0, 0], 180)
        @ scale,
        **air_face,
    }
    scene["bond"] = {"type": "rectangle", "to_world": scale, **bond}
    scene["gel_sides"] = _wall(
        mi, vertices, triangles, uv, span, _boundary(mi, camera.ior, 1.0, gel)
    )
    lights = {l.edge: l for l in camera.edge_lights}
    for edge in ("+x", "-x", "+y", "-y"):
        axis = int(edge[1] == "y")
        inward = np.eye(3)[axis] * (-1 if edge[0] == "+" else 1)
        center = -inward * span[axis] / 2
        center[2] = -t / 2
        length = span[1 - axis]
        horizontal = np.cross([0.0, 0.0, 1.0], inward)
        label = ("positive_" if edge[0] == "+" else "negative_") + edge[1]
        pieces = [(0.0, 0.0, length, t)]
        if edge in lights:
            light = lights[edge]
            center, inward, horizontal = light.frame(span, t)
            w, h = light.width_m, light.height_m
            tr = transform.look_at(origin=center, target=center + inward, up=[0, 0, 1])
            # Emitting aperture replaces the covered sidewall; no overlapping faces.
            scene["emitter_" + label] = {
                "type": "rectangle",
                "to_world": tr @ transform.scale([w / 2, h / 2, 1]),
                "bsdf": {"type": "diffuse", "reflectance": 0.0},
                "emitter": {
                    "type": "area",
                    "radiance": {
                        "type": "rgb",
                        "value": list(np.array(light.rgb) * 1e-4 / (w * h)),
                    },
                },
            }
            pieces = []
            for sign in (-1, 1):
                pieces.extend(
                    [
                        (sign * (length + w) / 4, 0.0, (length - w) / 2, t),
                        (0.0, sign * (t + h) / 4, w, (t - h) / 2),
                    ]
                )
        for j, (dx, dz, width, height) in enumerate(pieces):
            if min(width, height) < 1e-8:
                continue
            origin = center + horizontal * dx + [0.0, 0.0, dz]
            tr = transform.look_at(origin=origin, target=origin - inward, up=[0, 0, 1])
            scene[f"side_{label}_{j}"] = {
                "type": "rectangle",
                "to_world": tr @ transform.scale([width / 2, height / 2, 1]),
                **air_face,
            }


def edge_emitters(
    camera: "CameraSpec", span: NDArray
) -> Iterator[tuple[NDArray, NDArray, tuple[float, float, float], float]]:
    """Yield identical aperture centers, axes, colors and weights on CPU and CUDA."""
    plate = camera.plate
    for led in camera.edge_lights:
        center, axis, tangent = led.frame(span, plate.thickness_m)
        nx, ny = camera.edge_grid(led)
        # RGB is integrated over the aperture, independent of sampling density.
        weight = 1e-4 / (nx * ny)
        for i in range(nx):
            u = (2 * i + 1 - nx) / (2 * nx)
            for j in range(ny):
                v = (2 * j + 1 - ny) / (2 * ny)
                pos = center + tangent * (led.width_m * u) + [0, 0, led.height_m * v]
                yield pos, axis, led.rgb, weight


def edge_samples(
    camera: "CameraSpec", span: NDArray, points: NDArray
) -> Iterator[tuple[NDArray, tuple[float, float, float], NDArray, NDArray]]:
    """Integrate each aperture on its own uniform grid of equal-area cells."""
    plate = camera.plate
    np_, ng = plate.ior, camera.ior
    z = points[:, 2]
    for pos, axis, rgb, weight in edge_emitters(camera, span):
        xy = pos[:2] - points[:, :2]
        radius = np.maximum(np.linalg.norm(xy, axis=1), 1e-14)
        depth = -pos[2]
        # Solve for the shared tangential optical momentum at z=0.
        lo = np.zeros_like(radius)
        hi = np.full_like(radius, min(np_, ng))
        for _ in range(22):
            p = (lo + hi) * 0.5
            lateral = p * (depth / np.sqrt(np_**2 - p * p) + z / np.sqrt(ng**2 - p * p))
            lo, hi = (
                np.where(lateral < radius, p, lo),
                np.where(lateral < radius, hi, p),
            )
        cp = np.sqrt(1 - (p / np_) ** 2)
        cg = np.sqrt(1 - (p / ng) ** 2)
        direction = xy / radius[:, None]
        light = np.column_stack((direction * (p / ng)[:, None], -cg))
        emit = np.maximum(0, -(direction @ axis[:2]) * p / np_)
        # Convert the vertical source area to solid angle in silicone.
        # d(radius)/dp accounts for differential refraction at the bond.
        derivative = depth / (np_ * cp**3) + z / (ng * cg**3)
        spread = p / (radius * derivative * cp * cg * np_**2)
        loss = (plate.absorption_m_inv + plate.scattering_m_inv) * depth / cp
        loss += (camera.absorption_m_inv + camera.scattering_m_inv) * z / cg
        intensity = emit * spread * fresnel(np_, ng, cp, cg) * np.exp(-loss) * weight
        yield pos, rgb, light, intensity
