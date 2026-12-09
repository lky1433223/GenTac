"""Direct lighting and optional volumetric transport in the sensor frame."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from .shadow import boundary_topology, visible_from_led

if TYPE_CHECKING:
    from .tactile_camera import CameraSpec


def _cos(a, b):
    return np.maximum(np.einsum("ij,ij->i", a, b), 0)


def direct_light(
    camera: "CameraSpec",
    vertices: NDArray,
    triangles: NDArray,
    points: NDArray,
    normals: NDArray,
    view: NDArray,
    distance: NDArray,
    transmission: NDArray,
    span: NDArray,
) -> NDArray:
    """Evaluate cosine LEDs, Beer extinction and a diffuse/GGX coating mixture."""
    sigma = camera.absorption_m_inv + camera.scattering_m_inv
    nv = _cos(normals, view)
    alpha2 = camera.roughness**2

    def smith(cosine):
        return cosine + np.sqrt(alpha2 + (1 - alpha2) * cosine**2)

    result = np.zeros_like(points)
    diffuse = (1 - camera.gloss) * np.asarray(camera.diffuse_rgb) / np.pi

    def samples():
        if camera.plate:
            from .plate_optics import edge_samples

            yield from edge_samples(camera, span, points)
        else:
            for led in camera.leds:
                delta = led.position_m - points
                r = np.linalg.norm(delta, axis=1)
                light = delta / r[:, None]
                emit = np.maximum(-(light @ led.axis), 0)
                yield (
                    np.asarray(led.position_m),
                    led.rgb,
                    light,
                    emit * (0.01 / r) ** 2 * np.exp(-sigma * r),
                )

    topology = boundary_topology(triangles)
    for pos, rgb, light, power in samples():
        nl = _cos(normals, light)
        # Raster visibility approximates the two refracted segments by their chord.
        visible = visible_from_led(vertices, triangles, points, pos, topology)
        intensity = visible * nl * power
        half = view + light
        half /= np.maximum(np.linalg.norm(half, axis=1, keepdims=True), 1e-12)
        nh = _cos(normals, half)
        # Unit-reflectance microfacets (F=1), mixed by coated area fraction.
        distribution = alpha2 / (np.pi * (1 + (alpha2 - 1) * nh**2) ** 2)
        spec = camera.gloss * distribution / (smith(nl) * smith(nv))
        result += intensity[:, None] * rgb * (diffuse + spec[:, None])
    throughput = (nv > 0) * transmission * np.exp(-sigma * distance) / camera.ior**2
    return result * throughput[:, None]


def trace(
    camera: "CameraSpec",
    vertices: NDArray,
    triangles: NDArray,
    normals: NDArray,
    uv: NDArray,
    texture: NDArray,
    focal: float,
    span: NDArray,
) -> NDArray:
    """Trace a homogeneous gel or a side-lit acrylic and silicone stack in Mitsuba."""
    try:
        import mitsuba as mi
    except ImportError as error:
        raise RuntimeError("Install Mitsuba with uv sync --extra pathtrace") from error
    if mi.variant() not in (None, "scalar_rgb"):
        raise RuntimeError(
            "Run pathtrace in a separate process with Mitsuba scalar_rgb"
        )
    mi.set_variant("scalar_rgb")
    transform = mi.ScalarTransform4f

    def rgb(v):
        return {"type": "rgb", "value": list(v)}

    def ink(scale):
        # Match the rasterizer's endpoint-based bilinear UV sampling.
        return {
            "type": "bitmap",
            "bitmap": mi.Bitmap(
                np.ascontiguousarray(texture * scale, dtype=np.float32)
            ),
            "raw": True,
            "wrap_mode": "clamp",
            "filter_type": "bilinear",
        }

    bsdf = mi.load_dict(
        {
            "type": "blendbsdf",
            "weight": camera.gloss,
            "diffuse": {"type": "diffuse", "reflectance": ink(camera.diffuse_rgb)},
            "metal": {
                "type": "roughconductor",
                "material": "none",
                "distribution": "ggx",
                "alpha": camera.roughness,
                "specular_reflectance": ink(1.0),
            },
        }
    )
    props = mi.Properties()
    props["bsdf"] = bsdf
    mesh = mi.Mesh(
        "coating",
        len(vertices),
        len(triangles),
        props,
        has_vertex_normals=True,
        has_vertex_texcoords=True,
    )
    params = mi.traverse(mesh)
    params["vertex_positions"] = vertices.astype(np.float32).ravel()
    params["faces"] = triangles[:, ::-1].astype(np.uint32).ravel()
    params["vertex_normals"] = normals.astype(np.float32).ravel()
    size = np.array(texture.shape[1::-1])
    params["vertex_texcoords"] = (
        ((uv * (size - 1) + 0.5) / size).astype(np.float32).ravel()
    )
    params.update()
    scene = {
        "type": "scene",
        "integrator": {"type": "volpath", "max_depth": camera.max_depth},
        "coating": mesh,
        "sensor": {
            "type": "perspective",
            "fov_axis": "x",
            "fov": float(np.degrees(2 * np.arctan(camera.width_px / (2 * focal)))),
            "near_clip": 1e-5,
            "far_clip": 1.0,
            "to_world": transform.translate([0, 0, -camera.standoff_m])
            @ transform.scale([-1, -1, 1]),
            "film": {
                "type": "hdrfilm",
                "width": camera.width_px,
                "height": camera.height_px,
                "rfilter": {"type": "box"},
            },
        },
    }
    if camera.aperture_radius_m:
        scene["sensor"].update(
            type="thinlens",
            aperture_radius=camera.aperture_radius_m,
            focus_distance=camera.focus_distance_m,
        )
    if camera.plate:
        from .plate_optics import add_plate

        add_plate(mi, scene, camera, span, vertices, triangles, uv)
    else:
        sigma = camera.absorption_m_inv + camera.scattering_m_inv
        interface = {
            "type": "rectangle",
            "to_world": transform.translate([0, 0, camera.interface_z_m])
            @ transform.rotate([1, 0, 0], 180)
            @ transform.scale(0.1),
            "bsdf": {"type": "dielectric", "int_ior": camera.ior, "ext_ior": 1.0}
            if camera.ior != 1
            else {"type": "null"},
        }
        if sigma:
            interface["interior"] = {
                "type": "homogeneous",
                "sigma_t": float(sigma),
                "albedo": camera.scattering_m_inv / sigma,
            }
        scene["window"] = interface
        for i, led in enumerate(camera.leds):
            pos = np.array(led.position_m)
            up = [0, 1, 0] if abs(led.axis[1]) < 0.95 else [1, 0, 0]
            area = np.pi * camera.led_radius_m**2
            scene[f"led_{i}"] = {
                "type": "disk",
                "to_world": transform.look_at(origin=pos, target=pos + led.axis, up=up)
                @ transform.scale(camera.led_radius_m),
                "emitter": {
                    "type": "area",
                    "radiance": rgb(np.asarray(led.rgb) * 0.01**2 / area),
                },
            }
    image = mi.render(mi.load_dict(scene), spp=camera.spp, seed=camera.seed)
    return np.asarray(image).copy()
