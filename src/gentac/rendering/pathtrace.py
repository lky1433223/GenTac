"""Mitsuba volumetric path-tracing tactile renderer."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .base import TactileFrame, TactileRenderer
from .camera import CameraSpec, PreparedOptics
from .cpu_raster import _project_surface, _refracted_samples, postprocess_cpu_frame
from .refraction import add_plate, rays


def trace(
    camera: CameraSpec,
    vertices: NDArray,
    triangles: NDArray,
    normals: NDArray,
    uv: NDArray,
    texture: NDArray,
    focal: float,
    span: NDArray,
    *,
    variant: str = "scalar_rgb",
) -> NDArray:
    """Trace a homogeneous gel or a side-lit acrylic and silicone stack in Mitsuba."""
    try:
        import mitsuba as mi
    except ImportError as error:
        raise RuntimeError("Install Mitsuba with uv sync --extra pathtrace") from error
    if mi.variant() not in (None, variant):
        raise RuntimeError(
            f"Run pathtrace in a separate process with Mitsuba {variant}"
        )
    mi.set_variant(variant)
    transform = mi.ScalarTransform4f

    def rgb(v: tuple[float, float, float] | NDArray) -> dict[str, object]:
        return {"type": "rgb", "value": list(v)}

    def ink(scale: float | tuple[float, float, float]) -> dict[str, object]:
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
    scene: dict[str, object] = {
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
        scene["sensor"].update(  # type: ignore[union-attr]
            type="thinlens",
            aperture_radius=camera.aperture_radius_m,
            focus_distance=camera.focus_distance_m,
        )
    if camera.plate:
        add_plate(mi, scene, camera, span, vertices, triangles, uv)
    else:
        sigma = camera.absorption_m_inv + camera.scattering_m_inv
        interface: dict[str, object] = {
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


class MitsubaPathtraceRenderer(TactileRenderer):
    """Volumetric path-tracing tactile renderer backed by Mitsuba 3."""

    def __init__(
        self,
        optics: PreparedOptics,
        *,
        variant: str = "scalar_rgb",
    ) -> None:
        """Precompute refracted rays for aligned geometry and store Mitsuba variant."""
        super().__init__(optics)
        camera = optics.camera
        if camera.profile != "pathtrace":
            raise ValueError(
                "MitsubaPathtraceRenderer requires the pathtrace camera profile"
            )
        self.variant = variant
        self.origins, self.refracted, self.power = rays(
            optics.slopes,
            optics.camera_z,
            camera.interface_z_m,
            camera.ior,
            camera.plate,
        )

    def render_frame(
        self, contact_vertices: NDArray, frame_index: int = 0
    ) -> TactileFrame:
        """Trace a single contact-surface mesh frame with Mitsuba volpath."""
        self.validate_frame(contact_vertices)
        optics = self.optics
        camera = optics.camera
        frame = np.asarray(contact_vertices, dtype=np.float64)
        z = frame[:, 2] - optics.camera_z
        projected = optics.focal_px * self._project_points(frame) + optics.principal_px
        sample, interpolate, overlap = _project_surface(
            projected, optics.triangles, z, optics.px, optics.py
        )
        valid = sample >= 0
        inv_depth = interpolate(1 / z)
        depth = 1 / inv_depth
        face_xyz = frame[optics.triangles]
        normals = np.cross(
            face_xyz[:, 2] - face_xyz[:, 0], face_xyz[:, 1] - face_xyz[:, 0]
        )
        surface_normals = np.zeros_like(frame)
        np.add.at(
            surface_normals, optics.triangles.ravel(), np.repeat(normals, 3, axis=0)
        )
        ray = self.refracted[valid]
        xyz, _distance, _uv, vertex_n, smooth = _refracted_samples(
            frame,
            optics.triangles,
            sample[valid],
            normals,
            surface_normals,
            optics.material_uv,
            self.origins[valid],
            ray,
        )
        depth[valid] = xyz[:, 2] - optics.camera_z
        traced = trace(
            camera,
            frame,
            optics.triangles,
            vertex_n,
            optics.material_uv,
            optics.texture,
            optics.focal_px,
            optics.material_span,
            variant=self.variant,
        )
        shaded = traced[valid] * camera.exposure
        return postprocess_cpu_frame(
            optics,
            shaded,
            valid,
            depth,
            sample,
            normals,
            smooth,
            frame_index,
            overlap,
        )
