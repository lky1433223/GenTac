"""CPU NumPy refractive rasterizer and analytic tactile renderer."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from .base import TactileFrame, TactileRenderer
from .camera import CameraSpec, PreparedOptics
from .imager import readout, resample
from .refraction import edge_samples, rays
from .shadow import boundary_topology, rasterize, visible_from_led


def _cos(a: NDArray, b: NDArray) -> NDArray:
    return np.maximum(np.einsum("ij,ij->i", a, b), 0)


def _sample_texture(texture: NDArray, uv: NDArray) -> NDArray:
    height, width, _ = texture.shape
    x, y = (np.clip(uv, 0, 1) * [width - 1, height - 1]).T
    x0, y0 = x.astype(int), y.astype(int)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    dx, dy = (x - x0)[:, None], (y - y0)[:, None]
    top = (1 - dx) * texture[y0, x0] + dx * texture[y0, x1]
    bottom = (1 - dx) * texture[y1, x0] + dx * texture[y1, x1]
    return (1 - dy) * top + dy * bottom


def _unit_vectors(vectors: NDArray) -> NDArray:
    lengths = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, lengths, out=np.zeros_like(vectors), where=lengths > 0)


def _project_surface(
    projected: NDArray, triangles: NDArray, z: NDArray, px: NDArray, py: NDArray
) -> tuple[NDArray, Callable[[NDArray], NDArray], bool]:
    """Use the fast planar interpolator unless the projection folds over itself."""
    from matplotlib.tri import LinearTriInterpolator, Triangulation

    corners = projected[triangles]
    u, v = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    if np.all(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0] > 1e-12):
        try:
            mesh = Triangulation(*projected.T, triangles.copy())
            sample = mesh.get_trifinder()(px, py)
        except RuntimeError:
            pass
        else:

            def interpolate(values: NDArray) -> NDArray:
                return LinearTriInterpolator(mesh, values)(px, py).filled(np.nan)

            return sample, interpolate, False

    height, width = px.shape
    sample, weights = rasterize(projected, triangles, 1 / z, width, height)
    valid = sample >= 0
    indices = triangles[sample[valid]]
    barycentric = weights[valid]

    def visible(values: NDArray) -> NDArray:
        output = np.full(px.shape, np.nan)
        output[valid] = np.einsum("ij,ij->i", barycentric, values[indices])
        return output

    return sample, visible, True


def _refracted_samples(
    frame: NDArray,
    triangles: NDArray,
    face_ids: NDArray,
    normals: NDArray,
    surface_normals: NDArray,
    material_uv: NDArray,
    start: NDArray,
    ray: NDArray,
) -> tuple[NDArray, NDArray, NDArray, NDArray, NDArray]:
    """Intersect refracted pixel rays with hit triangles and interpolate UV and normals."""
    ids = triangles[face_ids]
    face = normals[face_ids]
    denom = np.einsum("ij,ij->i", ray, face)
    distance = np.einsum("ij,ij->i", frame[ids[:, 0]] - start, face) / denom
    if not np.isfinite(distance).all() or np.any(distance <= 0):
        raise ValueError("Degenerate refracted ray intersection")
    xyz = start + distance[:, None] * ray
    local = frame[ids]
    weights = np.empty_like(xyz)
    for corner in range(3):
        cross = np.cross(
            local[:, (corner + 2) % 3] - xyz, local[:, (corner + 1) % 3] - xyz
        )
        weights[:, corner] = np.einsum("ij,ij->i", cross, face)
    weights = np.maximum(weights, 0)
    weights /= weights.sum(axis=1, keepdims=True)
    uv = np.einsum("ij,ijk->ik", weights, material_uv[ids])
    vertex_n = _unit_vectors(surface_normals)
    smooth = _unit_vectors(np.einsum("ij,ijk->ik", weights, vertex_n[ids]))
    return xyz, distance, uv, vertex_n, smooth


def direct_light(
    camera: CameraSpec,
    vertices: NDArray,
    triangles: NDArray,
    points: NDArray,
    normals: NDArray,
    view: NDArray,
    distance: NDArray,
    transmission: NDArray,
    span: NDArray,
    *,
    topology: tuple[NDArray, NDArray, NDArray] | None = None,
) -> NDArray:
    """Evaluate cosine LEDs or edge lights, Beer extinction, and a diffuse/GGX mixture."""
    sigma = camera.absorption_m_inv + camera.scattering_m_inv
    nv = _cos(normals, view)
    alpha2 = camera.roughness**2

    def smith(cosine: NDArray) -> NDArray:
        return cosine + np.sqrt(alpha2 + (1 - alpha2) * cosine**2)

    result = np.zeros_like(points)
    diffuse = (1 - camera.gloss) * np.asarray(camera.diffuse_rgb) / np.pi

    def samples():
        if camera.plate:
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

    cached_topology = topology if topology is not None else boundary_topology(triangles)
    for pos, rgb, light, power in samples():
        nl = _cos(normals, light)
        # Raster visibility approximates the two refracted segments by their chord.
        visible = visible_from_led(vertices, triangles, points, pos, cached_topology)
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


def postprocess_cpu_frame(
    optics: PreparedOptics,
    shaded: NDArray,
    valid: NDArray,
    depth: NDArray,
    sample: NDArray,
    normals: NDArray,
    smooth: NDArray,
    frame_index: int,
    overlap: bool,
) -> TactileFrame:
    """Apply blur, lens distortion resampling, sensor readout, and optional Y mirroring."""
    camera = optics.camera
    width, height = optics.width_px, optics.height_px
    # Blur after material modulation, in camera space. Keep invalid depth
    # pixels black and do not introduce stationary dots in the flat field.
    signal = np.zeros((height, width, 3), dtype=np.float32)
    signal[valid] = shaded
    if camera.blur_sigma_px:
        from scipy.ndimage import gaussian_filter

        signal = gaussian_filter(
            signal, (camera.blur_sigma_px, camera.blur_sigma_px, 0)
        )
        signal[~valid] = 0
    normal_image = np.full((height, width, 3), np.nan, dtype=np.float32)
    normal_image[valid] = _unit_vectors(normals)[sample[valid]]
    smooth_image = np.full_like(normal_image, np.nan)
    smooth_image[valid] = smooth
    if optics.distortion_grid is not None:
        grid = optics.distortion_grid
        signal = resample(signal, grid, linear=True)
        depth = resample(depth, grid)
        normal_image = resample(normal_image, grid)
        smooth_image = resample(smooth_image, grid)
        valid = np.isfinite(depth)
    if optics.physical:
        signal = readout(signal, valid, camera, frame_index)
    if camera.mirror_y:
        # Unfold a single planar reflection into a virtual camera. Only
        # image indexing changes; normal components stay in sensor axes.
        signal, depth = signal[::-1], depth[::-1]
        normal_image, smooth_image = normal_image[::-1], smooth_image[::-1]
    return TactileFrame(
        rgb=np.rint(np.clip(signal, 0, 1) * 255).astype(np.uint8),
        depth_m=depth.astype(np.float32),
        normal=normal_image,
        shading_normal=smooth_image,
        overlap=overlap,
    )


class CpuRasterRenderer(TactileRenderer):
    """NumPy CPU implementation of physical refractive raster and analytic shading."""

    def __init__(self, optics: PreparedOptics) -> None:
        """Precompute refracted camera rays, boundary topology, or analytic vectors."""
        super().__init__(optics)
        camera = optics.camera
        if optics.physical:
            self.origins, self.refracted, self.power = rays(
                optics.slopes,
                optics.camera_z,
                camera.interface_z_m,
                camera.ior,
                camera.plate,
            )
            self.boundary_topology = boundary_topology(optics.triangles)
            self.directions = np.empty((0, 3), dtype=np.float64)
            self.light_rgb = np.empty((0, 3), dtype=np.float64)
            self.view_vectors = np.empty((0, 0, 3), dtype=np.float64)
        else:
            self.origins = np.empty((0, 0, 3), dtype=np.float64)
            self.refracted = np.empty((0, 0, 3), dtype=np.float64)
            self.power = np.empty((0, 0), dtype=np.float64)
            self.boundary_topology = None
            directions = np.asarray(
                [light.direction for light in camera.lights]
            ).reshape(-1, 3)
            self.directions = _unit_vectors(directions)
            self.light_rgb = np.asarray([light.rgb for light in camera.lights]).reshape(
                -1, 3
            )
            self.view_vectors = _unit_vectors(
                np.stack(
                    (
                        (optics.principal_px[0] - optics.px) / optics.focal_px,
                        (optics.principal_px[1] - optics.py) / optics.focal_px,
                        -np.ones_like(optics.px),
                    ),
                    axis=-1,
                )
            )

    def render_frame(
        self, contact_vertices: NDArray, frame_index: int = 0
    ) -> TactileFrame:
        """Render a single contact-surface mesh frame on CPU."""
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

        if optics.physical:
            ray = self.refracted[valid]
            xyz, distance, uv, _vertex_n, smooth = _refracted_samples(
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
            shading = direct_light(
                camera,
                frame,
                optics.triangles,
                xyz,
                smooth,
                -ray,
                distance,
                self.power[valid],
                optics.material_span,
                topology=self.boundary_topology,
            )
            shaded = _sample_texture(optics.texture, uv) * shading * camera.exposure
        else:
            smooth = np.stack([interpolate(n / z) for n in surface_normals.T], axis=-1)
            smooth = _unit_vectors(smooth[valid])
            diffuse = np.clip(smooth @ self.directions.T, 0, 1)
            shading = (
                camera.ambient_rgb + (diffuse @ self.light_rgb) * camera.diffuse_rgb
            )
            if any(camera.specular_rgb):
                specular = np.zeros_like(diffuse)
                view = self.view_vectors[valid]
                for index, direction in enumerate(self.directions):
                    halfway = _unit_vectors(view + direction)
                    alignment = np.einsum("ij,ij->i", smooth, halfway)
                    specular[:, index] = np.where(
                        diffuse[:, index] > 0,
                        np.clip(alignment, 0, 1) ** camera.shininess,
                        0,
                    )
                shading += (specular @ self.light_rgb) * camera.specular_rgb
            if camera.leds:
                view = self.view_vectors[valid]
                # Back-project the visible point using axial depth rather than
                # range along the ray. Lights stay in the sensor frame.
                xyz = view * (depth[valid] / view[:, 2])[:, None]
                xyz[:, 2] += optics.camera_z
                for led in camera.leds:
                    ray = np.asarray(led.position_m) - xyz
                    range2 = np.einsum("ij,ij->i", ray, ray)
                    light = _unit_vectors(ray)
                    cosine = -(light @ led.axis)
                    flux = np.where(cosine > 0, np.maximum(cosine, 0) ** led.order, 0)
                    flux *= 0.01**2 / np.maximum(range2, 1e-12)
                    incident = np.maximum(0, np.einsum("ij,ij->i", smooth, light))
                    half = _unit_vectors(view + light)
                    highlight = (
                        np.maximum(0, np.einsum("ij,ij->i", smooth, half))
                        ** camera.shininess
                    )
                    brdf = camera.diffuse_rgb + highlight[:, None] * camera.specular_rgb
                    shading += (flux * incident)[:, None] * led.rgb * brdf
            uv = (
                np.stack(
                    [interpolate(coord / z)[valid] for coord in optics.material_uv.T],
                    axis=-1,
                )
                / inv_depth[valid, None]
            )
            shaded = _sample_texture(optics.texture, uv) * shading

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
