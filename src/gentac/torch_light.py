"""Batched PyTorch CUDA evaluation of the Raster direct-light integral."""

from typing import TYPE_CHECKING

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from .plate_optics import edge_emitters
from .refraction import fresnel
from .shadow import boundary_topology, visible_from_led

if TYPE_CHECKING:
    from .tactile_camera import CameraSpec


def _upload(value: NDArray) -> Tensor:
    return torch.as_tensor(value, dtype=torch.float64, device="cuda")


def _dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum(dim=-1)


def _plate_light(
    camera: "CameraSpec", points: Tensor, pos: Tensor, axis: Tensor
) -> tuple[Tensor, Tensor]:
    """Solve the same 22 bisections as edge_samples for a block of emitters."""
    plate = camera.plate
    np_, ng = plate.ior, camera.ior
    xy = pos[..., :2] - points[:, :2]
    radius = torch.linalg.vector_norm(xy, dim=-1).clamp_min(1e-14)
    depth, z = -pos[..., 2], points[:, 2]
    lo, hi = torch.zeros_like(radius), torch.full_like(radius, min(np_, ng))
    for _ in range(22):
        p = (lo + hi) * 0.5
        lateral = p * (
            depth / torch.sqrt(np_**2 - p * p) + z / torch.sqrt(ng**2 - p * p)
        )
        lower = lateral < radius
        lo, hi = torch.where(lower, p, lo), torch.where(lower, hi, p)
    cp = torch.sqrt(1 - (p / np_) ** 2)
    cg = torch.sqrt(1 - (p / ng) ** 2)
    direction = xy / radius[..., None]
    light = torch.cat((direction * (p / ng)[..., None], -cg[..., None]), dim=-1)
    emit = (-_dot(direction, axis[..., :2]) * p / np_).clamp_min(0)
    derivative = depth / (np_ * cp**3) + z / (ng * cg**3)
    spread = p / (radius * derivative * cp * cg * np_**2)
    loss = (plate.absorption_m_inv + plate.scattering_m_inv) * depth / cp
    loss += (camera.absorption_m_inv + camera.scattering_m_inv) * z / cg
    return light, emit * spread * fresnel(np_, ng, cp, cg) * torch.exp(-loss)


class TorchLighting:
    """Keep fixed emitters on device and reuse CPU visibility for folded surfaces."""

    def __init__(self, camera: "CameraSpec", span: NDArray, triangles: NDArray) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "PyTorch CUDA is unavailable. Use --device cpu or a CUDA-enabled PyTorch installation."
            )
        if camera.plate:
            samples = list(edge_emitters(camera, span))
        else:
            samples = [(led.position_m, led.axis, led.rgb, 1.0) for led in camera.leds]
        pos, axes, rgb, weights = map(np.asarray, zip(*samples, strict=True))
        self.positions = pos
        self.pos = _upload(pos)[:, None, :]
        self.axes = _upload(axes)[:, None, :]
        self.rgb = _upload(rgb)[:, None, :]
        self.weights = _upload(weights)[:, None]
        self.diffuse = (
            (1 - camera.gloss) * _upload(np.asarray(camera.diffuse_rgb)) / np.pi
        )
        self.topology = boundary_topology(triangles)

    @torch.inference_mode()
    def __call__(
        self,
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
        """Accumulate one frame in float64, bounding temporary light-pixel arrays."""
        if not len(points):
            return np.zeros_like(points)
        xyz, normal, eye, dist, power = map(
            _upload, (points, normals, view, distance, transmission)
        )
        sigma = camera.absorption_m_inv + camera.scattering_m_inv
        alpha2 = camera.roughness**2

        def smith(cosine):
            return cosine + torch.sqrt(alpha2 + (1 - alpha2) * cosine**2)

        nv = _dot(normal, eye).clamp_min(0)
        result = torch.zeros_like(xyz)
        block = max(1, 1_048_576 // len(points))
        for start in range(0, len(self.positions), block):
            chunk = slice(start, start + block)
            pos, axis = self.pos[chunk], self.axes[chunk]
            if camera.plate:
                light, flux = _plate_light(camera, xyz, pos, axis)
            else:
                delta = pos - xyz
                radius = torch.linalg.vector_norm(delta, dim=-1)
                light = delta / radius[..., None]
                emit = (-_dot(light, axis)).clamp_min(0)
                flux = emit * (0.01 / radius) ** 2 * torch.exp(-sigma * radius)
            nl = _dot(normal, light).clamp_min(0)
            half = torch.nn.functional.normalize(eye + light, dim=-1)
            nh = _dot(normal, half).clamp_min(0)
            distribution = alpha2 / (np.pi * (1 + (alpha2 - 1) * nh**2) ** 2)
            spec = camera.gloss * distribution / (smith(nl) * smith(nv))
            # Use the same geometric shadow test and depth tolerance as NumPy.
            mask = np.stack(
                [
                    visible_from_led(vertices, triangles, points, source, self.topology)
                    for source in self.positions[chunk]
                ]
            )
            intensity = (
                torch.as_tensor(mask, device="cuda") * nl * flux * self.weights[chunk]
            )
            result += (
                intensity[..., None]
                * self.rgb[chunk]
                * (self.diffuse + spec[..., None])
            ).sum(dim=0)
        throughput = (nv > 0) * power * torch.exp(-sigma * dist) / camera.ior**2
        return (result * throughput[:, None]).cpu().numpy()
