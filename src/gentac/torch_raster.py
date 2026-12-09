"""Device-resident refractive Raster camera, from moving vertices to readout."""

from typing import TYPE_CHECKING

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional as F

from .refraction import fresnel
from .torch_light import TorchLighting, _dot, _upload
from .torch_visibility import rasterize

if TYPE_CHECKING:
    from .tactile_camera import CameraSpec


def _project(points: Tensor, camera: "CameraSpec") -> Tensor:
    xy = points[..., :2]
    depth = points[..., 2] + camera.standoff_m
    air = depth.clamp_max(camera.interface_z_m + camera.standoff_m)
    plate = camera.plate
    acrylic = (depth - air).clamp_max(plate.thickness_m) if plate else 0.0
    gel = depth - air - acrylic
    radius = torch.linalg.vector_norm(xy, dim=-1)
    lo, hi = radius / depth, radius / air
    for _ in range(64):
        s = lo + (hi - lo) * 0.5
        x = air * s + gel * s / torch.sqrt(camera.ior**2 + (camera.ior**2 - 1) * s * s)
        if plate:
            x += acrylic * s / torch.sqrt(plate.ior**2 + (plate.ior**2 - 1) * s * s)
        lo, hi = torch.where(x < radius, s, lo), torch.where(x < radius, hi, s)
    return xy * torch.where(radius > 0, (lo + hi) * 0.5 / radius, 0.0)[..., None]


def _rays(slopes: Tensor, camera: "CameraSpec") -> tuple[Tensor, Tensor, Tensor]:
    ca = torch.rsqrt(1 + slopes.square().sum(-1))
    xy = slopes * ca[..., None]
    sin2 = xy.square().sum(-1)
    cg = torch.sqrt(1 - sin2 / camera.ior**2)
    ray = torch.cat((xy / camera.ior, cg[..., None]), -1)
    origin = slopes * (camera.interface_z_m + camera.standoff_m)
    z = camera.interface_z_m
    plate = camera.plate
    if plate:
        cp = torch.sqrt(1 - sin2 / plate.ior**2)
        length = plate.thickness_m / cp
        origin += xy * (length / plate.ior)[..., None]
        z = 0.0
        power = fresnel(1.0, plate.ior, ca, cp) * fresnel(plate.ior, camera.ior, cp, cg)
        power *= torch.exp(-(plate.absorption_m_inv + plate.scattering_m_inv) * length)
    else:
        power = fresnel(1.0, camera.ior, ca, cg)
    return torch.cat((origin, torch.full_like(ca[..., None], z)), -1), ray, power


def _unit(x: Tensor) -> Tensor:
    length = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return torch.where(length > 0, x / length, 0.0)


def _samples(
    frame: Tensor, faces: Tensor, ids: Tensor, uv: Tensor, origin: Tensor, ray: Tensor
) -> tuple[Tensor, ...]:
    a, b, c = frame[faces].unbind(1)
    normals = torch.linalg.cross(c - a, b - a)
    vertex = torch.zeros_like(frame)
    vertex.index_add_(0, faces.flatten(), normals.repeat_interleave(3, dim=0))
    face = normals[ids]
    distance = _dot(a[ids] - origin, face) / _dot(ray, face)
    if not (torch.isfinite(distance) & (distance > 0)).all():
        raise ValueError("Degenerate refracted ray intersection")
    xyz = origin + distance[:, None] * ray
    indices = faces[ids]
    local = frame[indices] - xyz[:, None]
    cross = torch.linalg.cross(local.roll(1, 1), local.roll(-1, 1))
    weights = _dot(cross, face[:, None]).clamp_min(0)
    weights = (weights / weights.sum(1, keepdim=True))[..., None]
    smooth = _unit((_unit(vertex)[indices] * weights).sum(1))
    return xyz, distance, (uv[indices] * weights).sum(1), _unit(face), smooth


def _blur(image: Tensor, kernel: Tensor) -> Tensor:
    # scipy.ndimage's reflect mode repeats the edge pixel, unlike torch reflect.
    radius = len(kernel) // 2
    for axis in (0, 1):
        n = image.shape[axis]
        coord = torch.arange(-radius, n + radius, device=image.device) % (2 * n)
        extended = image.index_select(axis, torch.minimum(coord, 2 * n - 1 - coord))
        image = (
            (extended.unfold(axis, len(kernel), 1).double() * kernel).sum(-1).float()
        )
    return image


class TorchRaster:
    """Cache static camera, texture, topology and light data for a recording."""

    def __init__(
        self,
        camera: "CameraSpec",
        span: NDArray,
        faces: NDArray,
        uv: NDArray,
        texture: NDArray,
        slopes: NDArray,
        grid: NDArray | None,
        focal: float,
    ) -> None:
        self.light = TorchLighting(camera, span, faces)
        self.cam = camera
        self.focal = focal
        self.center = _upload(np.array([camera.width_px / 2, camera.height_px / 2]))
        self.faces = torch.as_tensor(faces, device="cuda", dtype=torch.long)
        self.uv = _upload(uv)
        self.texture = _upload(texture).permute(2, 0, 1)[None]
        self.origin, self.ray, self.power = _rays(_upload(slopes), camera)
        self.balance = torch.tensor(
            camera.white_balance, device="cuda", dtype=torch.float32
        )
        self.grid = None
        if grid is not None:
            xy = _upload(np.ascontiguousarray(grid[::-1])).movedim(0, -1)
            maximum = 2 * self.center - 1
            self.inside = ((xy >= 0) & (xy <= maximum)).all(-1)
            self.nearest = (xy + 0.5).floor().long().clamp_min(0)
            self.grid = (2 * xy / maximum.clamp_min(1) - 1)[None]
        if camera.blur_sigma_px:
            radius = int(4 * camera.blur_sigma_px + 0.5)
            x = torch.arange(-radius, radius + 1, dtype=torch.float64, device="cuda")
            kernel = torch.exp(-0.5 * (x / camera.blur_sigma_px) ** 2)
            self.kernel = kernel / kernel.sum()

    def project(self, markers: NDArray) -> NDArray:
        """Project marker trajectories before distortion and mirror indexing."""
        return _project(_upload(markers), self.cam).cpu().numpy()

    def _readout(
        self, signal: Tensor, geometry: Tensor, index: int
    ) -> tuple[Tensor, Tensor]:
        cam = self.cam
        if cam.blur_sigma_px:
            signal = _blur(signal, self.kernel)
            signal[~torch.isfinite(geometry[..., 0])] = 0
        if self.grid is not None:
            signal = (
                F.grid_sample(
                    signal.permute(2, 0, 1)[None].double(),
                    self.grid,
                    align_corners=True,
                )[0]
                .permute(1, 2, 0)
                .float()
            )
            x, y = self.nearest.unbind(-1)
            geometry = geometry[
                y.clamp_max(cam.height_px - 1), x.clamp_max(cam.width_px - 1)
            ]
            geometry[~self.inside] = torch.nan
            signal[~self.inside] = 0
        if not torch.isfinite(signal).all():
            raise ValueError("Non-finite optical radiance")
        signal = signal.clamp_min(0)
        if cam.full_well_e:
            seed = np.random.SeedSequence([cam.seed, index]).generate_state(
                1, dtype=np.uint64
            )
            rng = torch.Generator(device=signal.device).manual_seed(int(seed[0]))
            count = torch.poisson(signal * cam.full_well_e, generator=rng)
            noise = torch.randn(signal.shape, device=signal.device, generator=rng)
            signal = (count + cam.read_noise_e * noise) / cam.full_well_e
        signal[~torch.isfinite(geometry[..., 0])] = 0
        signal = (signal * self.balance).clamp_min(0) ** (1 / cam.gamma)
        if cam.mirror_y:
            signal, geometry = signal.flip(0), geometry.flip(0)
        return (signal.clamp(0, 1) * 255).round().byte(), geometry

    @torch.inference_mode()
    def __call__(
        self, frame: NDArray, index: int
    ) -> tuple[NDArray, NDArray, NDArray, NDArray, bool]:
        """Render one surface, downloading only final color and geometry images."""
        cam = self.cam
        w, h = cam.width_px, cam.height_px
        vertices = _upload(frame)
        xy = self.focal * _project(vertices, cam) + self.center
        ids, overlap = rasterize(xy, self.faces, vertices[:, 2] + cam.standoff_m, w, h)
        valid = ids >= 0
        ray = self.ray[valid]
        xyz, distance, uv, normal, smooth = _samples(
            vertices, self.faces, ids[valid], self.uv, self.origin[valid], ray
        )
        light = self.light(
            cam, vertices, self.faces, xyz, smooth, -ray, distance, self.power[valid]
        )
        color = F.grid_sample(
            self.texture, (2 * uv.clamp(0, 1) - 1)[None, None], align_corners=True
        )[0, :, 0].T
        signal = vertices.new_zeros((h, w, 3), dtype=torch.float32)
        signal[valid] = (color * light * cam.exposure).float()
        geometry = signal.new_full((h, w, 7), torch.nan)
        geometry[valid] = torch.cat(
            (xyz[:, 2:] + cam.standoff_m, normal, smooth), 1
        ).float()
        rgb, geometry = self._readout(signal, geometry, index)
        images = geometry.cpu().numpy()
        return (
            rgb.cpu().numpy(),
            images[..., 0],
            images[..., 1:4],
            images[..., 4:],
            overlap,
        )
