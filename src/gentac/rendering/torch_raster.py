"""Device-resident PyTorch refractive Raster renderer for CUDA, Apple MPS, and CPU."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional as F

from .base import TactileFrame, TactileRenderer
from .camera import CameraSpec, PreparedOptics
from .refraction import edge_emitters, fresnel
from .shadow import _DEPTH_TOLERANCE, _ROUNDOFF, boundary_topology

# Limit scratch space independently of the total number of overlapping faces.
_PAIR_LIMIT = 1_048_576


def resolve_torch_device(device: str | torch.device) -> torch.device:
    """Resolve a user device specifier into a validated ``torch.device``."""
    if isinstance(device, torch.device):
        resolved = device
    elif isinstance(device, str):
        if device == "torch-cpu" or device == "cpu":
            resolved = torch.device("cpu")
        elif device == "torch":
            if torch.cuda.is_available():
                resolved = torch.device("cuda")
            elif torch.backends.mps.is_available():
                resolved = torch.device("mps")
            else:
                resolved = torch.device("cpu")
        elif device in ("cuda", "mps") or device.startswith(("cuda:", "mps:")):
            resolved = torch.device(device)
        else:
            raise ValueError(
                f"Unsupported PyTorch rendering device {device!r}; expected 'cuda', 'cuda:N', 'mps', 'torch', or 'torch-cpu'"
            )
    else:
        raise TypeError(f"Expected str or torch.device, got {type(device).__name__}")

    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "PyTorch CUDA is unavailable. Use --device cpu, --device mps, or a CUDA-enabled PyTorch installation."
        )
    if resolved.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError(
            "PyTorch MPS is unavailable on this machine. Use --device cpu or --device cuda."
        )
    return resolved


def _upload(value: NDArray, device: torch.device, dtype: torch.dtype) -> Tensor:
    return torch.as_tensor(np.ascontiguousarray(value), dtype=dtype, device=device)


def _dot(a: Tensor, b: Tensor) -> Tensor:
    return (a * b).sum(dim=-1)


def _cross(a: Tensor, b: Tensor) -> Tensor:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _unit(x: Tensor) -> Tensor:
    length = torch.linalg.vector_norm(x, dim=-1, keepdim=True)
    return torch.where(length > 0, x / length, 0.0)


def _expand(counts: Tensor) -> Iterator[tuple[Tensor, Tensor]]:
    """Expand variable-length runs in bounded chunks, returning run and offset."""
    ends = counts.cumsum(0)
    starts = ends - counts
    total = int(ends[-1])
    for start in range(0, total, _PAIR_LIMIT):
        ids = torch.arange(start, min(total, start + _PAIR_LIMIT), device=counts.device)
        run = torch.searchsorted(ends, ids, right=True)
        yield run, ids - starts[run]


def _boxes(lo: Tensor, hi: Tensor, width: int) -> Iterator[tuple[Tensor, Tensor]]:
    size = (hi - lo + 1).clamp_min(0)
    for face, offset in _expand(size.prod(-1)):
        stride = size[face, 0]
        x = lo[face, 0] + offset % stride
        y = lo[face, 1] + offset // stride
        yield face, y * width + x


def _weights(delta: Tensor, u: Tensor, v: Tensor, det: Tensor) -> Tensor:
    b = _cross(delta, v) / det
    c = _cross(u, delta) / det
    return torch.stack((1 - b - c, b, c), -1)


def rasterize(
    xy: Tensor, faces: Tensor, z: Tensor, w: int, h: int
) -> tuple[Tensor, bool]:
    """Resolve screen coverage by inverse depth, breaking equal depths by face ID."""
    is_f32 = xy.dtype == torch.float32
    bary_tol = 1e-5 if is_f32 else 1e-10
    det_tol = 1e-7 if is_f32 else 1e-12

    corners = xy[faces]
    a, b, c = corners.unbind(1)
    u, v = b - a, c - a
    det = _cross(u, v)
    lo = (corners.amin(1) - 0.5).ceil().long().clamp_min(0)
    hi = (corners.amax(1) - 0.5).floor().long()
    hi = torch.minimum(hi, hi.new_tensor([w - 1, h - 1]))
    best = z.new_full((h * w,), -torch.inf)
    ids = faces.new_full((h * w,), len(faces))
    inv = 1 / z[faces]
    for f, p in _boxes(lo, hi, w):
        q = torch.stack((p % w, p // w), -1).to(xy.dtype) + 0.5
        weights = _weights(q - a[f], u[f], v[f], det[f])
        valid = (weights >= -bary_tol).all(-1) & (det[f].abs() >= det_tol)
        score = torch.where(valid, (weights * inv[f]).sum(-1), -torch.inf)
        previous = best.clone()
        best.scatter_reduce_(0, p, score, "amax")
        ids.masked_fill_(best > previous, len(faces))
        ids.scatter_reduce_(
            0, p, torch.where(valid & (score == best[p]), f, len(faces)), "amin"
        )
    return ids.masked_fill_(ids == len(faces), -1).view(h, w), bool(
        (det <= det_tol).any()
    )


def _edge_depth(corners: Tensor, inv: Tensor, q: Tensor, tol: Tensor) -> Tensor:
    edge = corners.roll(-1, 1) - corners
    delta = q[:, None] - corners
    length2 = edge.square().sum(-1)
    t = torch.where(length2 > 0, (delta * edge).sum(-1) / length2, 0.0).clamp(0, 1)
    covered = (
        torch.linalg.vector_norm(delta - t[..., None] * edge, dim=-1) <= tol[:, None]
    )
    depth = (1 - t) * inv + t * inv.roll(-1, 1)
    return depth.masked_fill(~covered, -torch.inf).amax(1)


def _candidates(
    corners: Tensor,
    queries: Tensor,
    tol: Tensor,
    *,
    scale_min: float = 1e-15,
) -> Iterator[tuple[Tensor, Tensor]]:
    """Bin continuous projected queries. Cell size affects work, never hit depth."""
    lights = len(queries)
    size = 128
    low = queries.amin(1, keepdim=True)
    scale = size / (queries.amax(1, keepdim=True) - low).clamp_min(scale_min)
    cells = ((queries - low) * scale).long().clamp_(0, size - 1)
    base = torch.arange(lights, device=queries.device)[:, None] * size**2
    keys = (base + cells[..., 1] * size + cells[..., 0]).flatten()
    order = keys.argsort()
    counts = keys.new_zeros(lights * size**2)
    counts.scatter_add_(0, keys, torch.ones_like(keys))
    starts = counts.cumsum(0) - counts
    lo = ((corners.amin(2) - tol - low) * scale).floor().long().clamp_(0, size - 1)
    hi = ((corners.amax(2) + tol - low) * scale).floor().long().clamp_(0, size - 1)
    for face, cell in _boxes(lo.flatten(0, 1), hi.flatten(0, 1), size):
        cell += (face // corners.shape[1]) * size**2
        for run, offset in _expand(counts[cell]):
            yield face[run], order[starts[cell[run]] + offset]


def _simple(xy: Tensor, topology: tuple[Tensor, ...]) -> Tensor:
    """Match the CPU no-fold shortcut, including non-adjacent boundary crossings."""
    boundary, following, pairs = topology
    before, joint = xy[:, boundary].unbind(2)
    incoming, outgoing = joint - before, xy[:, following] - joint
    reversed_edge = (_cross(incoming, outgoing) == 0) & (
        (incoming * outgoing).sum(-1) < 0
    )
    simple = ~reversed_edge.any(1)
    for group in pairs.split(max(1, 262144 // len(xy)), dim=1):
        a, b, c, d = xy[:, group].unbind(1)
        overlap = (
            torch.maximum(torch.minimum(a, b), torch.minimum(c, d))
            <= torch.minimum(torch.maximum(a, b), torch.maximum(c, d))
        ).all(-1)
        ab, cd = b - a, d - c
        crossing = (_cross(ab, c - a) * _cross(ab, d - a) <= 0) & (
            _cross(cd, a - c) * _cross(cd, b - c) <= 0
        )
        simple &= ~(overlap & crossing).any(1)
    return simple


def visibility(
    vertices: Tensor,
    faces: Tensor,
    points: Tensor,
    lights: Tensor,
    topology: tuple[Tensor, ...] | None = None,
) -> Tensor:
    """Test each LED ray against candidate faces with precision-matched tolerance."""
    is_f32 = vertices.dtype == torch.float32
    roundoff = 32 * float(torch.finfo(torch.float32).eps) if is_f32 else _ROUNDOFF
    depth_tol = 1e-4 if is_f32 else _DEPTH_TOLERANCE
    scale_min = 1e-7 if is_f32 else 1e-15

    rel = vertices - lights
    xy = rel[..., :2] / rel[..., 2:]
    corners = xy[:, faces]
    a, b, c = corners.unbind(2)
    u, v = b - a, c - a
    det = _cross(u, v)
    err = roundoff * (u * v.flip(-1)).abs().sum(-1)
    tol = roundoff * xy.abs().amax((1, 2), keepdim=True).clamp_min(1)
    result = torch.ones(
        (len(lights), len(points)), dtype=torch.bool, device=points.device
    )
    if topology is not None:
        uniform = (det > err).all(1) | (det < -err).all(1)
        active = (~(uniform & _simple(xy, topology))).nonzero().flatten()
        if not len(active):
            return result
        lights, rel, corners, a, u, v, det, err, tol = (
            x[active] for x in (lights, rel, corners, a, u, v, det, err, tol)
        )
    delta = points - lights
    q = delta[..., :2] / delta[..., 2:]
    visible = torch.ones(q.shape[:2], dtype=torch.int32, device=q.device)
    depth = ((1 + depth_tol) / delta[..., 2]).flatten()
    inv = (1 / rel[..., 2])[:, faces].flatten(0, 1)
    origin, u, v = (x.flatten(0, 1) for x in (a, u, v))
    regular = (det.abs() > err).flatten()
    has_singular = not bool(regular.all())
    det = det.flatten()
    flat_q = q.flatten(0, 1)
    for f, p in _candidates(corners, q, tol, scale_min=scale_min):
        w = _weights(flat_q[p] - origin[f], u[f], v[f], det[f])
        hit = (w * inv[f]).sum(-1).masked_fill(~(w >= -roundoff).all(-1), -torch.inf)
        if has_singular:
            singular = ~regular[f]
            s = f[singular]
            hit[singular] = _edge_depth(
                corners.flatten(0, 1)[s],
                inv[s],
                flat_q[p[singular]],
                tol.flatten()[s // len(faces)],
            )
        visible.view(-1).scatter_reduce_(0, p, (hit <= depth[p]).int(), "amin")
    if topology is None:
        return visible.bool()
    result[active] = visible.bool()
    return result


def _project(points: Tensor, camera: CameraSpec) -> Tensor:
    """Solve Snell projection slopes on any PyTorch device and floating dtype."""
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


def _rays(slopes: Tensor, camera: CameraSpec) -> tuple[Tensor, Tensor, Tensor]:
    """Compute interface origins, transmitted directions, and Fresnel power on device."""
    ca = torch.rsqrt(1 + slopes.square().sum(-1))
    xy = slopes * ca[..., None]
    sin2 = xy.square().sum(-1)
    cg = torch.sqrt((1 - sin2 / camera.ior**2).clamp_min(0.0))
    ray = torch.cat((xy / camera.ior, cg[..., None]), -1)
    origin = slopes * (camera.interface_z_m + camera.standoff_m)
    z = camera.interface_z_m
    plate = camera.plate
    if plate:
        cp = torch.sqrt((1 - sin2 / plate.ior**2).clamp_min(0.0))
        length = plate.thickness_m / cp
        origin = origin + xy * (length / plate.ior)[..., None]
        z = 0.0
        power = fresnel(1.0, plate.ior, ca, cp) * fresnel(plate.ior, camera.ior, cp, cg)
        power = power * torch.exp(
            -(plate.absorption_m_inv + plate.scattering_m_inv) * length
        )
    else:
        power = fresnel(1.0, camera.ior, ca, cg)
    return torch.cat((origin, torch.full_like(ca[..., None], z)), -1), ray, power


def _samples(
    frame: Tensor, faces: Tensor, ids: Tensor, uv: Tensor, origin: Tensor, ray: Tensor
) -> tuple[Tensor, ...]:
    """Intersect refracted rays with visible triangles and interpolate surface attributes."""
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
    """Separable 2D Gaussian blur matching scipy.ndimage reflect boundary handling."""
    radius = len(kernel) // 2
    for axis in (0, 1):
        n = image.shape[axis]
        coord = torch.arange(-radius, n + radius, device=image.device) % (2 * n)
        extended = image.index_select(axis, torch.minimum(coord, 2 * n - 1 - coord))
        image = (
            (extended.unfold(axis, len(kernel), 1).to(kernel.dtype) * kernel)
            .sum(-1)
            .float()
        )
    return image


def _plate_light(
    camera: CameraSpec, points: Tensor, pos: Tensor, axis: Tensor
) -> tuple[Tensor, Tensor]:
    """Solve the same 22 bisections as ``edge_samples`` for a block of emitters."""
    plate = camera.plate
    assert plate is not None
    np_, ng = plate.ior, camera.ior
    xy = pos[..., :2] - points[:, :2]
    radius = torch.linalg.vector_norm(xy, dim=-1).clamp_min(1e-14)
    depth, z = -pos[..., 2], points[:, 2]
    lo, hi = torch.zeros_like(radius), torch.full_like(radius, min(np_, ng))
    for _ in range(22):
        p = (lo + hi) * 0.5
        lateral = p * (
            depth / torch.sqrt((np_**2 - p * p).clamp_min(1e-12))
            + z / torch.sqrt((ng**2 - p * p).clamp_min(1e-12))
        )
        lower = lateral < radius
        lo, hi = torch.where(lower, p, lo), torch.where(lower, hi, p)
    cp = torch.sqrt((1 - (p / np_) ** 2).clamp_min(1e-12))
    cg = torch.sqrt((1 - (p / ng) ** 2).clamp_min(1e-12))
    direction = xy / radius[..., None]
    light = torch.cat((direction * (p / ng)[..., None], -cg[..., None]), dim=-1)
    emit = (-_dot(direction, axis[..., :2]) * p / np_).clamp_min(0)
    derivative = depth / (np_ * cp**3) + z / (ng * cg**3)
    spread = p / (radius * derivative * cp * cg * np_**2)
    loss = (plate.absorption_m_inv + plate.scattering_m_inv) * depth / cp
    loss = loss + (camera.absorption_m_inv + camera.scattering_m_inv) * z / cg
    return light, emit * spread * fresnel(np_, ng, cp, cg) * torch.exp(-loss)


class TorchLighting:
    """Keep fixed emitters on device and evaluate shadows on the same device."""

    def __init__(
        self,
        camera: CameraSpec,
        span: NDArray,
        triangles: NDArray,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        """Upload emitter geometry, RGB power, and optional boundary topology."""
        self.device = device
        self.dtype = dtype
        if camera.plate:
            samples = list(edge_emitters(camera, span))
        else:
            samples = [(led.position_m, led.axis, led.rgb, 1.0) for led in camera.leds]
        pos, axes, rgb, weights = map(np.asarray, zip(*samples, strict=True))

        self.pos = _upload(pos, device, dtype)[:, None, :]
        self.axes = _upload(axes, device, dtype)[:, None, :]
        self.rgb = _upload(rgb, device, dtype)[:, None, :]
        self.weights = _upload(weights, device, dtype)[:, None]
        self.diffuse = (
            (1 - camera.gloss)
            * _upload(np.asarray(camera.diffuse_rgb), device, dtype)
            / np.pi
        )
        topology = boundary_topology(triangles)
        self.topology = (
            None
            if topology is None
            else tuple(torch.as_tensor(v, device=device) for v in topology)
        )

    @torch.inference_mode()
    def __call__(
        self,
        camera: CameraSpec,
        vertices: Tensor,
        triangles: Tensor,
        xyz: Tensor,
        normal: Tensor,
        eye: Tensor,
        dist: Tensor,
        power: Tensor,
    ) -> Tensor:
        """Accumulate direct lighting in ``self.dtype``, bounding temporary arrays."""
        if not len(xyz):
            return torch.zeros_like(xyz)
        sigma = camera.absorption_m_inv + camera.scattering_m_inv
        alpha2 = camera.roughness**2

        def smith(cosine: Tensor) -> Tensor:
            return cosine + torch.sqrt((alpha2 + (1 - alpha2) * cosine**2).clamp_min(0))

        nv = _dot(normal, eye).clamp_min(0)
        result = torch.zeros_like(xyz)
        # Even a tiny output may have a dense mesh and a large per-light bin grid.
        block = max(1, 1_048_576 // max(len(xyz), len(triangles), 16384))
        for start in range(0, len(self.pos), block):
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
            half = F.normalize(eye + light, dim=-1)
            nh = _dot(normal, half).clamp_min(0)
            distribution = alpha2 / (np.pi * (1 + (alpha2 - 1) * nh**2) ** 2)
            spec = camera.gloss * distribution / (smith(nl) * smith(nv))
            mask = visibility(vertices, triangles, xyz, pos, self.topology)
            intensity = mask * nl * flux * self.weights[chunk]
            result += (
                intensity[..., None]
                * self.rgb[chunk]
                * (self.diffuse + spec[..., None])
            ).sum(dim=0)
        throughput = (nv > 0) * power * torch.exp(-sigma * dist) / camera.ior**2
        return result * throughput[:, None]


class TorchRasterRenderer(TactileRenderer):
    """Device-resident PyTorch refractive Raster renderer for CUDA, MPS, and CPU."""

    def __init__(
        self,
        optics: PreparedOptics,
        *,
        device: str | torch.device = "cuda",
    ) -> None:
        """Cache static camera, texture, topology, and light data on ``device``."""
        super().__init__(optics)
        camera = optics.camera
        if camera.profile != "raster":
            raise ValueError("TorchRasterRenderer requires the raster camera profile")
        self.device = resolve_torch_device(device)
        # Apple Silicon MPS lacks float64; use float32 on MPS and float64 elsewhere.
        self.compute_dtype = (
            torch.float32 if self.device.type == "mps" else torch.float64
        )
        self.light = TorchLighting(
            camera,
            optics.material_span,
            optics.triangles,
            device=self.device,
            dtype=self.compute_dtype,
        )
        self.center = _upload(optics.principal_px, self.device, self.compute_dtype)
        self.faces = torch.as_tensor(
            optics.triangles, device=self.device, dtype=torch.long
        )
        self.uv = _upload(optics.material_uv, self.device, self.compute_dtype)
        self.texture = _upload(optics.texture, self.device, self.compute_dtype).permute(
            2, 0, 1
        )[None]
        self.origin, self.ray, self.power = _rays(
            _upload(optics.slopes, self.device, self.compute_dtype), camera
        )
        self.balance = torch.tensor(
            camera.white_balance, device=self.device, dtype=torch.float32
        )
        self.grid: Tensor | None = None
        if optics.distortion_grid is not None:
            xy = _upload(
                np.ascontiguousarray(optics.distortion_grid[::-1]),
                self.device,
                self.compute_dtype,
            ).movedim(0, -1)
            maximum = 2 * self.center - 1
            self.inside = ((xy >= 0) & (xy <= maximum)).all(-1)
            self.nearest = (xy + 0.5).floor().long().clamp_min(0)
            self.grid = (2 * xy / maximum.clamp_min(1) - 1)[None]
        self.kernel: Tensor | None = None
        if camera.blur_sigma_px:
            radius = int(4 * camera.blur_sigma_px + 0.5)
            x = torch.arange(
                -radius, radius + 1, dtype=self.compute_dtype, device=self.device
            )
            kernel = torch.exp(-0.5 * (x / camera.blur_sigma_px) ** 2)
            self.kernel = kernel / kernel.sum()

    @torch.inference_mode()
    def _project_points(self, points: NDArray) -> NDArray[np.float64]:
        """Project 3D points on device before distortion and mirror indexing."""
        projected = _project(
            _upload(points, self.device, self.compute_dtype), self.optics.camera
        )
        return projected.cpu().numpy().astype(np.float64)

    def _readout(
        self, signal: Tensor, geometry: Tensor, index: int
    ) -> tuple[Tensor, Tensor]:
        cam = self.optics.camera
        if self.kernel is not None:
            signal = _blur(signal, self.kernel)
            signal[~torch.isfinite(geometry[..., 0])] = 0
        if self.grid is not None:
            signal = (
                F.grid_sample(
                    signal.permute(2, 0, 1)[None].to(self.compute_dtype),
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
    def render_frame(
        self, contact_vertices: NDArray, frame_index: int = 0
    ) -> TactileFrame:
        """Render one surface on device, downloading only final color and geometry images."""
        self.validate_frame(contact_vertices)
        optics = self.optics
        cam = optics.camera
        w, h = optics.width_px, optics.height_px
        vertices = _upload(contact_vertices, self.device, self.compute_dtype)
        xy = optics.focal_px * _project(vertices, cam) + self.center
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
        rgb, geometry = self._readout(signal, geometry, frame_index)
        images = geometry.cpu().numpy()
        return TactileFrame(
            rgb=rgb.cpu().numpy(),
            depth_m=images[..., 0],
            normal=images[..., 1:4],
            shading_normal=images[..., 4:],
            overlap=overlap,
        )
