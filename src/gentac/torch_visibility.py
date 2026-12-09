"""Screen-space rasterization and exact, binned LED visibility on torch tensors."""

from collections.abc import Iterator

import torch
from torch import Tensor

from .shadow import _DEPTH_TOLERANCE, _ROUNDOFF

# Limit scratch space independently of the total number of overlapping faces.
_PAIR_LIMIT = 1_048_576


def _cross(a: Tensor, b: Tensor) -> Tensor:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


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
        valid = (weights >= -1e-10).all(-1) & (det[f].abs() >= 1e-12)
        score = torch.where(valid, (weights * inv[f]).sum(-1), -torch.inf)
        previous = best.clone()
        best.scatter_reduce_(0, p, score, "amax")
        ids.masked_fill_(best > previous, len(faces))
        ids.scatter_reduce_(
            0, p, torch.where(valid & (score == best[p]), f, len(faces)), "amin"
        )
    return ids.masked_fill_(ids == len(faces), -1).view(h, w), bool(
        (det <= 1e-12).any()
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
    corners: Tensor, queries: Tensor, tol: Tensor
) -> Iterator[tuple[Tensor, Tensor]]:
    """Bin continuous projected queries. Cell size affects work, never hit depth."""
    lights = len(queries)
    size = 128
    low = queries.amin(1, keepdim=True)
    scale = size / (queries.amax(1, keepdim=True) - low).clamp_min(1e-15)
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
    """Test each LED ray against candidate faces with the CPU depth tolerance."""
    rel = vertices - lights
    xy = rel[..., :2] / rel[..., 2:]
    corners = xy[:, faces]
    a, b, c = corners.unbind(2)
    u, v = b - a, c - a
    det = _cross(u, v)
    err = _ROUNDOFF * (u * v.flip(-1)).abs().sum(-1)
    tol = _ROUNDOFF * xy.abs().amax((1, 2), keepdim=True).clamp_min(1)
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
    depth = ((1 + _DEPTH_TOLERANCE) / delta[..., 2]).flatten()
    inv = (1 / rel[..., 2])[:, faces].flatten(0, 1)
    origin, u, v = (x.flatten(0, 1) for x in (a, u, v))
    regular = (det.abs() > err).flatten()
    has_singular = not bool(regular.all())
    det = det.flatten()
    flat_q = q.flatten(0, 1)
    for f, p in _candidates(corners, q, tol):
        w = _weights(flat_q[p] - origin[f], u[f], v[f], det[f])
        hit = (w * inv[f]).sum(-1).masked_fill(~(w >= -_ROUNDOFF).all(-1), -torch.inf)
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
