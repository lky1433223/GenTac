"""Screen-space rasterization and direct LED visibility on NumPy arrays."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

_ROUNDOFF = 32 * np.finfo(float).eps
_DEPTH_TOLERANCE = 1e-9


def rasterize(
    xy: NDArray,
    triangles: NDArray,
    priority: NDArray,
    width: int,
    height: int,
) -> tuple[NDArray, NDArray]:
    """Return visible triangle IDs and screen barycentrics at pixel centers.

    The largest interpolated priority wins. Use inverse depth for perspective
    projection or surface height for an orthographic view from above.
    """
    ids = np.full((height, width), -1, dtype=np.intp)
    weights = np.zeros((height, width, 3))
    best = np.full((height, width), -np.inf)
    corners = xy[triangles]
    lower = np.maximum(0, np.ceil(corners.min(axis=1) - 0.5)).astype(int)
    upper = np.minimum([width, height], np.floor(corners.max(axis=1) - 0.5) + 1).astype(
        int
    )
    for index in np.flatnonzero((lower < upper).all(axis=1)):
        a, b, c = corners[index]
        u, v = b - a, c - a
        det = u[0] * v[1] - u[1] * v[0]
        if abs(det) < 1e-12:
            continue
        x0, y0 = lower[index]
        x1, y1 = upper[index]
        x = np.arange(x0, x1) + 0.5 - a[0]
        y = np.arange(y0, y1)[:, None] + 0.5 - a[1]
        wb = (x * v[1] - y * v[0]) / det
        wc = (u[0] * y - u[1] * x) / det
        wa = 1 - wb - wc
        pa, pb, pc = priority[triangles[index]]
        score = wa * pa + wb * pb + wc * pc
        region = np.s_[y0:y1, x0:x1]
        mask = (wa >= -1e-10) & (wb >= -1e-10) & (wc >= -1e-10) & (score > best[region])
        best[region][mask] = score[mask]
        ids[region][mask] = index
        weights[region][mask] = np.stack((wa[mask], wb[mask], wc[mask]), axis=-1)
    return ids, weights


def _cross(a: NDArray, b: NDArray) -> NDArray:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def boundary_topology(triangles: NDArray) -> tuple[NDArray, NDArray, NDArray] | None:
    """Cache the boundary cycle and nonadjacent edge pairs for all light samples."""
    edges = np.concatenate(
        (triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]])
    )
    undirected, inverse, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    forward = edges[:, 0] < edges[:, 1]
    balance = np.bincount(
        inverse, weights=np.where(forward, 1, -1), minlength=len(undirected)
    )
    if np.any(counts > 2) or np.any(balance[counts == 2]):
        return None
    boundary = edges[counts[inverse] == 1]
    if not 3 <= len(boundary) <= 1024:
        return None
    successor = dict(boundary)
    if len(successor) != len(boundary):
        return None
    first = boundary[0, 0]
    current = first
    for steps in range(1, len(boundary) + 1):
        current = successor.get(current)
        if current is None or current == first:
            break
    if current != first or steps != len(boundary):
        return None

    i, j = np.triu_indices(len(boundary), k=1)
    a, b = boundary[i].T
    c, d = boundary[j].T
    separate = (a != d) & (b != c)
    return (
        boundary,
        np.array([successor[index] for index in boundary[:, 1]]),
        np.stack([index[separate] for index in (a, b, c, d)]),
    )


def _has_simple_boundary(
    projected: NDArray, topology: tuple[NDArray, NDArray, NDArray] | None
) -> bool:
    if topology is None:
        return False
    boundary, following, pairs = topology
    before, joint = projected[boundary].transpose(1, 0, 2)
    after = projected[following]
    incoming, outgoing = joint - before, after - joint
    if np.any(
        (_cross(incoming, outgoing) == 0) & (np.sum(incoming * outgoing, axis=1) < 0)
    ):
        return False

    # Exclude adjacent edges, which always meet at their shared vertex.
    a, b, c, d = projected[pairs]
    boxes_overlap = (
        np.maximum(np.minimum(a, b), np.minimum(c, d))
        <= np.minimum(np.maximum(a, b), np.maximum(c, d))
    ).all(axis=1)
    a, b, c, d = (end[boxes_overlap] for end in (a, b, c, d))
    ab, cd = b - a, d - c
    first_side, second_side = _cross(ab, c - a), _cross(ab, d - a)
    third_side, fourth_side = _cross(cd, a - c), _cross(cd, b - c)
    return not np.any((first_side * second_side <= 0) & (third_side * fourth_side <= 0))


def _edge_depth(
    corners: NDArray, inverse_depths: NDArray, query: NDArray, tolerance: float
) -> NDArray:
    """Find the nearest edge on a ray coplanar with the triangle."""
    ends = np.roll(corners, -1, axis=1)
    edge = ends - corners
    delta = query[:, None, :] - corners
    length2 = np.sum(edge * edge, axis=2)
    t = np.divide(
        np.sum(delta * edge, axis=2),
        length2,
        out=np.zeros_like(length2),
        where=length2 > 0,
    )
    t = np.clip(t, 0, 1)
    covered = np.linalg.norm(delta - t[..., None] * edge, axis=2) <= tolerance
    depths = (1 - t) * inverse_depths + t * np.roll(inverse_depths, -1, axis=1)
    return np.where(covered, depths, -np.inf).max(axis=1)


def visible_from_led(
    vertices: NDArray,
    triangles: NDArray,
    points: NDArray,
    light_position: NDArray,
    topology: tuple[NDArray, NDArray, NDArray] | None = None,
) -> NDArray[np.bool_]:
    """Return direct LED visibility for surface points in sensor coordinates.

    All positions are in meters. The LED must lie below the whole surface
    along sensor Z. A face blocks either side of a ray that hits it strictly
    before its destination.
    """
    visible = np.ones(len(points), dtype=bool)
    if not len(points) or not len(triangles):
        return visible

    relative_vertices = np.asarray(vertices, dtype=float) - light_position
    z = relative_vertices[:, 2]
    if np.any(z <= 0):
        raise ValueError("The LED must lie below the complete contact surface")
    if np.all(z == z[0]):
        return visible
    projected = relative_vertices[:, :2] / z[:, None]
    corners = projected[triangles]
    first_edge, second_edge = (
        corners[:, 1] - corners[:, 0],
        corners[:, 2] - corners[:, 0],
    )
    area = _cross(first_edge, second_edge)
    error = _ROUNDOFF * np.sum(np.abs(first_edge * second_edge[:, ::-1]), axis=1)
    # Strict orientation plus a simple boundary rules out overlap even if
    # disconnected pieces happen to have the same projected face orientation.
    if (np.all(area > error) or np.all(area < -error)) and _has_simple_boundary(
        projected, topology if topology is not None else boundary_topology(triangles)
    ):
        return visible

    relative_points = np.asarray(points, dtype=float) - light_position
    point_z = relative_points[:, 2]
    queries = relative_points[:, :2] / point_z[:, None]
    tree = cKDTree(queries)
    inverse_depths = (1 / z)[triangles]
    low, high = corners.min(axis=1), corners.max(axis=1)
    center = (low + high) / 2
    tolerance = _ROUNDOFF * max(1.0, np.max(np.abs(projected)))
    radius = np.max(high - low, axis=1) / 2 + tolerance

    # Search each triangle's square bounding box, in batches to bound the
    # memory cost when broad triangles cover many camera samples.
    batch_size = max(1, min(128, 2_000_000 // len(points)))
    for start in range(0, len(triangles), batch_size):
        stop = min(start + batch_size, len(triangles))
        candidates = tree.query_ball_point(
            center[start:stop], radius[start:stop], p=np.inf
        )
        point_id = np.concatenate(
            [np.asarray(ids, dtype=np.intp) for ids in candidates]
        )
        face_id = np.repeat(np.arange(start, stop), [len(ids) for ids in candidates])
        active = visible[point_id]
        point_id, face_id = point_id[active], face_id[active]

        query = queries[point_id]
        origin = corners[face_id, 0]
        delta = query - origin
        det = area[face_id]
        regular = np.abs(det) > error[face_id]
        hit_depth = np.full(len(point_id), -np.inf)
        if np.any(regular):
            face = face_id[regular]
            wb = _cross(delta[regular], second_edge[face]) / det[regular]
            wc = _cross(first_edge[face], delta[regular]) / det[regular]
            weights = np.column_stack((1 - wb - wc, wb, wc))
            covered = np.all(weights >= -_ROUNDOFF, axis=1)
            depth = np.sum(weights * inverse_depths[face], axis=1)
            hit_depth[regular] = np.where(covered, depth, -np.inf)
        if np.any(~regular):
            face = face_id[~regular]
            hit_depth[~regular] = _edge_depth(
                corners[face], inverse_depths[face], query[~regular], tolerance
            )

        # Inverse axial depth interpolates linearly in the projected triangle.
        # Leave a relative depth margin for the ray's own surface intersection.
        blocked = hit_depth > (1 + _DEPTH_TOLERANCE) / point_z[point_id]
        visible[point_id[blocked]] = False

    return visible
