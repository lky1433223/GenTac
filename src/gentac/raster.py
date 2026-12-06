"""Screen-space triangle visibility for surfaces with overlapping projections."""

import numpy as np
from numpy.typing import NDArray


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
