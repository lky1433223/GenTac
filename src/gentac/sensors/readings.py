"""Contact force readings and unified tactile reading payload in sensor coordinates."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class TactileReading:
    """Unified physical reading delivered for one frame in sensor coordinates."""

    surface_xyz_m: NDArray[np.float64]
    marker_xyz_m: NDArray[np.float64]
    marker_disp_m: NDArray[np.float64]
    force_map_n: NDArray[np.float64]
    wrench: NDArray[np.float64]
    contact_points_local_m: NDArray[np.float64]
    contact_forces_local_n: NDArray[np.float64]
    surface_force_map_n: NDArray[np.float64] | None = None
    backend_nodes_m: NDArray[np.float64] | None = None


def contact_readings(
    points_m: np.ndarray,
    forces_n: np.ndarray,
    size_m: tuple[float, float, float],
    resolution: tuple[int, int],
    reference_m: tuple[float, float, float],
) -> dict[str, np.ndarray]:
    """Bin forces acting on the gel and compute their wrench for one frame.

    Columns follow +X and rows follow +Y across the gel's rest footprint.
    Points beyond that footprint contribute to the nearest edge cell. Channels
    are (Fx, Fy, Fz) in N, with Fz negative in compression. The wrench appends
    (Mx, My, Mz) in N m about reference_m, using the original 3D points.
    """
    points_m = np.asarray(points_m, dtype=np.float64)
    forces_n = np.asarray(forces_n, dtype=np.float64)
    if points_m.ndim != 2 or points_m.shape[1] != 3 or forces_n.shape != points_m.shape:
        raise ValueError("Contact points and forces must have matching (N, 3) shapes")
    if not np.isfinite(points_m).all() or not np.isfinite(forces_n).all():
        raise ValueError("Contact points and forces must be finite")
    if not np.isfinite(size_m).all() or min(size_m) <= 0:
        raise ValueError("Gel dimensions must be finite and positive")
    width, height = resolution
    if width <= 0 or height <= 0:
        raise ValueError("Force map resolution must be positive")
    reference = np.asarray(reference_m, dtype=np.float64)
    if reference.shape != (3,) or not np.isfinite(reference).all():
        raise ValueError("Wrench reference must be a finite 3D point")

    uv = np.clip(points_m[:, :2] / size_m[:2] + 0.5, 0.0, 1.0)
    columns = np.minimum((uv[:, 0] * width).astype(np.intp), width - 1)
    rows = np.minimum((uv[:, 1] * height).astype(np.intp), height - 1)
    force_map = np.zeros((height, width, 3), dtype=np.float64)
    np.add.at(force_map, (rows, columns), forces_n)

    moments = np.cross(points_m - reference, forces_n)
    wrench = np.concatenate((forces_n.sum(axis=0), moments.sum(axis=0)))
    return {"contact_force_map_n": force_map, "contact_wrench": wrench}


def contact_metadata(
    wrench: np.ndarray,
    force_resolution: tuple[int, int],
    reference_m: tuple[float, float, float],
) -> dict:
    """Describe the shared force grid, wrench convention and sampled peak loads."""
    return {
        "resolution_wh": force_resolution,
        "map_axes": "columns +X, rows +Y, rest XY footprint, edge clamped",
        "channels": ["Fx_N", "Fy_N", "Fz_N"],
        "wrench_channels": ["Fx_N", "Fy_N", "Fz_N", "Mx_Nm", "My_Nm", "Mz_Nm"],
        "reference_m": reference_m,
        "peak_compression_n": float(np.max(-wrench[:, 2])),
        "peak_tangential_n": float(np.linalg.norm(wrench[:, :2], axis=1).max()),
    }


def contact_series(
    points_m: np.ndarray,
    forces_n: np.ndarray,
    offsets: np.ndarray,
    size_m: tuple[float, float, float],
    resolution: tuple[int, int],
    reference_m: tuple[float, float, float],
) -> dict[str, np.ndarray]:
    """Aggregate a packed stream of per-frame point loads, including empty frames."""
    offsets = np.asarray(offsets)
    if (
        offsets.ndim != 1
        or offsets.size < 2
        or offsets.dtype.kind not in "iu"
        or offsets[0] != 0
        or offsets[-1] != len(points_m)
        or len(points_m) != len(forces_n)
        or np.any(offsets[1:] < offsets[:-1])
    ):
        raise ValueError("Contact offsets do not partition the point loads")
    width, height = resolution
    maps = np.empty((len(offsets) - 1, height, width, 3))
    wrenches = np.empty((len(offsets) - 1, 6))
    for index, (i, j) in enumerate(pairwise(offsets)):
        frame = contact_readings(
            points_m[i:j], forces_n[i:j], size_m, resolution, reference_m
        )
        maps[index] = frame["contact_force_map_n"]
        wrenches[index] = frame["contact_wrench"]
    return {"contact_force_map_n": maps, "contact_wrench": wrenches}


def surface_force_map(
    force_map: np.ndarray, length_m: float, crown_m: float
) -> dict[str, np.ndarray]:
    """Resolve XYZ row loads along the nominal parabolic rest tangents and normal."""
    rows = force_map.shape[1]
    y = ((np.arange(rows) + 0.5) / rows - 0.5) * length_m
    slope = -8 * crown_m * y / length_m**2
    basis = np.zeros((rows, 3, 3))
    basis[:, 0, 0] = 1
    basis[:, 1, 1] = basis[:, 2, 2] = 1 / np.hypot(1, slope)
    basis[:, 1, 2] = slope * basis[:, 1, 1]
    basis[:, 2, 1] = -basis[:, 1, 2]
    return {
        "contact_surface_basis": basis,
        "contact_surface_force_map_n": np.einsum("frwc,rkc->frwk", force_map, basis),
    }
