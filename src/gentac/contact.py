"""Contact force readings on a flat gel in sensor coordinates."""

import numpy as np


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
