"""Pinhole projection through parallel planar interfaces."""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .sensors.spec import PlateSpec


def project(
    points: ArrayLike,
    camera_z: float,
    interface_z: float,
    ior: float,
    plate: PlateSpec | None = None,
) -> NDArray[np.float64]:
    """Return camera-side XY slopes for points in front of the camera.

    The camera is at ``(0, 0, camera_z)`` and looks along +Z. The interface
    is at ``interface_z > camera_z``, followed by an optional plate and the gel.
    Points in the air use ordinary pinhole projection.
    """
    points = np.asarray(points, dtype=float)
    xy = points[..., :2]
    depth = points[..., 2] - camera_z
    if ior == 1.0 and not plate:
        return xy / depth[..., None]

    air_depth = np.minimum(depth, interface_z - camera_z)
    plate_depth = np.minimum(depth - air_depth, plate.thickness_m) if plate else 0.0
    gel_depth = depth - air_depth - plate_depth
    radius = np.hypot(xy[..., 0], xy[..., 1])
    coefficient = np.sqrt((ior - 1.0) * (ior + 1.0))

    # Snell's law converts an air slope s to s / hypot(ior, coefficient * s).
    # The total lateral displacement increases monotonically with s.
    lower = radius / depth
    upper = radius / air_depth
    for _ in range(64):
        slope = lower + 0.5 * (upper - lower)
        gel_slope = slope / np.hypot(ior, coefficient * slope)
        predicted = air_depth * slope + gel_depth * gel_slope
        if plate:
            predicted += (
                plate_depth
                * slope
                / np.hypot(plate.ior, np.sqrt(plate.ior**2 - 1) * slope)
            )
        lower = np.where(predicted < radius, slope, lower)
        upper = np.where(predicted < radius, upper, slope)

    slope = lower + 0.5 * (upper - lower)
    scale = np.divide(slope, radius, out=np.zeros_like(radius), where=radius > 0)
    return xy * scale[..., None]


def rays(
    slopes: ArrayLike,
    camera_z: float,
    interface_z: float,
    ior: float,
    plate: PlateSpec | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return interface points, transmitted unit directions, and Fresnel power.

    Input slopes have shape ``(..., 2)`` and describe rays from
    ``(0, 0, camera_z)`` toward the interface at ``interface_z``. The
    returned origins lie on the last interface before entering the gel.
    """
    slopes = np.asarray(slopes, dtype=float)
    z = np.full(slopes.shape[:-1] + (1,), interface_z)
    origins = np.concatenate(((interface_z - camera_z) * slopes, z), axis=-1)

    radial_slope = np.hypot(slopes[..., 0], slopes[..., 1])
    cos_air = 1.0 / np.hypot(1.0, radial_slope)
    air_xy = slopes * cos_air[..., None]
    if ior == 1.0 and not plate:
        directions = np.concatenate((air_xy, cos_air[..., None]), axis=-1)
        return origins, directions, np.ones_like(cos_air)

    gel_xy = air_xy / ior
    sin_gel = (radial_slope * cos_air) / ior
    cos_gel = np.sqrt((1.0 - sin_gel) * (1.0 + sin_gel))
    directions = np.concatenate((gel_xy, cos_gel[..., None]), axis=-1)

    # Average the s- and p-polarized power transmission coefficients.
    numerator = 4.0 * cos_air * cos_gel * ior
    transmission_s = numerator / (cos_air + ior * cos_gel) ** 2
    transmission_p = numerator / (ior * cos_air + cos_gel) ** 2
    transmission = np.asarray(0.5 * (transmission_s + transmission_p))
    if plate:
        # The tangential optical momentum n*sin(theta) is conserved across both planes.
        cos_plate = np.sqrt(1 - (sin_gel * ior / plate.ior) ** 2)
        length = plate.thickness_m / cos_plate
        origins[..., :2] += air_xy * (length / plate.ior)[..., None]
        origins[..., 2] = 0.0
        transmission = fresnel(1.0, plate.ior, cos_air, cos_plate) * fresnel(
            plate.ior, ior, cos_plate, cos_gel
        )
        transmission *= np.exp(
            -(plate.absorption_m_inv + plate.scattering_m_inv) * length
        )
    return origins, directions, transmission


def fresnel(n1: float, n2: float, c1: NDArray, c2: NDArray) -> NDArray:
    """Return unpolarized transmitted power for a refracted ray."""
    return (
        2 * n1 * n2 * c1 * c2 * ((n1 * c1 + n2 * c2) ** -2 + (n1 * c2 + n2 * c1) ** -2)
    )
