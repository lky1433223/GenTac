"""Camera-space sampling after light transport, independent of gel mechanics."""

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import map_coordinates

if TYPE_CHECKING:
    from .tactile_camera import CameraSpec


def distort(xy: NDArray, k1: float, k2: float) -> NDArray:
    """Apply radial distortion in normalized image coordinates."""
    r2 = np.sum(xy**2, axis=-1, keepdims=True)
    return xy * (1 + r2 * (k1 + k2 * r2))


def inverse_grid(slopes: NDArray, focal: float, k1: float, k2: float) -> NDArray:
    """Invert the radial lens map on the sensor by bounded bisection."""
    radius = np.linalg.norm(slopes, axis=-1)
    maximum = radius.max()
    endpoints = [0.0, maximum**2]
    if k2 > 0:
        endpoints.append(np.clip(-3 * k1 / (10 * k2), 0, maximum**2))
    if min(1 + 3 * k1 * x + 5 * k2 * x * x for x in endpoints) <= 0:
        raise ValueError("Radial distortion folds within the camera field")
    lo = np.zeros_like(radius)
    hi = np.full_like(radius, maximum)
    for _ in range(40):
        r = (lo + hi) / 2
        inside = r * (1 + r * r * (k1 + k2 * r * r)) < radius
        lo = np.where(inside, r, lo)
        hi = np.where(inside, hi, r)
    scale = np.divide(hi, radius, out=np.ones_like(radius), where=radius > 0)
    outside = radius > maximum * (1 + maximum**2 * (k1 + k2 * maximum**2))
    h, w = radius.shape
    xy = slopes * scale[..., None] * focal + [(w - 1) / 2, (h - 1) / 2]
    xy[outside] = -1
    return np.moveaxis(xy[..., ::-1], -1, 0)


def resample(image: NDArray, grid: NDArray, *, linear: bool = False) -> NDArray:
    """Resample radiance bilinearly or take the nearest matching geometry sample."""
    if image.ndim == 3:
        return np.stack(
            [
                resample(channel, grid, linear=linear)
                for channel in np.moveaxis(image, -1, 0)
            ],
            axis=-1,
        )
    return map_coordinates(
        image, grid, order=int(linear), mode="constant", cval=0.0 if linear else np.nan
    )


def readout(
    signal: NDArray, valid: NDArray, camera: "CameraSpec", index: int
) -> NDArray:
    """Apply optional shot/read noise, white balance and a display power law."""
    if not np.isfinite(signal).all():
        raise ValueError("Non-finite optical radiance")
    signal = np.maximum(signal, 0)
    if camera.full_well_e:
        rng = np.random.default_rng([camera.seed, index])
        electrons = rng.poisson(signal * camera.full_well_e)
        signal = (
            electrons + rng.normal(0, camera.read_noise_e, signal.shape)
        ) / camera.full_well_e
    signal[~valid] = 0
    return np.maximum(
        signal * np.asarray(camera.white_balance, dtype=np.float32), 0
    ) ** (1 / camera.gamma)
