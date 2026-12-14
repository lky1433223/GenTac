"""Synthetic colored speckles for the lab_white material UV map."""

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter


def speckle_texture(
    *, seed: int = 42, size: int = 800, sigma_px: float = 7.0, contrast: float = 1.0
) -> Image.Image:
    """Draw periodic random spots with approximate OpenNeoData image statistics."""
    if size < 2 or not np.isfinite(sigma_px) or not 0 < sigma_px <= size / 4:
        raise ValueError("Expected 0 < sigma_px <= size/4 and size >= 2")
    if not np.isfinite(contrast) or contrast < 0:
        raise ValueError("Contrast must be finite and nonnegative")
    rng = np.random.default_rng(seed)
    # Left pad, clip_chips frame 0, central crop after removing slow shading.
    covariance = [[202, -16, -56], [-16, 139, 70], [-56, 70, 84]]
    field = np.zeros((size, size, 3))
    for scale, weight in ((1.0, 1.0), (0.35, 0.32)):
        radius = max(0.5, sigma_px * scale)
        count = max(4, round((size / radius) ** 2))
        impulses = np.zeros_like(field)
        xy = rng.integers(size, size=(2, count))
        np.add.at(impulses, tuple(xy), rng.standard_normal((count, 3)))
        layer = gaussian_filter(impulses, (radius, radius, 0), mode="wrap")
        field += weight * (layer - layer.mean((0, 1))) / layer.std((0, 1))
    rgb = [141, 125, 120] + contrast * (field @ np.linalg.cholesky(covariance).T)
    return Image.fromarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8))
