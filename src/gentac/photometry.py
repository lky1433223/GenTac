"""Spatially varying camera responses from the sensor-specific UniVTAC assets."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

PROFILES = ("gelsight_mini", "gf225")
REVISION = "0dafa10262e22f486f160a55d6f11aeab12d8e7b"


@lru_cache(maxsize=2)
def _data(profile: str) -> dict[str, NDArray]:
    if profile not in PROFILES:
        raise ValueError(f"Unknown optical profile: {profile}")
    path = Path(__file__).with_name("calibration") / f"{profile}.npz"
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def background(profile: str, width: int, height: int) -> NDArray:
    """Get the unmarked flat-field RGB in camera coordinates, in digital counts."""
    raw = Image.fromarray(_data(profile)["background"])
    return np.asarray(
        raw.resize((width, height), Image.Resampling.BILINEAR), dtype=np.float32
    )


def _mini(data: dict, xy: NDArray, normals: NDArray) -> NDArray:
    # A camera-facing normal is (dz/dx, dz/dy, -1) up to scale.
    # The Taxim table uses the gradient of indentation (rest_z - z).
    table = data["coefficients"]
    x, y = (xy * [640, 480] - 0.5).T
    terms = np.column_stack((x * x, y * y, x * y, x, y, np.ones_like(x)))
    nx, ny, nz = normals.T
    tilt = np.arccos(np.clip(-nz, 0, 1)) * (table.shape[0] - 1) * (2 / np.pi)
    angle = (np.arctan2(-ny, -nx) + np.pi) * ((table.shape[1] - 1) / (2 * np.pi))
    # Interpolate the periodic azimuth and remove the direction-dependent
    # zero-tilt offset. The measured flat field supplies the DC component.
    i = np.minimum(tilt.astype(int), table.shape[0] - 2)
    j = np.minimum(angle.astype(int), table.shape[1] - 2)
    result = np.zeros_like(normals)
    for k, weight in ((j, 1 - (angle - j)), (j + 1, angle - j)):

        def evaluate(row: NDArray | int, bins: NDArray = k) -> NDArray:
            return np.einsum("nck,nk->nc", table[row, bins], terms)

        low = evaluate(i)
        result += weight[:, None] * (
            low + (tilt - i)[:, None] * (evaluate(i + 1) - low) - evaluate(0)
        )
    return result


def _gf225(data: dict, xy: NDArray, normals: NDArray) -> NDArray:
    # ViTai's model takes row, column, then the normalized normal of
    # indentation height with its vertical image axis reversed.
    rc = xy[:, ::-1] - 0.5 / 480
    normal = (normals * [1, -1, -1] + 1) * 0.5

    def predict(n: NDArray) -> NDArray:
        x = np.column_stack((rc, n)).astype(np.float32)
        for layer in range(1, 5):
            x = x @ data[f"fc{layer}.weight"].T + data[f"fc{layer}.bias"]
            if layer <= 2:
                np.maximum(x, 0, out=x)
        return x

    return 510.0 * (
        predict(normal) - predict(np.broadcast_to([0.5, 0.5, 1], normal.shape))
    )


def optical_delta(profile: str, xy: NDArray, normals: NDArray) -> NDArray:
    """Evaluate RGB change in camera counts at normalized pixel centers."""
    data = _data(profile)
    render = _mini if profile == "gelsight_mini" else _gf225
    result = np.empty(normals.shape, dtype=np.float32)
    for start in range(0, len(xy), 32768):
        chunk = slice(start, start + 32768)
        result[chunk] = render(data, xy[chunk], normals[chunk])
    return result
