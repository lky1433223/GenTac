"""Evaluate the camera response on annotated spherical calibration contacts."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .photometry import optical_delta


def compare_spheres(
    source: Path, profile: str, *, radius_mm: float, pitch_mm: float, bgr: bool
) -> tuple[dict, Image.Image]:
    """Compare RGB changes inside each annotated disk using ideal sphere normals."""
    if not np.isfinite([radius_mm, pitch_mm]).all() or min(radius_mm, pitch_mm) <= 0:
        raise ValueError("Sphere radius and pixel pitch must be finite and positive")
    with np.load(source, allow_pickle=False) as data:
        bg = data["f0"].astype(float)
        frames = data["imgs"]
        centers = data["touch_center"].astype(float)
        radii = data["touch_radius"].astype(float)
    if (
        bg.ndim != 3
        or bg.shape[-1] != 3
        or frames.shape != (len(centers), *bg.shape)
        or not len(centers)
        or centers.shape != (len(frames), 2)
        or radii.shape != (len(frames),)
    ):
        raise ValueError(
            "Expected f0 HxWx3, imgs NxHxWx3, touch_center Nx2 and touch_radius N"
        )
    if (
        not all(np.isfinite(x).all() for x in (bg, frames, centers, radii))
        or min(radii) <= 0
        or max(radii) * pitch_mm >= radius_mm
    ):
        raise ValueError("Invalid imagery or contact disk exceeds sphere radius")
    if bgr:
        bg = bg[..., ::-1]
        frames = frames[..., ::-1]
    h, w = bg.shape[:2]
    records = []
    preview = Image.new("RGB", (3 * 240, 34 + min(3, len(frames)) * 240), "#111923")
    draw = ImageDraw.Draw(preview)
    for column, label in enumerate(
        ("Recorded crop", "Optical prediction", "Absolute RGB error")
    ):
        draw.text((column * 240 + 12, 9), label, fill="white", font_size=15)
    for i, ((cx, cy), r) in enumerate(zip(centers, radii, strict=True)):
        if cx - r < 0 or cy - r < 0 or cx + r >= w or cy + r >= h:
            raise ValueError(f"Contact disk {i} extends outside the frame")
        y, x = np.mgrid[int(cy - r) : int(cy + r) + 1, int(cx - r) : int(cx + r) + 1]
        inside = (x - cx) ** 2 + (y - cy) ** 2 < r * r
        x, y = x[inside], y[inside]
        if len(x) < 3:
            raise ValueError("Contact disk has too few pixels")
        nx, ny = (x - cx) * pitch_mm / radius_mm, (y - cy) * pitch_mm / radius_mm
        n = np.column_stack((nx, ny, -np.sqrt(1 - nx * nx - ny * ny)))
        xy = np.column_stack(((x + 0.5) / w, (y + 0.5) / h))
        predicted = np.clip(bg[y, x] + optical_delta(profile, xy, n), 0, 255)
        actual = frames[i, y, x].astype(float)
        err = np.abs(actual - predicted)
        delta = actual - bg[y, x]
        signal = predicted - bg[y, x]
        correlation = (
            float(np.corrcoef(delta.ravel(), signal.ravel())[0, 1])
            if delta.std() and signal.std()
            else None
        )
        records.append(
            {
                "frame": i,
                "mae": float(err.mean()),
                "flat_mae": float(np.abs(delta).mean()),
                "correlation": correlation,
            }
        )
        if i < 3:
            size = int(np.ceil(r * 1.35))
            crop = (int(cx) - size, int(cy) - size, int(cx) + size, int(cy) + size)
            pred = bg.copy()
            pred[y, x] = predicted
            errors = np.zeros_like(bg)
            errors[y, x] = err
            for j, frame in enumerate((frames[i], pred, errors)):
                image = Image.fromarray(np.rint(frame).astype(np.uint8)).crop(crop)
                preview.paste(
                    image.resize((240, 240), Image.Resampling.BILINEAR),
                    (j * 240, 34 + i * 240),
                )
    averages = {}
    for key in ("mae", "flat_mae", "correlation"):
        values = [item[key] for item in records if item[key] is not None]
        averages[key] = float(np.mean(values)) if values else None
    return {
        "profile": profile,
        "source": str(source.resolve()),
        "radius_mm": radius_mm,
        "pitch_mm": pitch_mm,
        "input_order": "BGR" if bgr else "RGB",
        "method": "Ideal sphere normals, recorded flat field, annotated disk only, no mechanics or marker synthesis",
        "mean": averages,
        "frames": records,
    }, preview
