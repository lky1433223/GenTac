"""Evaluate the camera response on annotated spherical calibration contacts."""

from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .photometry import optical_delta
from .presets import camera_for, get_sensor
from .refraction import rays
from .tactile_camera import render_tactile


def _sphere_images(sensor, renderer, shape, centers, radii, radius, pitch, spp):
    # Project each annotated center back to the resting coating. The pitch
    # fixes the paraxial magnification, not an independently calibrated lens.
    gel = get_sensor(sensor).gel
    if gel.crown_m:
        raise ValueError("The annotated sphere protocol assumes a flat gel")
    w, h, z = gel.size_m
    height, width = shape
    camera = camera_for(sensor, renderer, spp=spp)
    plane = camera.interface_z_m
    plate = camera.plate
    inside = (
        z / camera.ior + plate.thickness_m / plate.ior
        if plate
        else (z - plane) / camera.ior
    )
    focal = (camera.standoff_m + plane + inside) / pitch
    camera = replace(camera, width_px=width, height_px=height, focal_length_px=focal)
    slopes = (centers + 0.5 - [width / 2, height / 2]) / focal
    if camera.mirror_y:
        slopes[:, 1] *= -1
    origin, direction, _ = rays(
        slopes,
        -camera.standoff_m,
        plane,
        camera.ior,
        plate,
    )
    contact = origin + direction * ((z - origin[:, 2:3]) / direction[:, 2:3])
    nx, ny = np.ceil(np.array([w, h]) / (pitch * 6)).astype(int) + 1
    x, y = np.meshgrid(np.linspace(-w / 2, w / 2, nx), np.linspace(-h / 2, h / 2, ny))
    rest = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, z)))
    ids = np.arange(x.size).reshape(ny, nx)[:-1, :-1].ravel()
    faces = (ids[:, None, None] + np.array([[0, 1, nx], [nx, 1, nx + 1]])).reshape(
        -1, 3
    )
    for i in range(len(centers) + 1):
        surface = rest.copy()
        if i:
            r = radii[i - 1] * pitch
            r2 = np.sum((rest[:, :2] - contact[i - 1, :2]) ** 2, axis=1)
            inside = r2 < r * r
            surface[inside, 2] += np.sqrt(radius**2 - r * r) - np.sqrt(
                radius**2 - r2[inside]
            )
        data, _ = render_tactile(
            rest, surface[None], faces, np.empty((1, 0, 3)), camera
        )
        yield data["tactile_rgb"][0].astype(float)


def compare_spheres(
    source: Path,
    profile: str,
    *,
    radius_mm: float,
    pitch_mm: float,
    bgr: bool,
    renderer: str = "raster",
    spp: int | None = None,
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
    physical = renderer in ("raster", "pathtrace")
    if physical:
        simulated = _sphere_images(
            profile,
            renderer,
            (h, w),
            centers,
            radii,
            radius_mm / 1000,
            pitch_mm / 1000,
            spp,
        )
        baseline = next(simulated)
    elif renderer == "legacy" and spp is None:
        baseline = bg
    else:
        raise ValueError(
            "Choose raster, pathtrace or legacy. Only pathtrace accepts spp."
        )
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
        if physical:
            pred = next(simulated)
            predicted = pred[y, x]
        else:
            nx, ny = (x - cx) * pitch_mm / radius_mm, (y - cy) * pitch_mm / radius_mm
            n = np.column_stack((nx, ny, -np.sqrt(1 - nx * nx - ny * ny)))
            xy = np.column_stack(((x + 0.5) / w, (y + 0.5) / h))
            predicted = np.clip(bg[y, x] + optical_delta(profile, xy, n), 0, 255)
            pred = bg.copy()
            pred[y, x] = predicted
        actual = frames[i, y, x].astype(float)
        err = np.abs(actual - predicted)
        delta = actual - bg[y, x]
        signal = predicted - baseline[y, x]
        correlation = (
            float(np.corrcoef(delta.ravel(), signal.ravel())[0, 1])
            if delta.std() and signal.std()
            else None
        )
        records.append(
            {
                "frame": i,
                "delta_mae": float(np.abs(delta - signal).mean()),
                "mae": float(err.mean()),
                "flat_mae": float(np.abs(delta).mean()),
                "correlation": correlation,
            }
        )
        if i < 3:
            size = int(np.ceil(r * 1.35))
            crop = (int(cx) - size, int(cy) - size, int(cx) + size, int(cy) + size)
            errors = np.zeros_like(bg)
            errors[y, x] = err
            for j, frame in enumerate((frames[i], pred, errors)):
                image = Image.fromarray(np.rint(frame).astype(np.uint8)).crop(crop)
                preview.paste(
                    image.resize((240, 240), Image.Resampling.BILINEAR),
                    (j * 240, 34 + i * 240),
                )
    averages = {}
    for key in ("mae", "delta_mae", "flat_mae", "correlation"):
        values = [item[key] for item in records if item[key] is not None]
        averages[key] = float(np.mean(values)) if values else None
    return {
        "profile": profile,
        "source": str(source.resolve()),
        "radius_mm": radius_mm,
        "pitch_mm": pitch_mm,
        "input_order": "BGR" if bgr else "RGB",
        "renderer": renderer,
        "spp": camera_for(profile, renderer, spp=spp).spp
        if renderer == "pathtrace"
        else None,
        "method": "Simulated ideal spherical cap and simulated flat field, annotated disk only, no mechanics or markers"
        if physical
        else "Ideal sphere normals, recorded flat field, annotated disk only, no mechanics or marker synthesis",
        "mean": averages,
        "frames": records,
    }, preview
