"""Measure and visualize paired bench contacts without modifying the stored forces."""

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .indenters import TOOLS
from .review import (
    BG,
    GOLD,
    MINT,
    PANEL,
    SENSORS,
    SOFT,
    TEXT,
    _fit,
    _label,
    read_manifest,
)


def _measure(folder):
    report = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    with np.load(folder / "state.npz", allow_pickle=False) as state:
        forces = state["contact_forces_n"]
        points = state["contact_points_m"]
        offsets = state["contact_offsets"]
        centers = state["indenter_center_m"]
        wrench = state["contact_wrench"]
        ref = state["wrench_reference_m"]
        fgrid = state["contact_force_map_n"]
        target = state["indenter_target_center_m"][:, 0]
        # Count samples strictly within the commanded stroke, excluding dwells.
        sliding = (target > target.min()) & (target < target.max())
        active_slide = sliding & (-wrench[:, 2] > 1e-6)
        radius = float(state["indenter_radius_m"])
        step = state["step"]
        rgb = state["tactile_rgb"]
        if (
            len(offsets) != len(step) + 1
            or np.any(np.diff(offsets) < 0)
            or offsets[0] != 0
            or offsets[-1] != len(forces)
        ):
            raise ValueError(f"Invalid contact offsets at {folder}")
        samples = np.repeat(np.arange(len(step)), np.diff(offsets))
        summed = np.zeros_like(wrench)
        np.add.at(
            summed, samples, np.column_stack((forces, np.cross(points - ref, forces)))
        )
        if not np.allclose(summed, wrench, atol=1e-10, rtol=1e-8) or not np.allclose(
            fgrid.sum((1, 2)), wrench[:, :3], atol=1e-9
        ):
            raise ValueError(f"Inconsistent wrench at {folder}")
        # Keep short, intermittent contacts visible and identify the sampled
        # peak explicitly. The two peaks need not occur on the same step.
        i = int(np.argmin(wrench[:, 2]))
        sl = slice(offsets[i], offsets[i + 1])
        relative = points[:, :2] - centers[samples, :2]
        active = np.linalg.norm(forces, axis=1) > 1e-6
        center_distance = np.linalg.norm(relative[active], axis=1)
        delta = rgb[i].astype(float) - rgb[0]
        height, width = delta.shape[:2]
        span = max(1, round(min(height, width) * 0.33))
        y, x = height // 2, width // 2
        crop = delta[y - span : y + span, x - span : x + span]
        view = np.clip(128 + 3 * crop, 0, 255).astype(np.uint8)
        # Identical physical field in XY for both solvers, independent of the
        # exported force-map resolution. Preserve empty bins and cavities.
        xy = relative[sl] / radius
        load = np.maximum(0, -forces[sl, 2])
        bins = np.histogram2d(
            xy[:, 1], xy[:, 0], bins=36, range=[[-1.25, 1.25]] * 2, weights=load
        )[0]
        row = {
            "sensor": report["sensor"],
            "shape": report["indenter_shape"],
            "backend": report["backend"],
            "mode": "slide" if report["requested_slide_m"] else "press",
            "tool_radius_mm": radius * 1000,
            "target_depth_mm": report["requested_depth_m"] * 1000,
            "target_slide_mm": report["requested_slide_m"] * 1000,
            "peak_step": int(step[i]),
            "slide_samples": int(sliding.sum()),
            "loaded_slide_samples": int(active_slide.sum()),
            "peak_compression_n": float(-wrench[i, 2]),
            "peak_tangential_n": float(np.linalg.norm(wrench[:, :2], axis=1).max()),
            "peak_marker_xy_mm": 1000 * report["max_marker_in_plane_m"],
            "peak_down_mm": 1000 * report["max_surface_down_m"],
            "max_overlap_mm": 1000 * report["max_surface_overlap_m"],
            "overlap_depth_ratio": report["max_surface_overlap_m"]
            / report["requested_depth_m"],
            "overlap_ge_target": report["max_surface_overlap_m"]
            >= report["requested_depth_m"],
            "actual_slide_mm": 1000 * report["actual_final_slide_m"],
            "closest_loaded_radius_mm": float(center_distance.min() * 1000)
            if len(center_distance)
            else None,
            "final_marker_residual_mm": 1000
            * report["surface_diagnostics"]["final_marker_displacement_m"],
            "final_force_n": float(np.linalg.norm(wrench[-1, :3])),
            "max_folded_faces": report["surface_diagnostics"][
                "max_nonpositive_xy_faces"
            ],
            "rgb_change_mae_at_peak_force": float(np.mean(np.abs(delta))),
            "loaded": bool(wrench[i, 2] < -1e-6),
            "unloaded": bool(np.linalg.norm(wrench[-1, :3]) < 1e-6),
        }
        return row, bins, view


def _sheet(sensor, pairs):
    image = Image.new("RGB", (2030, 240 + 256 * ((len(pairs) + 1) // 2)), BG)
    draw = ImageDraw.Draw(image)
    _label(
        draw, 44, 59, f"{SENSORS[sensor]}    /    {len(pairs)} 种压头", 48, TEXT, True
    )
    _label(draw, 1980, 59, "峰值压缩力   N     ·     各自峰值帧", 28, SOFT, False, "rm")
    _label(
        draw,
        45,
        126,
        "每组左图为压头坐标系内的压缩载荷，右图为相对首帧的 ΔRGB ×3 中央裁剪。各力图独立归一化，仅对比形状。",
        26,
        SOFT,
    )
    _label(
        draw, 1980, 126, "橙红字表示最大交叠 ≥ 目标压入量", 25, "#ff9672", False, "rm"
    )
    for col in range(2):
        for j, (backend, color) in enumerate(
            (("FEM  /  SAP", MINT), ("MPM  /  Legacy", GOLD))
        ):
            _label(
                draw, 437 + col * 1000 + j * 379, 194, backend, 30, color, True, "mm"
            )
    for k, (a, b) in enumerate(pairs):
        x = 28 + (k % 2) * 1000
        y = 226 + (k // 2) * 256
        draw.rounded_rectangle((x, y, x + 973, y + 239), radius=16, fill=PANEL)
        shape = a[0]["shape"]
        _label(draw, x + 24, y + 90, TOOLS[shape], 34, TEXT, True)
        _label(draw, x + 24, y + 143, shape, 24, SOFT, number=True)
        for j, (row, bins, view) in enumerate((a, b)):
            left = x + 227 + j * 379
            u = np.sqrt(bins / max(bins.max(), 1e-12))
            base = np.array([18, 36, 53])
            palette = (base + u[..., None] * (np.array([86, 219, 255]) - base)).astype(
                np.uint8
            )
            _fit(image, palette, left, y + 13, 172, 172, True)
            _fit(image, view, left + 181, y + 13, 172, 172)
            _label(
                draw,
                left + 177,
                y + 211,
                f"{row['peak_compression_n']:.4f} N     /     STEP {row['peak_step']:02d}",
                24,
                "#ff9672" if row["overlap_ge_target"] else TEXT,
                True,
                "mm",
                True,
            )
    return image


def shape_report(manifest: Path, output: Path) -> None:
    """Write one contact atlas per sensor and a CSV with audited force readings."""
    groups = {}
    rows = []
    for chapter in read_manifest(manifest):
        if chapter.optics or chapter.mode == "grasp":
            raise ValueError("Shape reports require FEM/MPM bench pairs")
        pair = []
        for folder, backend in zip(
            chapter.paths, ("genesis-fem-sap", "genesis-mpm-legacy"), strict=True
        ):
            record = _measure(folder)
            row = record[0]
            if (row["sensor"], row["shape"], row["backend"]) != (
                chapter.sensor,
                chapter.shape,
                backend,
            ):
                raise ValueError(f"Unexpected run at {folder}")
            rows.append(row)
            pair.append(record)
        groups.setdefault(chapter.sensor, []).append(pair)
    for sensor, pairs in groups.items():
        _sheet(sensor, pairs).save(output / f"{sensor}-contacts.png")
    with (output / "contacts.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
