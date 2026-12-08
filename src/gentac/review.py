"""Synchronized inspection dashboard for bench pairs and dual-finger captures."""

import json
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .indenters import TOOLS
from .markers import contact_face_mask

WIDTH, HEIGHT, FPS = 2560, 1440, 10
BG, PANEL, INSET = "#080f1b", "#101e2e", "#0a1524"
TEXT, SOFT, DIM, RULE = "#f1f6ff", "#c3d5e8", "#8fa7c1", "#2b4056"
MINT, GOLD = "#49e2c0", "#ffb866"
AXES = ("#69c8ff", "#bb9bff", "#ff9271")
SENSORS = {
    "lab_white": "白光方形测试传感器",
    "gelsight_mini": "GelSight Mini",
    "gf225": "GF225",
    "xense_n1": "千觉  夸克 N1",
    "xense_photon": "千觉  光子 Photon",
}
BACKENDS = {"genesis-fem-sap": "FEM  /  SAP", "genesis-mpm-legacy": "MPM  /  Legacy"}


@lru_cache(maxsize=64)
def _font(
    size: int, bold: bool = False, number: bool = False
) -> ImageFont.FreeTypeFont:
    fonts = Path("/System/Library/Fonts")
    if number:
        path = fonts / "Supplemental" / ("Arial Bold.ttf" if bold else "Arial.ttf")
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    for path, idx in (
        (fonts / "Hiragino Sans GB.ttc", 2 if bold else 0),
        (
            Path("/usr/share/fonts/opentype/noto")
            / ("NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc"),
            2,
        ),
        (
            Path(
                "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"
            ),
            0,
        ),
    ):
        if path.is_file():
            return ImageFont.truetype(str(path), size, index=idx)
    raise FileNotFoundError(
        "Install Hiragino Sans GB, Noto Sans CJK or Microsoft YaHei"
    )


def _label(
    draw, x, y, content, size=26, color=TEXT, bold=False, anchor="lm", number=False
):
    draw.text(
        (x, y), str(content), font=_font(size, bold, number), fill=color, anchor=anchor
    )


def _fit(canvas, source, x, y, w, h, nearest=False):
    im = Image.fromarray(source) if isinstance(source, np.ndarray) else source
    scale = min(w / im.width, h / im.height)
    nw, nh = round(scale * im.width), round(scale * im.height)
    resized = im.resize(
        (nw, nh), Image.Resampling.NEAREST if nearest else Image.Resampling.LANCZOS
    )
    canvas.paste(resized, (x + (w - nw) // 2, y + (h - nh) // 2))


def _report(folder):
    return json.loads((folder / "run.json").read_text(encoding="utf-8"))


def _load(folder, keys):
    with np.load(folder / "state.npz", allow_pickle=False) as data:
        return {k: data[k] for k in keys}


@dataclass(frozen=True)
class Chapter:
    """Two aligned sensor streams from either two benches or one grasp."""

    sensor: str
    mode: str
    shape: str
    paths: tuple[Path, ...]
    optics: bool = False

    @property
    def title(self) -> str:
        """Return the chapter title used in the MP4 seek menu."""
        if self.mode == "grasp":
            return f"Franka 抓取与抬升   /   {self.shape.upper()}"
        prefix = (
            BACKENDS[_report(self.paths[0])["backend"]] + "   ·   "
            if self.optics
            else ""
        )
        return (
            prefix
            + TOOLS[self.shape]
            + ("下压与释放" if self.mode == "press" else "下压、滑动与释放")
        )

    @property
    def duration(self) -> int:
        """Playback seconds for this chapter."""
        return 11 if self.mode == "grasp" else 8


def read_manifest(path: Path) -> list[Chapter]:
    """Resolve recorded runs relative to the JSON manifest."""
    chapters = []
    for item in json.loads(path.read_text(encoding="utf-8")):
        sensor, mode, shape = (item[k] for k in ("sensor", "mode", "shape"))
        paths = tuple((path.parent / p).resolve() for p in item["runs"])
        if sensor not in SENSORS or mode not in ("press", "slide", "grasp"):
            raise ValueError(f"Invalid review entry: {item}")
        if mode == "grasp":
            if shape not in ("fem", "mpm") or len(paths) != 1:
                raise ValueError("Each grasp chapter needs one recording")
        elif shape not in TOOLS or len(paths) != 2:
            raise ValueError("Each bench chapter needs a FEM and MPM recording")
        optics = item.get("comparison") == "optics"
        if item.get("comparison") not in (None, "optics") or (
            optics and mode == "grasp"
        ):
            raise ValueError("Optical comparisons require a paired bench recording")
        chapters.append(Chapter(sensor, mode, shape, paths, optics))
    if not chapters:
        raise ValueError("Empty review manifest")
    if any(c.optics for c in chapters) and not all(c.optics for c in chapters):
        raise ValueError("Keep optical comparisons in a separate manifest")
    if sum(c.mode == "grasp" for c in chapters) > 2 * len(SENSORS):
        raise ValueError("Too many grasp recordings for the summary")
    return chapters


class _Stream:
    def __init__(self, path, scene):
        self.path = path
        self.report = _report(path)
        self.data = _load(
            path,
            (
                "step",
                "time_s",
                "tactile_rgb",
                "surface_rest_m",
                "surface_xyz_m",
                "surface_faces",
                "marker_rest_m",
                "marker_disp_m",
                "contact_wrench",
                "contact_force_map_n",
                "wrench_reference_m",
            ),
        )
        data = self.data
        self.clock = data["time_s"]
        self.camera = scene["camera_rgb"]
        self.rgb = data["tactile_rgb"]
        self.force = data["contact_force_map_n"] * 1000
        self.wrench = data["contact_wrench"] * np.array([1, 1, 1, 1000, 1000, 1000])
        self.rest = data["surface_rest_m"] * 1000
        self.xyz = data["surface_xyz_m"] * 1000
        faces = data["surface_faces"]
        self.faces = faces[contact_face_mask(self.rest, faces)]
        self.centers = self.xyz[:, self.faces, :].mean(axis=2)
        self.disp = data["marker_disp_m"] * 1000
        self.markers = data["marker_rest_m"] * 1000
        self.down = self.rest[None, :, 2] - self.xyz[:, :, 2]
        self.maxdown = self.down[:, np.unique(self.faces)].max(axis=1)
        self.motion = np.linalg.norm(self.disp[:, :, :2], axis=2).max(axis=1)
        self.size = np.array(self.report["gel"]["size_m"]) * 1000
        if not np.array_equal(data["step"], scene["step"]) or not np.array_equal(
            self.clock, scene["time_s"]
        ):
            raise ValueError(f"Camera timing mismatch at {path}")
        if not all(
            len(x) == len(self.clock)
            for x in (
                self.camera,
                self.rgb,
                self.xyz,
                self.disp,
                self.force,
                self.wrench,
            )
        ):
            raise ValueError(f"Frame count mismatch at {path}")
        if np.any(np.diff(self.clock) <= 0) or not all(
            np.isfinite(x).all() for x in (self.force, self.wrench, self.xyz, self.disp)
        ):
            raise ValueError(f"Invalid simulation data at {path}")
        if np.any(data["wrench_reference_m"]) or not np.allclose(
            self.force.sum((1, 2)) / 1000, self.wrench[:, :3], atol=1e-9
        ):
            raise ValueError(f"Force map or wrench reference mismatch at {path}")
        self.scene = scene


def _streams(chapter):
    streams = []
    for k, path in enumerate(chapter.paths):
        r = _report(path)
        if r["sensor"] != chapter.sensor:
            raise ValueError(f"Sensor mismatch at {path}")
        if chapter.mode == "grasp":
            if r.get("scenario") != "franka_grasp" or r[
                "backend"
            ] != f"genesis-{chapter.shape}-" + (
                "sap" if chapter.shape == "fem" else "legacy"
            ):
                raise ValueError(f"Unexpected grasp at {path}")
            scene = _load(
                path,
                (
                    "camera_rgb",
                    "step",
                    "time_s",
                    "object_xyz_m",
                    "object_floor_clearance_m",
                ),
            )
            streams = [_Stream(path / side, scene) for side in ("left", "right")]
            if any(
                s.report["sensor"] != r["sensor"] or s.report["backend"] != r["backend"]
                for s in streams
            ):
                raise ValueError(f"Finger mismatch at {path}")
        else:
            if (
                r["indenter_shape"] != chapter.shape
                or not r["release"]
                or bool(r["requested_slide_m"]) != (chapter.mode == "slide")
                or (
                    not chapter.optics
                    and r["backend"] != ("genesis-fem-sap", "genesis-mpm-legacy")[k]
                )
                or (
                    chapter.optics
                    and r["tactile_camera"]["profile"] != ("raster", "pathtrace")[k]
                )
            ):
                raise ValueError(f"Unexpected bench recording at {path}")
            scene = _load(
                path,
                (
                    "camera_rgb",
                    "step",
                    "time_s",
                    "indenter_center_m",
                    "indenter_target_center_m",
                    "surface_overlap_m",
                ),
            )
            streams.append(_Stream(path, scene))
    a, b = streams
    if chapter.optics:
        if (
            a.report["backend"] != b.report["backend"]
            or a.rgb.shape != b.rgb.shape
            or not np.array_equal(a.camera, b.camera)
        ):
            raise ValueError("Optical views must use the same scene and resolution")
        for key in a.data.keys() - {"tactile_rgb"}:
            if not np.array_equal(a.data[key], b.data[key]):
                raise ValueError(f"Optical views differ in {key}")
        ca, cb = (s.report["tactile_camera"]["settings"] for s in streams)
        if any(
            ca.get(k) != cb.get(k)
            for k in (ca.keys() | cb.keys())
            - {
                "profile",
                "spp",
                "max_depth",
                "seed",
                "edge_sample_pitch_m",
                "edge_samples_wh",
                "aperture_radius_m",
                "focus_distance_m",
            }
        ):
            raise ValueError("Optical views must use the same sensor design")
    if chapter.mode != "grasp" and not np.allclose(
        a.report["indenter_size_m"], b.report["indenter_size_m"], rtol=1e-8, atol=1e-10
    ):
        raise ValueError("Bench tool dimensions do not match")
    if a.force.shape != b.force.shape:
        raise ValueError("Inconsistent force map dimensions")
    if not np.array_equal(a.clock, b.clock) or not np.array_equal(
        a.data["step"], b.data["step"]
    ):
        raise ValueError("Inconsistent sampling times")
    if chapter.mode != "grasp" and not np.allclose(
        a.scene["indenter_target_center_m"],
        b.scene["indenter_target_center_m"],
        atol=1e-9,
    ):
        raise ValueError("Bench target trajectories do not match")
    return streams


def _matrix(values, limit):
    u = np.clip(values / limit, -1, 1)
    tint = np.where((u >= 0)[..., None], [255, 146, 84], [70, 190, 255])
    base = np.array([22, 37, 54])
    rgb = base + (tint - base) * np.sqrt(abs(u))[..., None]
    return Image.fromarray(rgb.astype(np.uint8))


def _gel(s, i, limit):
    # Orthographic view of the actual moving top mesh, with equal XYZ scales.
    out = Image.new("RGB", (640, 364), INSET)
    d = ImageDraw.Draw(out)
    xyz = s.xyz[i]
    proj = np.array([[0.80, 0.60, 0], [-0.36, 0.48, -0.80]])
    rest = s.rest @ proj.T
    scale = min(570 / np.ptp(rest[:, 0]), 310 / np.ptp(rest[:, 1]))
    uv = (xyz @ proj.T - (rest.max(0) + rest.min(0)) / 2) * scale + [320, 182]
    depth = s.centers[i] @ np.array([0.48, -0.64, -0.60])
    color = np.clip(s.down[i, s.faces].mean(1) / limit, 0, 1)
    colors = np.stack(
        [
            np.interp(color, [0, 0.2, 0.55, 1], v)
            for v in ([30, 35, 104, 255], [71, 150, 223, 191], [109, 179, 204, 88])
        ],
        axis=1,
    ).astype(int)
    polygons = uv[s.faces].astype(int).tolist()
    for k in np.argsort(depth):
        d.polygon(
            [tuple(v) for v in polygons[k]],
            fill=tuple(colors[k]),
            outline=(41, 88, 119),
        )
    return out.resize((320, 182), Image.Resampling.LANCZOS)


def _markers(s, i, mult):
    out = Image.new("RGB", (640, 360), INSET)
    d = ImageDraw.Draw(out)
    scale = min(584 / s.size[0], 318 / s.size[1])
    start = s.markers[:, :2] * scale + [320, 180]
    end = start + s.disp[i, :, :2] * scale * mult
    span = scale * s.size[:2] / 2
    d.rectangle(
        (320 - span[0], 180 - span[1], 320 + span[0], 180 + span[1]),
        outline=RULE,
        width=2,
    )
    for (x, y), (u, v) in zip(start, end, strict=True):
        d.ellipse((x - 2, y - 2, x + 2, y + 2), fill="#97b2cf")
        if (x - u) ** 2 + (y - v) ** 2 > 1:
            d.line((x, y, u, v), fill=MINT, width=2)
            d.ellipse((u - 2, v - 2, u + 2, v + 2), fill="#ffd384")
    return out.resize((320, 180), Image.Resampling.LANCZOS)


def _phase(mode, t):
    if mode == "grasp":
        stages = [
            (0.1, "接近"),
            (0.30, "合指"),
            (0.35, "夹持"),
            (0.56, "抬升"),
            (0.70, "保持"),
            (0.84, "松开"),
            (1, "回落"),
        ]
    elif mode == "slide":
        stages = [
            (0.315, "下压"),
            (0.385, "保持"),
            (0.595, "横向滑动"),
            (0.7, "保持"),
            (0.9, "释放"),
            (1, "卸载"),
        ]
    else:
        stages = [(0.56, "下压"), (0.7, "保持"), (0.9, "释放"), (1, "卸载")]
    return next(label for end, label in stages if t <= end + 1e-8)


def _trace(draw, s, i, limits, y):
    x0, x1 = 2180, 2496
    xs = x0 + (x1 - x0) * s.clock / s.clock[-1]
    for k, key in enumerate(("Fx", "Fy", "Fz", "Mx", "My", "Mz")):
        cy = y + 148 + 62 * k + (17 if k >= 3 else 0)
        color = AXES[k % 3]
        _label(draw, 1990, cy, key, 29, color, True, number=True)
        val = s.wrench[i, k]
        _label(
            draw,
            2150,
            cy,
            f"{val:+.3f}" if abs(val) >= 0.0005 else "0.000",
            31,
            TEXT,
            True,
            "rm",
            True,
        )
        draw.line((x0, cy, x1, cy), fill="#35485b", width=2)
        ys = cy - 24 * s.wrench[:, k] / limits[k]
        line = list(zip(xs, ys, strict=True))
        draw.line(line, fill="#506782", width=3)
        if i:
            draw.line(line[: i + 1], fill=color, width=4)
        x, v = line[i]
        draw.line((x, cy - 28, x, cy + 28), fill=SOFT, width=2)
        draw.ellipse((x - 5, v - 5, x + 5, v + 5), fill=color)
    draw.line((1988, y + 308, 2500, y + 308), fill=RULE, width=2)


def _maps(canvas, draw, s, i, limits, y):
    # Force cells are indexed in increasing local Y, matching image rows.
    for k, (x, top, w, h) in enumerate(
        ((1554, 375, 176, 132), (1758, 375, 176, 132), (1600, 122, 288, 216))
    ):
        _fit(canvas, _matrix(s.force[i, :, :, k], limits[k]), x, y + top, w, h, True)
        draw.rectangle((x, y + top, x + w, y + top + h), outline=RULE, width=1)
        if k != 2:
            _label(
                draw,
                x + w // 2,
                y + top - 18,
                f"F{'xy'[k]}   ±{limits[k]:.2f}",
                21,
                SOFT,
                True,
                "mm",
                True,
            )
    _label(draw, 1744, y + 533, "蓝色为负    ·    橙色为正", 21, SOFT, False, "mm")


def _row(canvas, draw, s, i, y, title, accent, limits, grasp, second):
    draw.rounded_rectangle((32, y, 2528, y + 554), radius=22, fill=PANEL)
    draw.rounded_rectangle((54, y + 13, 330, y + 62), radius=10, fill=accent)
    _label(draw, 192, y + 37, title, 28, BG, True, "mm")
    _label(
        draw, 363, y + 37, f"峰值压缩力   {-s.wrench[:, 2].min():.3f} N", 26, TEXT, True
    )
    _label(draw, 780, y + 37, f"当前下陷   {s.maxdown[i]:.3f} mm", 25, SOFT)
    _label(draw, 1175, y + 37, f"面内位移   {s.motion[i]:.3f} mm", 25, SOFT)
    if grasp:
        c = s.scene["object_floor_clearance_m"][i] * 1000
        info = f"离桌间隙   {c:+.2f} mm"
    else:
        info = f"几何交叠   {s.scene['surface_overlap_m'][i] * 1000:.3f} mm"
    high_overlap = (
        not grasp and s.scene["surface_overlap_m"][i] >= s.report["requested_depth_m"]
    )
    _label(
        draw,
        1578,
        y + 37,
        info + ("  ≥ 目标" if high_overlap else ""),
        25,
        "#ff9672" if high_overlap else SOFT,
    )
    _label(
        draw,
        2495,
        y + 37,
        f"{len(s.markers)} 个跟踪点     /     {s.rgb.shape[2]} × {s.rgb.shape[1]} px",
        24,
        DIM,
        False,
        "rm",
    )
    draw.line((52, y + 74, 2508, y + 74), fill=RULE, width=2)
    for x in (474, 827, 1180, 1527, 1964):
        draw.line((x, y + 93, x, y + 532), fill=RULE, width=2)
    # The last two panels use a compact heading above each graph.
    _label(
        draw,
        1744,
        y + 104,
        f"Fz   ±{limits['map'][2]:.2f} mN / 格",
        23,
        TEXT,
        True,
        "mm",
    )
    _label(draw, 1990, y + 102, "六维力", 24, TEXT, True)
    _label(draw, 2498, y + 102, "力  N    /    力矩  N·mm", 23, SOFT, False, "rm")
    _trace(draw, s, i, limits["wrench"], y + 7)
    _label(draw, 2245, y + 533, "曲线显示全程，亮点为当前采样", 21, DIM, False, "mm")
    _maps(canvas, draw, s, i, limits["map"], y)
    scene = s.camera[i]
    if grasp and second:
        h, w = scene.shape[:2]
        scene = scene[int(h * 0.15) : int(h * 0.92), int(w * 0.20) : int(w * 0.82)]
    for mid, text in (
        (263, "Genesis  局部放大" if grasp and second else "Genesis  场景相机"),
        (651, "内相机  RGB"),
        (1004, "相对首帧  ΔRGB ×3"),
    ):
        _label(draw, mid, y + 111, text, 26, TEXT, True, "mm")
    for x, w in ((54, 404), (492, 318), (844, 318)):
        draw.rounded_rectangle((x, y + 141, x + w, y + 476), radius=8, fill=INSET)
    _fit(canvas, scene, 54, y + 141, 404, 335)
    _fit(canvas, s.rgb[i], 492, y + 141, 318, 335)
    diff = np.clip(128 + 3 * (s.rgb[i].astype(np.int16) - s.rgb[0]), 0, 255).astype(
        np.uint8
    )
    _fit(canvas, diff, 844, y + 141, 318, 335)
    if grasp:
        z = s.scene["object_xyz_m"][:, 2]
        subtitle = f"物体抬升   {(z[i] - z[0]) * 1000:+.2f} mm"
    else:
        pos = s.scene["indenter_center_m"]
        penetration = (pos[0, 2] - pos[i, 2] - s.report["initial_gap_m"]) * 1000
        subtitle = (
            f"压入 {penetration:+.2f}   横移 {(pos[i, 0] - pos[0, 0]) * 1000:+.2f} mm"
        )
    _label(draw, 258, y + 511, subtitle, 23, SOFT, False, "mm")
    _label(draw, 651, y + 511, "仿真光学读数", 23, SOFT, False, "mm")
    _label(draw, 1004, y + 511, "中灰表示无变化", 23, SOFT, False, "mm")
    _label(draw, 1354, y + 111, "凝胶三维表面", 25, TEXT, True, "mm")
    canvas.paste(_gel(s, i, limits["down"]), (1194, y + 135))
    _label(
        draw, 1354, y + 337, f"材料点面内位移  ×{limits['mult']}", 23, SOFT, True, "mm"
    )
    canvas.paste(_markers(s, i, limits["mult"]), (1194, y + 357))


def _limits(streams):
    return {
        "map": np.maximum(
            0.01,
            np.maximum.reduce([np.abs(s.force).max(axis=(0, 1, 2)) for s in streams]),
        ),
        "wrench": np.maximum(
            0.001, np.maximum.reduce([np.abs(s.wrench).max(axis=0) for s in streams])
        ),
        "down": max(1e-6, max(float(s.maxdown.max()) for s in streams)),
        "mult": max(
            1,
            min(
                20,
                int(
                    min(
                        0.085 * min(s.size[:2]) / max(1e-7, s.motion.max())
                        for s in streams
                    )
                ),
            ),
        ),
    }


def _optical_panels(canvas, d, streams, i, limits):
    s = streams[0]
    for left, right in ((32, 548), (568, 1942), (1962, 2528)):
        d.rounded_rectangle((left, 164, right, 1291), radius=22, fill=PANEL)
    _label(d, 290, 215, "Genesis  场景相机", 32, TEXT, True, "mm")
    _fit(canvas, s.camera[i], 51, 262, 478, 368)
    _label(d, 290, 682, f"压缩力   {-s.wrench[i, 2]:.3f} N", 32, TEXT, True, "mm")
    d.line((58, 737, 522, 737), fill=RULE, width=2)
    _label(d, 290, 784, f"Fz    ±{limits['map'][2]:.2f} mN / 格", 28, SOFT, True, "mm")
    _fit(
        canvas, _matrix(s.force[i, :, :, 2], limits["map"][2]), 74, 836, 432, 324, True
    )
    _label(d, 290, 1225, "蓝色为负    ·    橙色为正", 24, SOFT, False, "mm")
    for j, stream in enumerate(streams):
        y = 164 + j * 568
        caption = (
            "光栅化    /    Raster"
            if not j
            else f"路径追踪    /    {stream.report['tactile_camera']['settings']['spp']} spp"
        )
        _label(d, 912, y + 48, caption, 32, (MINT, GOLD)[j], True, "mm")
        _label(d, 1590, y + 48, "相对首帧    ΔRGB ×3", 30, SOFT, True, "mm")
        diff = np.clip(
            128 + 3 * (stream.rgb[i].astype(np.int16) - stream.rgb[0]), 0, 255
        ).astype(np.uint8)
        for x, im in ((593, stream.rgb[i]), (1271, diff)):
            d.rounded_rectangle((x, y + 90, x + 645, y + 536), radius=12, fill=INSET)
            _fit(canvas, im, x, y + 90, 645, 446)
    d.line((593, 726, 1916, 726), fill=RULE, width=2)
    _label(d, 2245, 215, "凝胶表面与跟踪点", 32, TEXT, True, "mm")
    _fit(canvas, _gel(s, i, limits["down"]), 2015, 251, 460, 227)
    _fit(canvas, _markers(s, i, limits["mult"]), 2015, 498, 460, 218)
    _label(
        d,
        2245,
        746,
        f"面内位移  ×{limits['mult']}    /    {s.motion[i]:.3f} mm",
        24,
        SOFT,
        False,
        "mm",
    )
    d.line((1988, 791, 2500, 791), fill=RULE, width=2)
    _label(d, 2245, 837, "六维力    /    N  ·  N·mm", 28, TEXT, True, "mm")
    _trace(d, s, i, limits["wrench"], 750)


def _frame(chapter, streams, limits, i, number, count, report):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BG)
    d = ImageDraw.Draw(canvas)
    s = streams[0]
    grasp = chapter.mode == "grasp"
    t = s.clock[i] / s.clock[-1]
    _label(d, 50, 44, "GenTac", 40, MINT, True, number=True)
    _label(
        d, 231, 44, f"实验回放     /     {number:02d}   ·   {count:02d}", 26, DIM, True
    )
    _label(
        d,
        50,
        111,
        SENSORS[chapter.sensor] + "     /     " + chapter.title,
        48,
        TEXT,
        True,
    )
    if grasp:
        desc = f"目标抬升 {report['lift_target_m'] * 1000:.0f} mm    ·    最高 {report['maximum_object_rise_m'] * 1000:.2f} mm    ·    保持期最低间隙 {report['minimum_hold_clearance_m'] * 1000:.2f} mm"
    else:
        dims = " × ".join(f"{v * 1000:.2f}" for v in report["indenter_size_m"])
        desc = f"包围盒 {dims} mm    ·    目标压入 {report['requested_depth_m'] * 1000:g} mm    ·    横移 {report['requested_slide_m'] * 1000:g} mm"
    _label(d, 2502, 42, desc, 26, SOFT, False, "rm")
    _label(d, 1920, 111, _phase(chapter.mode, t), 34, MINT, True, "rm")
    _label(
        d,
        2502,
        111,
        f"STEP  {int(s.data['step'][i]):03d}     /     {s.clock[i] * 1000:05.1f}  ms",
        35,
        TEXT,
        True,
        "rm",
        True,
    )
    if chapter.optics:
        _optical_panels(canvas, d, streams, i, limits)
    else:
        for j, stream in enumerate(streams):
            title = (
                ("左指" if not j else "右指")
                if grasp
                else BACKENDS[stream.report["backend"]]
            )
            _row(
                canvas,
                d,
                stream,
                i,
                164 + 573 * j,
                title,
                (MINT, GOLD)[j],
                limits,
                grasp,
                j == 1,
            )
    _label(
        d,
        55,
        1333,
        f"同一帧物理形变    ·    内相机 {s.rgb.shape[2]} × {s.rgb.shape[1]} px    ·    中灰表示无变化"
        if chapter.optics
        else f"力矩阵   {s.force.shape[2]} × {s.force.shape[1]}   /   传感器 XYZ   ·   压缩为负 Z   ·   颜色按幅值平方根映射",
        23,
        SOFT,
    )
    _label(
        d,
        2500,
        1333,
        "路径追踪保留采样噪声    ·    力矩参考点为传感器原点"
        if chapter.optics
        else "同章上下同轴同量程    ·    力矩参考点为传感器原点    ·    时间为仿真时间",
        23,
        SOFT,
        False,
        "rm",
    )
    d.rounded_rectangle((55, 1373, 2505, 1383), radius=5, fill=RULE)
    x = 55 + round(2450 * t)
    d.rounded_rectangle((55, 1373, max(x, 57), 1383), radius=5, fill=MINT)
    d.ellipse((x - 9, 1369, x + 9, 1387), fill=TEXT)
    _label(d, 55, 1410, "0 ms", 21, DIM, number=True)
    _label(d, 2505, 1410, f"{s.clock[-1] * 1000:.0f} ms", 21, DIM, False, "rm", True)
    return canvas


def _stamp(seconds):
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _cover(chapters):
    canvas = Image.new("RGB", (WIDTH, HEIGHT), BG)
    d = ImageDraw.Draw(canvas)
    _label(
        d,
        100,
        98,
        "GenTac    /    VISUO-TACTILE SIMULATION",
        40,
        MINT,
        True,
        number=True,
    )
    _label(d, 2460, 98, "GENESIS    /    1.4.6", 32, DIM, True, "rm", True)
    optics = chapters[0].optics
    _label(d, 95, 238, "光学渲染对照" if optics else "视触觉仿真检查", 100, TEXT, True)
    _label(
        d,
        101,
        354,
        "上排光栅化     /     下排路径追踪     ·     同一传感器与同一帧形变"
        if optics
        else "台架对照 FEM 与 MPM     /     Franka 抓取对照左右指"
        if any(c.mode == "grasp" for c in chapters)
        else f"{len({c.shape for c in chapters})} 种压头     /     上排 FEM + SAP     ·     下排 MPM + Legacy",
        40,
        SOFT,
    )
    count = sum(len(c.paths) for c in chapters)
    _label(
        d,
        2460,
        250,
        f"{len(chapters)}  组实验     ·     {count}  路成像"
        if optics
        else f"{count}  组实验     ·     {len(chapters)}  个章节",
        43,
        TEXT,
        True,
        "rm",
    )
    groups = {}
    t = 6
    for c in chapters:
        groups.setdefault(c.sensor, (t, c))
        t += c.duration
    stride = 2406 // max(3, len(groups))
    width = stride - 37
    for j, (key, (start, c)) in enumerate(groups.items()):
        x = 94 + j * stride
        d.rounded_rectangle((x, 461, x + width, 1116), radius=27, fill=PANEL)
        _label(d, x + 34, 532, SENSORS[key], min(43, width // 15), TEXT, True)
        _label(d, x + width - 39, 532, _stamp(start), 40, MINT, True, "rm", True)
        folder = c.paths[0] if c.mode != "grasp" else c.paths[0] / "left"
        data = _load(folder, ("tactile_rgb", "contact_wrench", "marker_id"))
        idx = int(np.argmin(data["contact_wrench"][:, 2]))
        rgb = data["tactile_rgb"][idx]
        _fit(canvas, rgb, x + 42, 611, width - 85, 370)
        _label(
            d,
            x + width // 2,
            1047,
            f"{rgb.shape[1]} × {rgb.shape[0]} px      /      {len(data['marker_id'])} 个跟踪点",
            min(32, width // 17),
            SOFT,
            False,
            "mm",
        )
    _label(
        d,
        100,
        1221,
        "场景与内相机按同一采样步回放，受载阶段减速。可在播放器章节菜单跳转。",
        34,
        TEXT,
    )
    _label(
        d,
        100,
        1305,
        "右侧差分放大三倍。路径追踪保留原始采样噪声。灯位与材质参数为建模假设。"
        if optics
        else "内相机 RGB 来自仿真。力图和六维力取各采样步最后一个物理子步，未做硬件精度标定。",
        30,
        DIM,
    )
    return canvas


def _summary(chapters):
    image = Image.new("RGB", (WIDTH, HEIGHT), BG)
    d = ImageDraw.Draw(image)
    _label(d, 104, 100, "GenTac    /    FRANKA", 40, MINT, True, number=True)
    _label(d, 100, 229, "抓取与释放复核", 82, TEXT, True)
    _label(
        d,
        105,
        337,
        "保持阶段检查最低离桌间隙与双侧载荷，释放后检查落桌和卸载。",
        36,
        SOFT,
    )
    columns = [140, 685, 1030, 1350, 1690, 2050, 2310]
    for x, label in zip(
        columns,
        ["传感器", "后端", "目标  mm", "最高抬升  mm", "最低间隙  mm", "抓取", "释放"],
        strict=True,
    ):
        _label(d, x, 463, label, 32, DIM, True)
    grasps = [c for c in chapters if c.mode == "grasp"]
    stride = min(110, 675 // max(1, len(grasps)))
    for i, c in enumerate(grasps):
        r = _report(c.paths[0])
        y = 568 + i * stride
        half = stride // 2 - 7
        d.rounded_rectangle(
            (100, y - half, 2460, y + half),
            radius=12,
            fill=PANEL if i % 2 == 0 else "#142538",
        )
        vals = [
            SENSORS[c.sensor],
            c.shape.upper(),
            f"{r['lift_target_m'] * 1000:.1f}",
            f"{r['maximum_object_rise_m'] * 1000:.2f}",
            f"{r['minimum_hold_clearance_m'] * 1000:.2f}",
            *[
                "通过" if r[k] else "未通过"
                for k in ("grasp_succeeded", "release_succeeded")
            ],
        ]
        for x, value in zip(columns, vals, strict=True):
            _label(
                d,
                x,
                y,
                value,
                37,
                MINT if value == "通过" else GOLD if value == "未通过" else TEXT,
                True,
            )
    _label(
        d,
        106,
        1275,
        "各组抓取轨迹和压入目标有差异。数据用于检查功能，不能直接比较后端精度。",
        33,
        SOFT,
    )
    return image


def _sequence(streams, chapter):
    s = streams[0]
    n = len(s.clock)
    if n > chapter.duration * FPS:
        raise ValueError("More samples than playback frames")
    # Keep every original sample. Give the short loaded interval extra screen time.
    progress = s.clock / s.clock[-1]
    weights = np.ones(n)
    if chapter.mode != "grasp":
        weights[(progress >= 0.25) & (progress <= 0.75)] = 2
    weights[-1] = 2
    weights[0] = 1.8
    focus = (
        int(np.argmax(np.sum([-a.wrench[:, 2] for a in streams], axis=0)))
        if chapter.mode != "grasp"
        else int(np.argmin(abs(progress - 0.63)))
    )
    weights[focus] += 5
    remaining = chapter.duration * FPS - n
    return 1 + np.diff(
        np.rint(np.r_[0, np.cumsum(weights)] / weights.sum() * remaining).astype(int)
    )


def _section(chapter, index, total):
    streams = _streams(chapter)
    limits = _limits(streams)
    report = _report(chapter.paths[0])
    for i, repeats in enumerate(_sequence(streams, chapter)):
        yield _frame(chapter, streams, limits, i, index, total, report), int(repeats)


def _encode(path, frames):
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{WIDTH}x{HEIGHT}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-vf",
        "scale=out_color_matrix=bt709,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-g",
        str(FPS * 2),
        "-movflags",
        "+faststart",
        str(path),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        try:
            for image, repeats in frames:
                pixels = image.tobytes()
                for _ in range(repeats):
                    process.stdin.write(pixels)
        finally:
            process.stdin.close()
        if process.wait():
            raise RuntimeError(f"FFmpeg failed to encode {path.name}")


def render_review(manifest: Path, output: Path, *, overwrite: bool = False) -> Path:
    """Validate and export one chaptered MP4 plus the time and source index."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Install ffmpeg to export MP4")
    chapters = read_manifest(manifest)
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"{output} exists. Use --overwrite to replace the review."
        )
    for chapter in chapters:
        for path in chapter.paths:
            folders = (
                (path, path / "left", path / "right")
                if chapter.mode == "grasp"
                else (path,)
            )
            for folder in folders:
                for name in ("run.json", "state.npz"):
                    if not (folder / name).is_file():
                        raise FileNotFoundError(
                            f"Missing recording file: {folder / name}"
                        )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".review-") as temp:
        root = Path(temp)
        index = []

        def add(title, seconds, frames, paths=()):
            start = index[-1]["end_s"] if index else 0
            print(f"{_stamp(start)}  {title}", flush=True)
            _encode(root / f"part-{len(index):03d}.mp4", frames)
            index.append(
                {
                    "start_s": start,
                    "end_s": start + seconds,
                    "title": title,
                    "sources": [str(p) for p in paths],
                }
            )

        add("播放说明", 6, [(_cover(chapters), 6 * FPS)])
        for i, c in enumerate(chapters, 1):
            add(
                f"{i:02d}  {SENSORS[c.sensor]}  /  {c.title}",
                c.duration,
                _section(c, i, len(chapters)),
                c.paths,
            )
        if any(c.mode == "grasp" for c in chapters):
            add("抓取与释放复核", 8, [(_summary(chapters), 8 * FPS)])
        metadata = ";FFMETADATA1\ntitle=GenTac 视触觉仿真检查\n"
        for entry in index:
            metadata += f"[CHAPTER]\nTIMEBASE=1/1000\nSTART={entry['start_s'] * 1000}\nEND={entry['end_s'] * 1000}\ntitle={entry['title']}\n"
        (root / "chapters.txt").write_text(metadata, encoding="utf-8")
        (root / "join.txt").write_text(
            "".join(f"file 'part-{i:03d}.mp4'\n" for i in range(len(index))),
            encoding="utf-8",
        )
        (root / "index.json").write_text(
            json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        video = root / "GenTac-review.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "concat",
                "-safe",
                "1",
                "-i",
                str(root / "join.txt"),
                "-f",
                "ffmetadata",
                "-i",
                str(root / "chapters.txt"),
                "-map",
                "0:v",
                "-map_metadata",
                "1",
                "-map_chapters",
                "1",
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(video),
            ],
            check=True,
        )
        output.mkdir(exist_ok=overwrite)
        for artifact in (video, root / "index.json"):
            artifact.replace(output / artifact.name)
    return output / video.name
