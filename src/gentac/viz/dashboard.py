"""Synchronize saved tactile streams and physical views on the simulation clock."""

import math
import subprocess
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..io.progress import timed
from ..io.recording import Recording
from .media import check_output, encode
from .physics_views import PhysicsViews

BG, PANEL = "#080f1b", "#101e2e"
TEXT, SOFT = "#f1f6ff", "#c3d5e8"
MINT, GOLD = "#49e2c0", "#ffb866"
SENSORS = {
    "lab_white": "白光方形测试传感器",
    "gelsight_mini": "GelSight Mini",
    "gf225": "GF225",
    "xense_n1": "千觉  夸克 N1",
    "xense_photon": "千觉  光子 Photon",
}
BACKENDS = {"genesis-fem-sap": "FEM  /  SAP", "genesis-mpm-legacy": "MPM  /  Legacy"}

DEFAULT_PANELS = (
    "scene",
    "tactile",
    "force",
    "physics",
    "marker",
    "wrench",
)
LAYOUTS = ("overview", "backend", "sensor", "optics")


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


def _streams(run: Recording, variant: str | None) -> tuple[str, dict]:
    folder = run.path / "renders"
    variants = sorted(d.name for d in folder.glob("*") if (d / "config.json").is_file())
    name = variant or ("raster" if "raster" in variants else next(iter(variants), None))
    if name is None:
        return "stored", {
            s: d["tactile_rgb"]
            for s, (_, d) in run.sensors().items()
            if "tactile_rgb" in d
        }
    if name not in variants:
        raise ValueError(f"Unknown render {name!r} in {folder}. Available: {variants}")
    streams = {}
    for side in run.sensors():
        with np.load(folder / name / side / "tactile.npz", allow_pickle=False) as d:
            if not np.array_equal(run.arrays["step"], d["step"]) or not np.allclose(
                run.arrays["time_s"], d["time_s"]
            ):
                raise ValueError("Render timestamps differ from the simulation")
            streams[side] = d["tactile_rgb"]
    return name, streams


class _Track:
    def __init__(self, run: Recording, name: str | None, physics_view: str):
        self.run = run
        self.time = run.arrays["time_s"]
        self.views = PhysicsViews(
            run.report, run.arrays, run.fingers, view=physics_view
        )
        self.name, self.rgb = _streams(run, name)
        self.kinds = set(self.views.available())
        if len(self.rgb) == len(run.sensors()):
            self.kinds.update(("tactile", "delta"))
        sensor = run.report["sensor"]
        backend = run.report["backend"]
        self.title = (
            f"{SENSORS.get(sensor, sensor)}   /   {BACKENDS.get(backend, backend)}"
        )
        if self.rgb:
            self.title += "   /   " + self.name

    def panel(self, key: str, i: int) -> Image.Image:
        if key not in ("tactile", "delta"):
            return self.views.frame(key, i)
        w, h = 600, 410
        panel = Image.new("RGB", (w, h), PANEL)
        draw = ImageDraw.Draw(panel)
        title = (
            "Tactile RGB" if key == "tactile" else "ΔRGB × 3    ·    128 = no change"
        )
        _label(draw, 20, 25, title, 20, bold=True)
        size = w // len(self.rgb)
        for j, (side, frames) in enumerate(self.rgb.items()):
            pixels = frames[i]
            if key == "delta":
                pixels = np.clip(
                    128 + 3 * (pixels.astype(np.int16) - frames[0]), 0, 255
                ).astype(np.uint8)
            _fit(
                panel, pixels, j * size + 8, 46, size - 16, h - 50 - (28 if side else 0)
            )
            if side:
                _label(
                    draw,
                    j * size + size // 2,
                    h - 17,
                    side.upper(),
                    16,
                    SOFT,
                    anchor="mm",
                )
        return panel


def review(
    sources: list[Path],
    *,
    layout: str = "overview",
    renders: list[str] | None = None,
    panels: list[str] | None = None,
    physics_view: str = "volume",
    output: Path | None = None,
    fps: int = 10,
    overwrite: bool = False,
) -> Path:
    """Compose frames directly, using nearest samples within the common time range."""
    if layout not in LAYOUTS or not sources:
        raise ValueError("Choose a valid comparison layout and at least one run")
    need_backend = physics_view != "surface" and (
        "physics" in panels if panels else layout != "optics"
    )
    if layout == "optics":
        if len(sources) != 1 or not renders or len(renders) < 2:
            raise ValueError(
                "Optics comparison takes one run and at least two --renders"
            )
        run = Recording.load(sources[0], backend=need_backend)
        tracks = [_Track(run, name, physics_view) for name in renders]
    else:
        if renders and len(renders) > 1:
            raise ValueError("Use --layout optics for multiple renders")
        if layout in ("sensor", "backend") and len(sources) < 2:
            raise ValueError("A comparison requires multiple run directories")
        tracks = [
            _Track(
                Recording.load(p, backend=need_backend),
                renders[0] if renders else None,
                physics_view,
            )
            for p in sources
        ]
    shared = set.intersection(*(t.kinds for t in tracks))
    if not panels:
        preferred = (
            ("tactile", "delta")
            if layout == "optics"
            else DEFAULT_PANELS
            if len(tracks) == 1
            else ("scene", "tactile", "physics", "force", "wrench")
        )
        panels = [k for k in preferred if k in shared]
        skipped = set(preferred) - shared
        if skipped:
            print("Unavailable panels skipped:", ", ".join(sorted(skipped)))
    if not panels or set(panels) - shared:
        raise ValueError(
            f"Choose available panels: {sorted(shared)}. Generate tactile data first for RGB."
        )
    cols = min(
        len(panels), (3 if len(panels) in (5, 6) else 4) if len(tracks) == 1 else 5
    )
    rows = math.ceil(len(panels) / cols)
    width = 1920 if cols >= 3 else 1440
    cell = (width - 40) // cols
    h = round(cell * 0.665)
    block = 60 + rows * h
    height = 100 + len(tracks) * block
    end = min(t.time[-1] for t in tracks)
    timeline = tracks[0].time[tracks[0].time <= end + 1e-10]
    if not len(timeline):
        raise ValueError("No shared time range")

    def draw(index: int) -> Image.Image:
        sec = timeline[index]
        canvas = Image.new("RGB", (width, height), BG)
        d = ImageDraw.Draw(canvas)
        _label(d, 24, 33, "GenTac", 29, MINT, True)
        _label(d, 174, 33, layout.upper() + "    /    " + sources[0].name, 21, SOFT)
        _label(
            d,
            width - 30,
            33,
            f"{sec * 1000:.1f} ms    ·    {index + 1} / {len(timeline)}",
            22,
            TEXT,
            anchor="rm",
        )
        for row, t in enumerate(tracks):
            y = 64 + row * block
            i = int(np.argmin(np.abs(t.time - sec)))
            a = t.run.arrays
            phase = a.get("action_name", a.get("phase"))
            action = str(phase[i]) if phase is not None else ""
            _label(d, 24, y + 24, t.title, 22, MINT if row % 2 == 0 else GOLD, True)
            loads = "   ".join(
                f"{s} Fz {data['contact_wrench'][i, 2]:+.4f} N"
                for s, (_, data) in t.run.sensors().items()
            )
            _label(
                d,
                width - 28,
                y + 24,
                f"{action}     step {a['step'][i]}     {loads}",
                19,
                SOFT,
                anchor="rm",
            )
            for n, key in enumerate(panels):
                x = 20 + n % cols * cell
                top = y + 52 + n // cols * h
                _fit(canvas, t.panel(key, i), x + 3, top, cell - 6, h - 6)
        d.rectangle((23, height - 20, width - 23, height - 15), fill=PANEL)
        d.rectangle(
            (
                23,
                height - 20,
                23 + (width - 46) * (index + 1) / len(timeline),
                height - 15,
            ),
            fill=MINT,
        )
        return canvas

    dest = output or sources[0] / "reviews" / (layout + ".mp4")
    with timed("Review", dest):
        encode(dest, len(timeline), draw, fps=fps, overwrite=overwrite)
    return dest


def combine_videos(
    paths: list[Path], output: Path, *, fps: int = 10, overwrite: bool = False
) -> Path:
    """Tile pre-encoded clips aligned at their start, ending at the shortest."""
    check_output(output, overwrite)
    if len(paths) < 2 or fps < 1 or any(p.resolve() == output.resolve() for p in paths):
        raise ValueError("Use two or more clips, a separate output and positive fps")
    cols = math.ceil(math.sqrt(len(paths)))
    filters = []
    for i in range(len(paths)):
        filters.append(
            f"[{i}:v]setpts=PTS-STARTPTS,fps={fps},scale=800:540:force_original_aspect_ratio=decrease,pad=800:540:(ow-iw)/2:(oh-ih)/2,setsar=1[v{i}]"
        )
    grid = "|".join(f"{i % cols * 800}_{i // cols * 540}" for i in range(len(paths)))
    filters.append(
        "".join(f"[v{i}]" for i in range(len(paths)))
        + f"xstack=inputs={len(paths)}:layout={grid}:fill=black:shortest=1[out]"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with timed("Video mosaic", output), TemporaryDirectory(dir=output.parent) as temp:
        target = Path(temp) / "video.mp4"
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            *(s for p in paths for s in ("-i", str(p))),
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-pix_fmt",
            "yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            str(target),
        ]
        subprocess.run(cmd, check=True)
        target.replace(output)
    return output
