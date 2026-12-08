"""Frame export shared by tactile, mechanics and inspection views."""

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from .progress import progress


def check_output(path: Path, overwrite: bool) -> None:
    """Check destination before computing an expensive frame."""
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists. Use --overwrite to replace it.")


def encode(
    path: Path,
    count: int,
    frame: Callable[[int], Image.Image],
    *,
    fps: int = 10,
    overwrite: bool = False,
) -> None:
    """Stream one RGB image per sample and publish only a complete MP4."""
    check_output(path, overwrite)
    if not shutil.which("ffmpeg"):
        raise RuntimeError("MP4 output requires ffmpeg on PATH")
    if count < 1 or fps < 1:
        raise ValueError("Positive frame count and fps required")
    path.parent.mkdir(parents=True, exist_ok=True)
    first = frame(0).convert("RGB")
    with TemporaryDirectory(dir=path.parent) as tmp:
        result = Path(tmp) / "encoded.mp4"
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgb24",
            "-video_size",
            f"{first.width}x{first.height}",
            "-framerate",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p",
            "-c:v",
            "libx264",
            "-threads",
            "4",
            "-preset",
            "veryfast",
            "-crf",
            "16",
            "-movflags",
            "+faststart",
            str(result),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
            with process.stdin as stream:
                for i in progress(range(count), total=count, desc=path.name):
                    im = first if not i else frame(i).convert("RGB")
                    if im.size != first.size:
                        raise ValueError("Video frame size changed")
                    stream.write(im.tobytes())
            if process.wait():
                raise RuntimeError(f"Could not encode {path}")
        check_output(path, overwrite)
        result.replace(path)


def export_views(
    source: Path,
    kinds: list[str],
    *,
    view: str = "perspective",
    index: int | None = None,
    output: Path | None = None,
    fps: int = 10,
    overwrite: bool = False,
) -> list[Path]:
    """Export independent physics videos or stills without running a solver."""
    from .physics_views import PhysicsViews
    from .progress import timed
    from .recording import Recording

    capture = Recording.load(source, backend=bool({"physics", "all"} & set(kinds)))
    views = PhysicsViews(capture.report, capture.arrays, capture.fingers, view=view)
    available = views.available()
    if "all" in kinds:
        kinds = available
    missing = set(kinds) - set(available)
    if missing:
        raise ValueError(
            f"Missing saved data for {sorted(missing)}. Available: {available}. Internal meshes/particles require recording.level=full."
        )
    n = len(capture.arrays["step"])
    if index is not None and not 0 <= index < n:
        raise ValueError(f"Frame must be in [0,{n - 1}]")
    folder = output or source / ("figures" if index is not None else "videos")
    names = {
        kind: folder / (kind + (f"-{index:04d}.png" if index is not None else ".mp4"))
        for kind in kinds
    }
    for path in names.values():
        check_output(path, overwrite)
    folder.mkdir(parents=True, exist_ok=True)
    with timed("Physics views", folder):
        for kind, path in names.items():
            if index is not None:
                views.frame(kind, index).save(path)
            else:
                encode(
                    path,
                    n,
                    lambda i, k=kind: views.frame(k, i),
                    fps=fps,
                    overwrite=overwrite,
                )
    return list(names.values())
