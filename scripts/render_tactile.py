"""Render native tactile RGB, depth and a pure tactile video from saved physics."""

import argparse
from pathlib import Path

from gentac.rendering.export import render
from gentac.sensors.presets import RENDERERS


def main() -> None:
    """Write a named optical variant, without changing the physics archive."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--renderer", choices=RENDERERS)
    p.add_argument(
        "--device",
        choices=("cpu", "cuda", "mps"),
        default="cpu",
        help="Raster rendering device (default: cpu)",
    )
    p.add_argument("--optics", type=Path)
    p.add_argument("--texture", type=Path)
    p.add_argument("--spp", type=int)
    p.add_argument("--fps", type=int, default=10)
    dest = p.add_mutually_exclusive_group()
    dest.add_argument("--name", help="Subdirectory of renders/ (default: renderer)")
    dest.add_argument("--out", type=Path, dest="output")
    p.add_argument("--overwrite", action="store_true")
    try:
        render(**vars(p.parse_args()))
    except (ValueError, OSError, KeyError, RuntimeError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
