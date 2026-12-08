"""Render a saved scene, mesh, particles, loads or motion offline."""

import argparse
from pathlib import Path

from gentac.media import export_views


def main() -> None:
    """Select independent physics outputs."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument(
        "--type",
        dest="kinds",
        nargs="+",
        choices=(
            "all",
            "scene",
            "physics",
            "surface",
            "force",
            "wrench",
            "marker",
            "contact",
            "trajectory",
            "bond",
        ),
        default=["all"],
    )
    p.add_argument(
        "--view",
        choices=("perspective", "top", "side", "section"),
        default="perspective",
    )
    p.add_argument(
        "--frame",
        dest="index",
        type=int,
        help="Save a PNG at this zero-based sample index",
    )
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--out", dest="output", type=Path)
    p.add_argument("--overwrite", action="store_true")
    try:
        for path in export_views(**vars(p.parse_args())):
            print(path)
    except (ValueError, OSError, KeyError, RuntimeError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
