"""Render a saved scene, mesh, particles, loads or motion offline."""

import argparse
from pathlib import Path

from gentac.viz.media import export_views
from gentac.viz.physics_views import DEBUG_KINDS, DEFAULT_KINDS, PHYSICS_VIEWS


def main() -> None:
    """Select independent physics outputs."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument(
        "--type",
        dest="kinds",
        nargs="+",
        choices=(*DEFAULT_KINDS, "all", "debug"),
        help="Default: all available regular videos. Use debug for all diagnostics.",
    )
    p.add_argument(
        "--debug",
        nargs="+",
        choices=DEBUG_KINDS,
        help="Export selected diagnostics under debug/",
    )
    p.add_argument(
        "--view",
        choices=PHYSICS_VIEWS,
        default="volume",
        help="Physics representation or camera angle",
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
