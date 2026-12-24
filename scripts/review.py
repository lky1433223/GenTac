"""Build synchronized reviews from recordings or combine existing MP4 files."""

import argparse
from pathlib import Path
from subprocess import CalledProcessError

from gentac.experiment import mapping, read_yaml
from gentac.io.recording import destination
from gentac.viz.dashboard import LAYOUTS, combine_videos, review
from gentac.viz.physics_views import PHYSICS_VIEWS


def main() -> None:
    """Review experiments or combine independent MP4 clips."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--layout", choices=LAYOUTS)
    p.add_argument("--panels", nargs="+")
    p.add_argument("--physics-view", choices=PHYSICS_VIEWS)
    p.add_argument("--renders", nargs="+")
    p.add_argument("--config", type=Path)
    p.add_argument("--fps", type=int)
    p.add_argument("--out", type=Path, help="Output MP4 path")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    try:
        if all(s.suffix.lower() == ".mp4" for s in a.sources):
            combine_videos(
                a.sources,
                a.out or destination("review") / "review.mp4",
                fps=a.fps if a.fps is not None else 10,
                overwrite=a.overwrite,
            )
            return
        options = (
            mapping(
                read_yaml(a.config),
                {"layout", "panels", "renders", "fps", "physics_view"},
                "review",
            )
            if a.config
            else {}
        )
        options.update(
            {
                k: getattr(a, k)
                for k in ("layout", "panels", "renders", "fps", "physics_view")
                if getattr(a, k) is not None
            }
        )
        review(a.sources, output=a.out, overwrite=a.overwrite, **options)
    except (
        OSError,
        KeyError,
        RuntimeError,
        ValueError,
        TypeError,
        CalledProcessError,
    ) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
