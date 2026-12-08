"""Build synchronized reviews from recordings or combine existing MP4 files."""

import argparse
from pathlib import Path
from subprocess import CalledProcessError

from gentac.dashboard import LAYOUTS, combine_videos, review
from gentac.experiment import mapping, read_yaml
from gentac.physics_views import PHYSICS_VIEWS
from gentac.recording import destination


def main() -> None:
    """Review experiments, an older chapter manifest or independent clips."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sources", type=Path, nargs="+")
    p.add_argument("--layout", choices=LAYOUTS)
    p.add_argument("--panels", nargs="+")
    p.add_argument("--physics-view", choices=PHYSICS_VIEWS)
    p.add_argument("--renders", nargs="+")
    p.add_argument("--config", type=Path)
    p.add_argument("--fps", type=int)
    p.add_argument(
        "--out", type=Path, help="Output MP4, or directory for legacy manifest"
    )
    p.add_argument("--overwrite", action="store_true")
    p.add_argument(
        "--shape-report", action="store_true", help="Legacy chapter manifest only"
    )
    a = p.parse_args()
    try:
        if len(a.sources) == 1 and a.sources[0].suffix == ".json":
            from gentac.review import render_review

            out = a.out or destination("review")
            print(render_review(a.sources[0], out, overwrite=a.overwrite))
            if a.shape_report:
                from gentac.shape_report import shape_report

                shape_report(a.sources[0], out)
            return
        if a.shape_report:
            p.error("--shape-report requires a legacy manifest")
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
