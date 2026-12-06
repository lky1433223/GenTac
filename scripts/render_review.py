"""Merge synchronized GenTac recordings into a single chaptered video."""

import argparse
from datetime import UTC, datetime
from pathlib import Path

from gentac.review import render_review


def main() -> None:
    """Render runs referenced by a review manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--shape-report",
        action="store_true",
        help="Also save paired contact atlases and CSV metrics",
    )
    args = parser.parse_args()
    run_id = datetime.now(UTC).strftime("review-%Y%m%dT%H%M%S%fZ")
    out = args.out or Path(__file__).resolve().parents[1] / "output" / run_id
    try:
        print(render_review(args.manifest, out, overwrite=args.overwrite).resolve())
        if args.shape_report:
            from gentac.shape_report import shape_report

            shape_report(args.manifest, out)
    except (ValueError, OSError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
