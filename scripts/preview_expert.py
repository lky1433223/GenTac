"""Preview one UniVTAC expert with an unmodified rigid Panda."""

import argparse
from pathlib import Path

from gentac.benchmark import TASKS
from gentac.benchmark.preview import preview, view_expert
from gentac.recording import destination


def main() -> None:
    """Write a two-view MP4 from a single rigid attempt."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--planner", choices=("genesis", "curobo"), default="genesis")
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Loop live in Genesis instead of exporting MP4. Space pauses.",
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.viewer:
        if args.out or args.overwrite:
            parser.error("--viewer does not write files. Omit --out and --overwrite.")
        view_expert(args.task, args.seed, args.planner)
        return
    print(
        preview(
            args.out or destination("rigid-" + args.task),
            args.task,
            args.seed,
            args.planner,
            args.overwrite,
        )
    )


if __name__ == "__main__":
    main()
