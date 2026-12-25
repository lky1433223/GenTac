"""Preview or record a benchmark expert (UniVTAC or OpenViTac) in Genesis."""

import argparse
from pathlib import Path

from gentac.benchmark import ALL_TASKS, SUITES, run_expert
from gentac.io.recording import destination
from gentac.sensors.presets import SENSORS


def main() -> None:
    """Select the task, sensor and output for one expert run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=ALL_TASKS)
    parser.add_argument("--suite", choices=SUITES, default=None)
    parser.add_argument("--sensor", choices=("rigid", *SENSORS), default="rigid")
    parser.add_argument(
        "--viewer",
        action="store_true",
        help="Show Genesis. Without --record, loop the same seed. Space pauses.",
    )
    parser.add_argument(
        "--record",
        action="store_true",
        help="Save demonstrations. Without either flag, export a two-view MP4.",
    )
    parser.add_argument("--planner", choices=("genesis", "curobo"), default="genesis")
    parser.add_argument("--contact", choices=("default", "ipc"), default="default")
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        help="Defaults to CUDA for IPC, CPU otherwise.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument(
        "--max-attempts",
        type=int,
        help="Attempt limit (default: larger of 10 and --episodes)",
    )
    parser.add_argument("--save-every", type=int, default=8)
    parser.add_argument("--cameras", action="store_true")
    parser.add_argument("--keep-failed", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--out", type=Path)
    args = vars(parser.parse_args())
    output = args.pop("out")
    if not args["record"]:
        if (
            args["episodes"] != 1
            or args["max_attempts"] is not None
            or args["save_every"] != 8
            or args["cameras"]
            or args["keep_failed"]
        ):
            parser.error("Collection options require --record")
        if args["viewer"] and (output or args["overwrite"]):
            parser.error("A viewer without --record does not write files")
    if args["record"] or not args["viewer"]:
        output = output or destination(args["task"])
        print(output, flush=True)
    report = run_expert(output, **args)
    if args["record"] and report["successful"] < report["requested"]:
        raise SystemExit(
            "Collection ended before reaching the requested demonstrations"
        )
    if not args["record"] and not args["viewer"]:
        print(output / "preview.mp4")


if __name__ == "__main__":
    main()
