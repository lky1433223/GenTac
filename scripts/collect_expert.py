"""Collect UniVTAC expert demonstrations in Genesis."""

import argparse
from pathlib import Path

from gentac.benchmark import TASKS, collect
from gentac.presets import SENSORS
from gentac.recording import destination


def main() -> None:
    """Run a bounded collection job for one benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--sensor", choices=SENSORS, default="gelsight_mini")
    parser.add_argument("--planner", choices=("genesis", "curobo"), default="genesis")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-attempts", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=8)
    parser.add_argument("--cameras", action="store_true")
    parser.add_argument("--keep-failed", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--out", type=Path)
    args = vars(parser.parse_args())
    output = args.pop("out") or destination(args["task"])
    print(output, flush=True)
    report = collect(output, **args)
    if report["successful"] < report["requested"]:
        raise SystemExit(
            "Attempt limit reached before collecting the requested demonstrations"
        )


if __name__ == "__main__":
    main()
