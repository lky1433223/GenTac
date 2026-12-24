"""Shared command line for offline physics experiments."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

from ..backends import BACKENDS
from ..sensors.presets import SENSORS
from ..stage.indenter import TOOLS
from .config import resolve, simulate
from .recording import destination


def main(task: str) -> None:
    """Select an experiment and simulate physics without configuring rendering."""
    parser = ArgumentParser(description=f"Simulate {task} and record physics only.")
    parser.add_argument("--sensor", choices=SENSORS)
    parser.add_argument("--backend", choices=BACKENDS)
    if task == "press":
        parser.add_argument("--shape", choices=TOOLS)
    parser.add_argument("--motion", help="Motion preset or path to a YAML sequence")
    parser.add_argument("--config", type=Path, help="Experiment YAML")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        cfg = resolve(
            task,
            config=args.config,
            motion=args.motion,
            sensor=args.sensor,
            backend=args.backend,
            shape=getattr(args, "shape", None),
        )
        simulate(task, cfg, args.out or destination(task), overwrite=args.overwrite)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        parser.error(str(exc))
