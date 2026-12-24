"""Shared command line for offline physics."""

from argparse import ArgumentParser
from pathlib import Path

from .experiment import resolve, simulate
from .io.recording import destination
from .sensors.presets import SENSORS
from .stage.indenter import TOOLS


def main(task: str) -> None:
    """Select an experiment without configuring rendering."""
    parser = ArgumentParser(description=f"Simulate {task} and record physics only.")
    parser.add_argument("--sensor", choices=SENSORS)
    parser.add_argument("--backend", choices=("fem", "mpm"))
    if task == "press":
        parser.add_argument("--shape", choices=TOOLS)
    # TODO: 后续确认 YAML 是否作为统一的实验配置入口。
    parser.add_argument("--motion", help="Motion preset or path to a YAML sequence")
    parser.add_argument("--config", type=Path, help="Experiment YAML")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    a = parser.parse_args()
    try:
        cfg = resolve(
            task,
            config=a.config,
            motion=a.motion,
            sensor=a.sensor,
            backend=a.backend,
            shape=getattr(a, "shape", None),
        )
        simulate(task, cfg, a.out or destination(task), overwrite=a.overwrite)
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        parser.error(str(exc))
