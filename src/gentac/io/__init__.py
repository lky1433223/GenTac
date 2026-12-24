"""Recording storage, YAML experiment configuration, batch scheduling, and workflows."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .batch import Case, Command, Plan, run_batch
from .progress import progress, timed
from .recording import (
    ROOT,
    SIDES,
    Recording,
    destination,
    package,
    read_json,
    staged,
    write_json,
)

if TYPE_CHECKING:
    from .config import mapping, read_yaml, resolve, simulate
    from .sim_cli import main as sim_cli_main
    from .workflows import experiment

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "mapping": (".config", "mapping"),
    "read_yaml": (".config", "read_yaml"),
    "resolve": (".config", "resolve"),
    "simulate": (".config", "simulate"),
    "sim_cli_main": (".sim_cli", "main"),
    "experiment": (".workflows", "experiment"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        from importlib import import_module

        module_name, attr_name = _LAZY_EXPORTS[name]
        value = getattr(import_module(module_name, __package__), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ROOT",
    "SIDES",
    "Case",
    "Command",
    "Plan",
    "Recording",
    "destination",
    "experiment",
    "mapping",
    "package",
    "progress",
    "read_json",
    "read_yaml",
    "resolve",
    "run_batch",
    "sim_cli_main",
    "simulate",
    "staged",
    "timed",
    "write_json",
]
